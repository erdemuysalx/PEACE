"""Planner-executor agent: one planning call, deterministic execution, replanning on failure."""

import concurrent.futures
import logging
import threading

from pydantic import BaseModel, Field, ValidationError

from peace.agent.agent import Agent
from peace.exceptions import ReplyCutOffError
from peace.large_model import LargeModel
from peace.memory import Memory
from peace.nodes.observation import ObservationNode
from peace.platforms.robot_tools import RobotTools
from peace.schemas import MissionPlan, MissionState, PlanVerdict, ToolCall, ToolRecord
from peace.services.execution_state_monitor import ExecutionStateMonitor

logger = logging.getLogger(__name__)

_OPERATOR_ABORT = "Mission aborted by the operator"
_LINK_LOST = "Mission aborted: link lost to the flight controller"
_EMPTY_PLAN = (
    'The plan has no steps; give at least one step, or set verdict to "failed" or "aborted" '
    "with the reason"
)
_REPLAN_INSTRUCTION = (
    "Produce a revised plan that completes the original query from where execution stopped "
    'with verdict "execute", or end the mission with verdict "failed" if it cannot be done or '
    '"aborted" if it must not go on, giving the reason in reasoning. '
    "Return ONLY the JSON plan, no additional text."
)


class _Cancelled(Exception):
    """Raised before a step or a language model call, or during the call, once cancelled."""


class _LinkLost(Exception):
    """Raised before a planning or replan call while the tools report a Link loss."""


class _PlanResponse(BaseModel):
    """The language model's structured-output plan: only the fields it writes, in prompt order."""

    reasoning: str = Field(
        ..., description="Step-by-step thinking that led to this plan, or why the mission ends"
    )
    verdict: PlanVerdict = Field(
        ...,
        description="execute to run the steps; failed (cannot be done) or aborted (must not go "
        "on) to end the mission without executing any step",
    )
    steps: list[ToolCall] = Field(..., description="Ordered tool calls to execute")
    safety_checks: list[str] = Field(..., description="Safety constraints to enforce")


def _plan_response_format(tool_names: list[str]) -> dict:
    """Return the plan's standard `json_schema` response_format, with the tool call inlined.

    The tool call's `tool` field is limited to tool_names.
    """
    schema = _PlanResponse.model_json_schema()
    # llama.cpp's $ref support is unverified; the tool call is the only definition.
    tool_call = schema.pop("$defs")["ToolCall"]
    tool_call["properties"]["tool"]["enum"] = tool_names
    schema["properties"]["steps"]["items"] = tool_call
    return {
        "type": "json_schema",
        "json_schema": {"name": "mission_plan", "schema": schema, "strict": False},
    }


class PlannerExecutorAgent(Agent):
    """Agent that has the language model write a complete plan, then executes it step by step.

    A step's Tool outcome decides what happens next, whatever its message says: an
    `aborted` step ends the Mission as aborted without asking the language model. A
    `failed` step, or a failed plan, goes back to the language model with its reason, up
    to `max_replan_depth` replans, after which the Mission ends as failed. The first plan
    and every replan carry a verdict: `execute` runs the steps, while `failed` (cannot be
    done) or `aborted` (must not go on) ends the Mission in that state with the plan's
    reasoning as its message. A Link loss before the first planning call or a replan call
    ends the Mission as aborted without asking the language model, since no plan could be
    flown. A failed plan is an empty or invalid planning answer, one cut off at the token
    limit, or a plan with a step whose tool is unknown or whose arguments don't bind to it;
    every step is checked before the first runs. Plans and Tool records accumulate in the
    Execution state, and every plan gets a fresh plan id while the Mission keeps its
    mission id.
    """

    def __init__(
        self,
        llm: LargeModel,
        observation: ObservationNode,
        tools: RobotTools,
        monitor: ExecutionStateMonitor,
        system_prompt: str,
        max_replan_depth: int,
        memory: Memory | None = None,
    ) -> None:
        """Store the collaborators and the replan budget (see `Agent.__init__`)."""
        super().__init__(llm, observation, tools, monitor, system_prompt, memory)
        self._max_replan_depth = max_replan_depth
        self._plan_response_format = _plan_response_format(tools.tool_names())

    def run(self, query: str) -> None:
        """Plan, execute and replan one mission until it is terminal (see `Agent.run`)."""
        self._start_mission(query)
        state: MissionState
        try:
            state, message = self._plan_and_execute(query)
        except _Cancelled:
            state, message = "aborted", _OPERATOR_ABORT
        except _LinkLost:
            state, message = "aborted", _LINK_LOST
        except Exception as e:  # noqa: BLE001
            logger.error(f"Mission failed: {type(e).__name__}: {e}")
            state, message = "failed", str(e)
        if self._cancel_requested.is_set():
            # Also covers a cancel during the last step, after which no step-boundary check runs.
            state, message = "aborted", _OPERATOR_ABORT
        self._monitor.end(state, message)

    def _plan_and_execute(self, query: str) -> tuple[MissionState, str]:
        """Plan, execute and replan until the Mission ends.

        Returns:
            The terminal state and its message.

        Raises:
            _Cancelled: Once `cancel` was called.
            _LinkLost: Before a planning or replan call, on a Link loss.
            InferenceError: If a language model call fails.
            Exception: Whatever escapes the tools' dispatch.
        """
        self._raise_if_link_lost()
        plan = self._request_plan(f"{query}\n\n{self._build_context()}")
        # (position in its plan, call) for the calls from the last failed call onward.
        remaining: list[tuple[int, ToolCall]] = []
        failed_call = ""
        replan_count = 0
        while True:
            if plan.verdict != "execute":
                return plan.verdict, plan.reasoning
            if plan.error is not None:
                reason = plan.error
                # Keeps the tool failure the failed plan was meant to answer in the prompt.
                failure = "\n\n".join(filter(None, [failed_call, f"Failed plan: {plan.error}"]))
            else:
                failed = self._execute(plan)
                if failed is None:
                    return "succeeded", "Mission complete"
                index, record = failed
                if record.outcome == "aborted":
                    return "aborted", record.message
                failed_call = _format_failed_call(index + 1, record)
                reason, failure = record.message, failed_call
                remaining = [(i + 1, step) for i, step in enumerate(plan.steps)][index:]
            if replan_count >= self._max_replan_depth:
                return "failed", reason
            self._raise_if_link_lost()
            replan_count += 1
            self._monitor.count_replan()
            self._monitor.set_state("planning", "Replanning")
            plan = self._request_plan(self._replan_message(query, failure, remaining))

    def _execute(self, plan: MissionPlan) -> tuple[int, ToolRecord] | None:
        """Execute the plan's steps in order, stopping at the first one that did not succeed.

        Returns:
            None when every step succeeded, else the index and Tool record of the step that
            failed or was aborted.

        Raises:
            _Cancelled: Before a step, once `cancel` was called.
        """
        self._monitor.set_state("executing", "Executing plan")
        for i, step in enumerate(plan.steps):
            self._raise_if_cancelled()
            record = self._execute_tool(step, plan.plan_id)
            logger.info(
                f"[STEP {i + 1}/{len(plan.steps)}] {step.tool} -> {record.outcome}: "
                f"{record.message}"
            )
            if record.outcome != "succeeded":
                return i, record
        return None

    def _replan_message(
        self, query: str, failure: str, remaining: list[tuple[int, ToolCall]]
    ) -> str:
        """Build the replan prompt: the query, the succeeded calls, the failure and what remains."""
        succeeded = [
            r for r in self._monitor.execution_state.tool_records if r.outcome == "succeeded"
        ]
        succeeded_lines = "\n".join(f"  - {_format_call(r)}" for r in succeeded) or "  None"
        remaining_lines = (
            "\n".join(f"  {position}. {_format_call(step)}" for position, step in remaining)
            or "  None"
        )
        return (
            f"Original query: {query}\n\n"
            f"Succeeded calls (in execution order):\n{succeeded_lines}\n\n"
            f"{failure}\n\n"
            f"Remaining calls, from the failed call onward (not executed):\n{remaining_lines}\n\n"
            f"Current world context:\n{self._build_context()}\n\n"
            f"{_REPLAN_INSTRUCTION}"
        )

    def _request_plan(self, user_message: str) -> MissionPlan:
        """Ask the language model for a plan and record its answer with a fresh plan id.

        An empty, invalid or cut-off answer, or a plan with a step the tools reject (see
        `RobotTools.check_call`), is recorded as a failed plan, with its error and raw answer.

        Raises:
            _Cancelled: Once `cancel` was called; an abandoned call ends in the background.
            InferenceError: If the language model call fails other than by a cut-off reply.
        """
        self._raise_if_cancelled()
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_message},
        ]
        answer: concurrent.futures.Future[str] = concurrent.futures.Future()

        def call() -> None:
            try:
                answer.set_result(
                    self._llm.chat(messages=messages, response_format=self._plan_response_format)
                )
            except Exception as e:  # noqa: BLE001
                answer.set_exception(e)

        threading.Thread(target=call, daemon=True).start()
        while True:
            try:
                raw = answer.result(timeout=0.1)
            except concurrent.futures.TimeoutError:
                self._raise_if_cancelled()
                continue
            except ReplyCutOffError as e:
                plan = _failed_plan(f"{e}; write a shorter plan", e.answer)
            else:
                plan = self._parse_plan(raw)
            break
        logger.info(
            f"[PLAN] verdict={plan.verdict}, {len(plan.steps)} step(s), error={plan.error}: "
            f"{plan.reasoning}"
        )
        self._monitor.add_plan(plan)
        return plan

    def _parse_plan(self, raw: str) -> MissionPlan:
        """Parse and check the language model's answer, as a failed plan when it is invalid."""
        try:
            response = _PlanResponse.model_validate_json(raw)
        except ValidationError as e:
            return _failed_plan(
                f"The answer is not a valid plan: {_describe_validation_error(e)}", raw
            )
        error = self._check_steps(response.steps) if response.verdict == "execute" else None
        return MissionPlan(
            steps=response.steps,
            reasoning=response.reasoning,
            safety_checks=response.safety_checks,
            verdict=response.verdict,
            error=error,
            answer=None if error is None else raw,
        )

    def _check_steps(self, steps: list[ToolCall]) -> str | None:
        """Return why a plan's steps can't be executed, or None if every step can."""
        if not steps:
            return _EMPTY_PLAN
        errors = [
            f"step {i} {_format_invocation(step)}: {error}"
            for i, step in enumerate(steps, start=1)
            if (error := self._tools.check_call(step.tool, step.args))
        ]
        return f"The plan was not executed: {'; '.join(errors)}" if errors else None

    def _raise_if_cancelled(self) -> None:
        """Raise _Cancelled once `cancel` was called."""
        if self._cancel_requested.is_set():
            raise _Cancelled

    def _raise_if_link_lost(self) -> None:
        """Raise _LinkLost while the tools report a Link loss."""
        if self._tools.link_lost():
            raise _LinkLost


def _failed_plan(error: str, answer: str) -> MissionPlan:
    """Return a failed plan with no steps, its error and the raw answer."""
    return MissionPlan(steps=[], reasoning="", safety_checks=[], error=error, answer=answer)


def _format_call(call: ToolCall | ToolRecord) -> str:
    """Render a call as `tool(args): reasoning` for the replan prompt."""
    return f"{_format_invocation(call)}: {call.reasoning}"


def _format_invocation(call: ToolCall | ToolRecord) -> str:
    """Render a call as `tool(args)`."""
    return f"{call.tool}({call.args})"


def _format_failed_call(position: int, record: ToolRecord) -> str:
    """Render the failed call's Tool record and its 1-based position in its plan for replanning."""
    return (
        f"Failed call (step {position} of its plan):\n"
        f"  tool: {record.tool}\n"
        f"  args: {record.args}\n"
        f"  reasoning: {record.reasoning}\n"
        f"  outcome: {record.outcome}\n"
        f"  message: {record.message}"
    )


def _describe_validation_error(error: ValidationError) -> str:
    """Render each validation error as `location: message`, joined by `; `."""
    return "; ".join(
        f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" if e["loc"] else e["msg"]
        for e in error.errors()
    )
