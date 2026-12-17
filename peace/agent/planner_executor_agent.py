"""Planner-executor agent: one planning call, deterministic execution, replanning on failure."""

import concurrent.futures
import logging
import threading

from pydantic import BaseModel, Field

from peace.agent.agent import Agent
from peace.llm import LlmClient
from peace.memory import Memory
from peace.nodes.observation import ObservationNode
from peace.platforms.robot_tools import RobotTools
from peace.schemas import ExecutedStep, MissionPlan, MissionState, ToolCall, ToolResult

logger = logging.getLogger(__name__)


class _Cancelled(Exception):
    """Raised before a step or a language model call, or during the call, once cancelled."""


class _PlanResponse(BaseModel):
    """The language model's structured-output plan: only the fields it writes, in prompt order."""

    reasoning: str = Field(..., description="Step-by-step thinking that led to this plan")
    steps: list[ToolCall] = Field(..., description="Ordered tool calls to execute")
    safety_checks: list[str] = Field(..., description="Safety constraints to enforce")


class PlannerExecutorAgent(Agent):
    """Agent that has the language model write a complete plan, then executes it step by step.

    A step's Tool outcome decides what happens next, whatever its message says: an
    `aborted` step ends the Mission as aborted without asking the language model, and a
    `failed` one makes the agent ask for a revised plan for the remaining objectives, up
    to `max_replan_depth` times. Executed steps accumulate across plans, and every plan
    gets a fresh plan id while the Mission keeps its mission id.
    """

    def __init__(
        self,
        llm: LlmClient,
        observation: ObservationNode,
        tools: RobotTools,
        system_prompt: str,
        max_replan_depth: int,
        memory: Memory | None = None,
    ) -> None:
        """Store the collaborators and the replan budget (see `Agent.__init__`)."""
        super().__init__(llm, observation, tools, system_prompt, memory)
        self._max_replan_depth = max_replan_depth

    def run(self, query: str) -> None:
        """Plan, execute and replan one mission until it is terminal (see `Agent.run`)."""
        self._start_mission(query)
        state: MissionState
        try:
            plan = self._plan(query)
            if not plan.steps:
                state, message = "failed", "LLM returned empty plan"
            else:
                failure = self._execute(plan)
                replan_count = 0
                while (
                    failure is not None
                    and failure[0].outcome == "failed"
                    and replan_count < self._max_replan_depth
                ):
                    result, completed = failure
                    new_plan = self._replan(plan, completed, result.message)
                    if new_plan is None:
                        break
                    plan = new_plan
                    replan_count += 1
                    self._update_mission(replan_count=replan_count)
                    failure = self._execute(plan)
                if failure is None:
                    state, message = "completed", "Mission complete"
                elif failure[0].outcome == "aborted":
                    state, message = "aborted", failure[0].message
                else:
                    state, message = "failed", failure[0].message
        except _Cancelled:
            state, message = "aborted", "Mission aborted"
        except Exception as e:
            logger.error(f"Mission failed: {type(e).__name__}: {e}")
            state, message = "failed", str(e)
        if self._cancel_requested.is_set():
            # Also covers a cancel during the last step, after which no step-boundary check runs.
            state, message = "aborted", "Mission aborted"
        self._end_mission(state, message)

    def _plan(self, query: str) -> MissionPlan:
        """Ask the language model for the first plan of the mission."""
        plan = self._request_plan(f"{query}\n\n{self._build_context()}")
        plan.user_query = query
        return plan

    def _execute(self, plan: MissionPlan) -> tuple[ToolResult, list[ToolCall]] | None:
        """Execute the plan's steps in order, stopping at the first one that did not succeed.

        Returns:
            None when every step succeeded, else the failed or aborted step's result and
            the steps completed before it.

        Raises:
            _Cancelled: Before a step, once `cancel` was called.
        """
        steps = list(plan.steps)
        self._update_mission(
            state="executing",
            message="Executing plan",
            reasoning=plan.reasoning,
            plan_id=plan.plan_id,
            planned_steps=[_format_step_call(s) for s in steps],
            current_step=0,
            total_steps=len(steps),
        )
        completed: list[ToolCall] = []
        for i, step in enumerate(steps):
            self._raise_if_cancelled()
            self._update_mission(
                message=f"Step {i + 1}/{len(steps)}: {step.tool}", current_step=i + 1
            )
            result = self._tools.execute(step.tool, step.args)
            logger.info(
                f"[STEP {i + 1}/{len(steps)}] {step.tool} -> {result.outcome}: {result.message}"
            )
            self._append_executed_step(
                ExecutedStep(
                    tool=step.tool,
                    args=step.args,
                    outcome=result.outcome,
                    result=result.message,
                    reasoning=step.reasoning,
                    plan_id=plan.plan_id,
                )
            )
            if result.outcome != "succeeded":
                return result, completed
            completed.append(step)
        return None

    def _replan(
        self, plan: MissionPlan, completed: list[ToolCall], failure_reason: str
    ) -> MissionPlan | None:
        """Ask the language model for a revised plan for the remaining objectives.

        Returns:
            The new plan, or None if the language model call or its parsing failed.
        """
        completed_summary = _format_step_list(completed) if completed else "  None"
        # Equality-based, so the failed step is listed as remaining too.
        remaining_summary = (
            _format_step_list([s for s in plan.steps if s not in completed])
            if plan.steps
            else "  None"
        )
        user_message = (
            f"Original query: {plan.user_query or ''}\n\n"
            f"Completed steps:\n{completed_summary}\n\n"
            f"Remaining steps (not yet executed):\n{remaining_summary}\n\n"
            f"Failure reason: {failure_reason}\n\n"
            f"Current world context:\n{self._build_context()}\n\n"
            "Produce a revised MissionPlan for the remaining objectives only. "
            "Return ONLY the JSON mission plan, no additional text."
        )
        try:
            new_plan = self._request_plan(user_message)
        except _Cancelled:
            raise
        except Exception as e:
            logger.error(f"Replanning failed: {type(e).__name__}: {e}")
            return None
        new_plan.user_query = plan.user_query
        logger.info(f"[REPLAN REASONING] {new_plan.reasoning}")
        logger.info(f"Replanned mission: {len(new_plan.steps)} step(s)")
        return new_plan

    def _request_plan(self, user_message: str) -> MissionPlan:
        """Ask the language model for a plan and wrap it in a MissionPlan with a fresh plan id.

        Raises:
            _Cancelled: Once `cancel` was called; an abandoned call ends in the background.
            InferenceError: If the language model call fails.
            pydantic.ValidationError: If the answer is not a valid plan.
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
                    self._llm.chat(messages=messages, format=_PlanResponse.model_json_schema())
                )
            except Exception as e:
                answer.set_exception(e)

        threading.Thread(target=call, daemon=True).start()
        while True:
            try:
                raw = answer.result(timeout=0.1)
                break
            except concurrent.futures.TimeoutError:
                self._raise_if_cancelled()
        response = _PlanResponse.model_validate_json(raw)
        return MissionPlan(
            steps=response.steps,
            reasoning=response.reasoning,
            safety_checks=response.safety_checks,
        )

    def _raise_if_cancelled(self) -> None:
        """Raise _Cancelled once `cancel` was called."""
        if self._cancel_requested.is_set():
            raise _Cancelled


def _format_step_list(steps: list[ToolCall]) -> str:
    """Render steps as `  - tool(args): reasoning` lines for the replan prompt."""
    return "\n".join(f"  - {s.tool}({s.args}): {s.reasoning}" for s in steps)


def _format_step_call(step: ToolCall) -> str:
    """Render a step as `tool(k=v, ...)`, or the bare tool name without arguments."""
    if not step.args:
        return step.tool
    return f"{step.tool}({', '.join(f'{k}={v}' for k, v in step.args.items())})"
