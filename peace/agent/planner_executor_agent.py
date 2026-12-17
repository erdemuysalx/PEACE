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
from peace.schemas import MissionPlan, MissionState, ToolCall, ToolResult
from peace.services.execution_state_monitor import ExecutionStateMonitor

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
    to `max_replan_depth` times. Plans and Tool records accumulate in the Execution
    state, and every plan gets a fresh plan id while the Mission keeps its mission id.
    """

    def __init__(
        self,
        llm: LlmClient,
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

    def run(self, query: str) -> None:
        """Plan, execute and replan one mission until it is terminal (see `Agent.run`)."""
        self._start_mission(query)
        state: MissionState
        try:
            plan = self._request_plan(f"{query}\n\n{self._build_context()}")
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
                    new_plan = self._replan(query, plan, completed, result.message)
                    if new_plan is None:
                        break
                    plan = new_plan
                    replan_count += 1
                    self._monitor.count_replan()
                    failure = self._execute(plan)
                if failure is None:
                    state, message = "succeeded", "Mission complete"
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
        self._monitor.end(state, message)

    def _execute(self, plan: MissionPlan) -> tuple[ToolResult, list[ToolCall]] | None:
        """Execute the plan's steps in order, stopping at the first one that did not succeed.

        Returns:
            None when every step succeeded, else the failed or aborted step's result and
            the steps completed before it.

        Raises:
            _Cancelled: Before a step, once `cancel` was called.
        """
        steps = list(plan.steps)
        self._monitor.set_state("executing", "Executing plan")
        completed: list[ToolCall] = []
        for i, step in enumerate(steps):
            self._raise_if_cancelled()
            result = self._execute_tool(step, plan.plan_id)
            logger.info(
                f"[STEP {i + 1}/{len(steps)}] {step.tool} -> {result.outcome}: {result.message}"
            )
            if result.outcome != "succeeded":
                return result, completed
            completed.append(step)
        return None

    def _replan(
        self, query: str, plan: MissionPlan, completed: list[ToolCall], failure_reason: str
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
            f"Original query: {query}\n\n"
            f"Completed steps:\n{completed_summary}\n\n"
            f"Remaining steps (not yet executed):\n{remaining_summary}\n\n"
            f"Failure reason: {failure_reason}\n\n"
            f"Current world context:\n{self._build_context()}\n\n"
            "Produce a revised MissionPlan for the remaining objectives only. "
            "Return ONLY the JSON mission plan, no additional text."
        )
        self._monitor.set_state("planning", "Replanning")
        try:
            new_plan = self._request_plan(user_message)
        except _Cancelled:
            raise
        except Exception as e:
            logger.error(f"Replanning failed: {type(e).__name__}: {e}")
            return None
        logger.info(f"[REPLAN REASONING] {new_plan.reasoning}")
        logger.info(f"Replanned mission: {len(new_plan.steps)} step(s)")
        return new_plan

    def _request_plan(self, user_message: str) -> MissionPlan:
        """Ask the language model for a plan and record it as a MissionPlan with a fresh plan id.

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
        plan = MissionPlan(
            steps=response.steps,
            reasoning=response.reasoning,
            safety_checks=response.safety_checks,
        )
        self._monitor.add_plan(plan)
        return plan

    def _raise_if_cancelled(self) -> None:
        """Raise _Cancelled once `cancel` was called."""
        if self._cancel_requested.is_set():
            raise _Cancelled


def _format_step_list(steps: list[ToolCall]) -> str:
    """Render steps as `  - tool(args): reasoning` lines for the replan prompt."""
    return "\n".join(f"  - {s.tool}({s.args}): {s.reasoning}" for s in steps)
