"""Planner-executor agent: one planning call, deterministic execution, replanning on failure."""

import concurrent.futures
import logging
import threading
import uuid

from peace.agent.agent import Agent
from peace.exceptions import InferenceError
from peace.llm import LlmClient
from peace.nodes.observation import ObservationNode
from peace.platforms.robot_tools import RobotTools
from peace.schemas import ExecutedStep, MissionPlan, MissionState, ToolCall

logger = logging.getLogger(__name__)


class _Cancelled(Exception):
    """Raised before a step or replan once `cancel` was called."""


class PlannerExecutorAgent(Agent):
    """Agent that has the language model write a complete plan, then executes it step by step.

    A step fails when its result contains "failed" or starts with "ERROR"; the
    agent then asks for a revised plan for the remaining objectives, up to
    `max_replan_depth` times. Executed steps accumulate across plans, and every
    plan gets a fresh plan id while the Mission keeps its mission id.
    """

    def __init__(
        self,
        llm: LlmClient,
        observation: ObservationNode,
        tools: RobotTools,
        system_prompt: str,
        enable_memory: bool,
        memory_window: int,
        max_replan_depth: int,
    ) -> None:
        """Store the collaborators and the replan budget (see `Agent.__init__`)."""
        super().__init__(llm, observation, tools, system_prompt, enable_memory, memory_window)
        self._max_replan_depth = max_replan_depth

    def run(self, query: str) -> None:
        """Plan, execute and replan one mission until it is terminal (see `Agent.run`)."""
        self._start_mission(query)
        state, message = self._plan_and_execute(query)
        if self._cancel_requested.is_set():
            # Also covers a cancel during the last step, after which no step-boundary check runs.
            state, message = "aborted", "Mission aborted"
        self._end_mission(state, message)

    def _plan_and_execute(self, query: str) -> tuple[MissionState, str]:
        """Return the terminal state and message of the mission."""
        try:
            plan = self._plan(query)
        except _Cancelled:
            return "aborted", "Mission aborted"
        except InferenceError as e:
            logger.error(f"LLM inference failed: {e}")
            return "failed", str(e)
        except Exception as e:
            logger.error(f"Query processing error: {type(e).__name__}: {e}")
            return "failed", str(e)
        if not plan.steps:
            return "failed", "LLM returned empty plan"

        replan_count = 0
        try:
            while True:
                failure = self._execute(plan)
                if failure is None:
                    return "completed", "Mission complete"
                result, completed = failure
                self._check_cancelled()
                if replan_count >= self._max_replan_depth:
                    return "failed", result
                new_plan = self._replan(plan, completed, result)
                if new_plan is None:
                    return "failed", result
                replan_count += 1
                self._update_mission(replan_count=replan_count)
                plan = new_plan
        except _Cancelled:
            return "aborted", "Mission aborted"
        except Exception as e:
            logger.error(f"Plan execution error: {e}")
            return "failed", str(e)

    def _plan(self, query: str) -> MissionPlan:
        """Ask the language model for the first plan of the mission."""
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": f"{query}\n\n{self._build_context()}"},
        ]
        plan = MissionPlan.model_validate_json(self._chat(messages))
        plan.user_query = query
        plan.plan_id = str(uuid.uuid4())
        return plan

    def _execute(self, plan: MissionPlan) -> tuple[str, list[ToolCall]] | None:
        """Execute the plan's steps in order.

        Returns:
            None when every step succeeded, else the failing step's result and the
            steps completed before it.

        Raises:
            _Cancelled: Before a step, once `cancel` was called.
        """
        steps = list(plan.steps)
        self._update_mission(
            state="executing",
            message="Executing plan",
            reasoning=plan.reasoning,
            plan_id=plan.plan_id,
            planned_steps=[_summarize(s) for s in steps],
            current_step=0,
            total_steps=len(steps),
        )
        completed: list[ToolCall] = []
        for i, step in enumerate(steps):
            self._check_cancelled()
            self._update_mission(
                message=f"Step {i + 1}/{len(steps)}: {step.tool}", current_step=i + 1
            )
            result = self._tools.execute(step.tool, step.args)
            logger.info(f"[STEP {i + 1}/{len(steps)}] {step.tool} -> {result}")
            self._append_executed_step(
                ExecutedStep(
                    tool=step.tool,
                    args=step.args,
                    result=result,
                    reasoning=step.reasoning,
                    plan_id=plan.plan_id,
                )
            )
            if "failed" in result.lower() or result.startswith("ERROR"):
                return result, completed
            completed.append(step)
        return None

    def _replan(
        self, plan: MissionPlan, completed: list[ToolCall], failure_reason: str
    ) -> MissionPlan | None:
        """Ask the language model for a revised plan for the remaining objectives.

        Returns:
            The new plan, or None if the call or its parsing failed.
        """
        completed_summary = _list_steps(completed) if completed else "  None"
        # Equality-based, so the failed step is listed as remaining too.
        remaining_summary = (
            _list_steps([s for s in plan.steps if s not in completed]) if plan.steps else "  None"
        )
        replan_user = (
            f"Original query: {plan.user_query or ''}\n\n"
            f"Completed steps:\n{completed_summary}\n\n"
            f"Remaining steps (not yet executed):\n{remaining_summary}\n\n"
            f"Failure reason: {failure_reason}\n\n"
            f"Current world context:\n{self._build_context()}\n\n"
            "Produce a revised MissionPlan for the remaining objectives only. "
            "Return ONLY the JSON mission plan, no additional text."
        )
        try:
            raw = self._chat(
                [
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": replan_user},
                ]
            )
            new_plan = MissionPlan.model_validate_json(raw)
        except _Cancelled:
            raise
        except Exception as e:
            logger.error(f"Replanning failed: {type(e).__name__}: {e}")
            return None
        new_plan.plan_id = str(uuid.uuid4())
        new_plan.user_query = new_plan.user_query or plan.user_query
        logger.info(f"[REPLAN REASONING] {new_plan.reasoning}")
        logger.info(f"Replanned mission: {len(new_plan.steps)} step(s)")
        return new_plan

    def _chat(self, messages: list[dict]) -> str:
        """Ask the language model for a MissionPlan and return its raw answer.

        Raises:
            _Cancelled: Once `cancel` was called; the abandoned call ends in the background.
        """
        answer: concurrent.futures.Future[str] = concurrent.futures.Future()

        def call() -> None:
            try:
                answer.set_result(
                    self._llm.chat(messages=messages, format=MissionPlan.model_json_schema())
                )
            except Exception as e:
                answer.set_exception(e)

        threading.Thread(target=call, daemon=True).start()
        while True:
            try:
                return answer.result(timeout=0.1)
            except concurrent.futures.TimeoutError:
                self._check_cancelled()

    def _check_cancelled(self) -> None:
        """Raise _Cancelled once `cancel` was called."""
        if self._cancel_requested.is_set():
            raise _Cancelled


def _list_steps(steps: list[ToolCall]) -> str:
    """Render steps as `  - tool(args): reasoning` lines for the replan prompt."""
    return "\n".join(f"  - {s.tool}({s.args}): {s.reasoning}" for s in steps)


def _summarize(step: ToolCall) -> str:
    """Render a step as `tool(k=v, ...)`, or the bare tool name without arguments."""
    if not step.args:
        return step.tool
    return f"{step.tool}({', '.join(f'{k}={v}' for k, v in step.args.items())})"
