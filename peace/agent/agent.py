"""The Agent contract every agent strategy implements."""

import threading
import time
from abc import ABC, abstractmethod

from peace.llm import LlmClient
from peace.memory import Memory
from peace.nodes.observation import ObservationNode
from peace.platforms.robot_tools import RobotTools
from peace.schemas import ExecutionState, RobotState, Scene, ToolCall, ToolRecord, ToolResult
from peace.services.execution_state_monitor import ExecutionStateMonitor
from peace.system_prompts import build_context


class Agent(ABC):
    """Decision-making logic that turns one mission query into tool calls.

    An agent uses only the objects it is handed: it never publishes, never logs
    missions and never stops the robot. It records the Mission in the Execution
    state monitor it is handed. Drivers call `run` on a worker thread, read
    progress through `execution_state` from any thread, and may `cancel` the run.
    """

    def __init__(
        self,
        llm: LlmClient,
        observation: ObservationNode,
        tools: RobotTools,
        monitor: ExecutionStateMonitor,
        system_prompt: str,
        memory: Memory | None = None,
    ) -> None:
        """Store the collaborators.

        Args:
            llm: Language model client.
            observation: Source of the live robot state and latest Scene.
            tools: Tool set the agent executes steps with.
            monitor: Execution state monitor the agent records each Mission in.
            system_prompt: System prompt sent with every language model call.
            memory: Past robot states and Scenes for the context, or None to omit histories.
        """
        self._llm = llm
        self._observation = observation
        self._tools = tools
        self._monitor = monitor
        self._system_prompt = system_prompt
        self._memory = memory
        # Makes starting a Mission and cancelling it atomic, so a cancel is never cleared.
        self._cancel_lock = threading.Lock()
        self._cancel_requested = threading.Event()

    @abstractmethod
    def run(self, query: str) -> None:
        """Run one mission until it is terminal.

        Mission-level failures (inference errors, invalid or empty plans, tool
        exceptions) end the Mission as `failed`; they are never raised.

        Raises:
            RuntimeError: If a mission is already running.
        """

    def cancel(self) -> None:
        """Abort the running mission; no-op if idle.

        The running tool is interrupted, a language model call in flight is
        abandoned, no further steps or replans start, and the Mission ends as
        `aborted`.
        """
        with self._cancel_lock:
            if self._monitor.running:
                self._cancel_requested.set()
                self._tools.interrupt()

    @property
    def execution_state(self) -> ExecutionState | None:
        """A copy of the current or last Execution state, or None before the first run."""
        return self._monitor.execution_state

    # ── Helpers for subclasses ────────────────────────────────────────────────

    def _start_mission(self, query: str) -> None:
        """Begin a new Mission in state `planning` and clear the last one's cancel.

        Raises:
            RuntimeError: If a mission is already running.
        """
        with self._cancel_lock:
            self._monitor.start(query)
            self._cancel_requested.clear()
            self._tools.clear_interrupt()

    def _execute_tool(self, step: ToolCall, plan_id: str) -> ToolResult:
        """Execute one tool call and record it, with its start and end times, as a Tool record."""
        started_at = time.time()
        result = self._tools.execute(step.tool, step.args)
        self._monitor.add_tool_record(
            ToolRecord(
                plan_id=plan_id,
                tool=step.tool,
                args=step.args,
                reasoning=step.reasoning,
                outcome=result.outcome,
                message=result.message,
                started_at=started_at,
                ended_at=time.time(),
            )
        )
        return result

    def _build_context(self) -> str:
        """Format the live robot state and latest Scene, plus Memory's histories if attached."""
        robot_state_history: list[RobotState] = []
        scene_history: list[Scene] = []
        if self._memory is not None:
            robot_state_history = self._memory.get_robot_state_history()
            scene_history = self._memory.get_scene_history()
        return build_context(
            self._observation.get_robot_state(),
            self._observation.get_scene(),
            robot_state_history,
            scene_history,
            time.time(),
        )
