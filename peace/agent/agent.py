"""The Agent contract every agent strategy implements."""

import threading
import time
import uuid
from abc import ABC, abstractmethod

from peace.llm import LlmClient
from peace.nodes.observation import ObservationNode
from peace.platforms.robot_tools import RobotTools
from peace.schemas import (
    TERMINAL_MISSION_STATES,
    ExecutedStep,
    Mission,
    MissionState,
    RobotState,
    WorldModel,
)
from peace.system_prompts import build_context


class Agent(ABC):
    """Decision-making logic that turns one mission query into tool calls.

    An agent uses only the objects it is handed: it never publishes, never logs
    missions and never stops the robot. Drivers call `run` on a worker thread,
    read progress through `mission` from any thread, and may `cancel` the run.
    """

    def __init__(
        self,
        llm: LlmClient,
        observation: ObservationNode,
        tools: RobotTools,
        system_prompt: str,
        enable_memory: bool,
        memory_window: int,
    ) -> None:
        """Store the collaborators.

        Args:
            llm: Language model client.
            observation: Source of the current robot state, world model and their histories.
            tools: Tool set the agent executes steps with.
            system_prompt: System prompt sent with every language model call.
            enable_memory: Whether the context carries the robot-state and world-model histories.
            memory_window: Number of snapshots per history in the context.
        """
        self._llm = llm
        self._observation = observation
        self._tools = tools
        self._system_prompt = system_prompt
        self._enable_memory = enable_memory
        self._memory_window = memory_window
        self._lock = threading.Lock()
        self._mission: Mission | None = None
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

        The running tool is interrupted, no further steps or replans start, and
        the Mission ends as `aborted`. A language model call already in flight
        is not interrupted; the Mission ends when it returns.
        """
        with self._lock:
            if self._mission is not None and self._mission.state not in TERMINAL_MISSION_STATES:
                self._cancel_requested.set()
                self._tools.interrupt()

    @property
    def mission(self) -> Mission | None:
        """A copy of the current or last Mission, or None before the first run."""
        with self._lock:
            return self._mission.model_copy(deep=True) if self._mission is not None else None

    # ── Helpers for subclasses ────────────────────────────────────────────────

    def _start_mission(self, query: str) -> None:
        """Begin a new Mission in state `planning`.

        Raises:
            RuntimeError: If a mission is already running.
        """
        with self._lock:
            if self._mission is not None and self._mission.state not in TERMINAL_MISSION_STATES:
                raise RuntimeError("A mission is already running")
            self._cancel_requested.clear()
            self._tools.clear_interrupt()
            self._mission = Mission(
                mission_id=str(uuid.uuid4()),
                query=query,
                state="planning",
                message="Planning mission",
                started_at=time.time(),
            )

    def _update_mission(self, **changes) -> None:
        """Replace fields of the current Mission."""
        with self._lock:
            self._mission = self._mission.model_copy(update=changes)

    def _append_executed_step(self, step: ExecutedStep) -> None:
        """Add a step to the current Mission's executed steps."""
        with self._lock:
            steps = [*self._mission.executed_steps, step]
            self._mission = self._mission.model_copy(update={"executed_steps": steps})

    def _end_mission(self, state: MissionState, message: str) -> None:
        """Move the current Mission to a terminal state and stamp its end time."""
        self._update_mission(state=state, message=message, ended_at=time.time())

    def _build_context(self) -> str:
        """Format the current robot state and world model, plus their histories if enabled."""
        robot_state_history: list[RobotState] = []
        world_model_history: list[WorldModel] = []
        if self._enable_memory:
            robot_state_history = self._observation.get_robot_state_history(self._memory_window)
            world_model_history = self._observation.get_world_model_history(self._memory_window)
        return build_context(
            self._observation.get_robot_state(),
            self._observation.get_world_model(),
            robot_state_history,
            world_model_history,
            time.time(),
        )
