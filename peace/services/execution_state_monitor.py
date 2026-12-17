"""Execution state monitor: holds the Execution state of the running Mission and logs it."""

import os
import threading
import time
import uuid
from typing import Literal

from peace.schemas import (
    TERMINAL_MISSION_STATES,
    ExecutionState,
    MissionPlan,
    MissionState,
    RobotState,
    Scene,
    ToolRecord,
)

_MISSION_LOG_FILENAME = "missions.jsonl"


class ExecutionStateMonitor:
    """Holds one Execution state behind one lock, hands out deep copies and logs it.

    The agent records into it from its worker thread; any other thread may read it.
    Recording calls other than `start` require a started Mission; `log` requires an
    ended one.
    """

    def __init__(self, log_dir: str | None = None) -> None:
        """Start without an Execution state.

        Args:
            log_dir: Directory of the Mission log (`missions.jsonl`, created on the first
                append), or None to keep no Mission log.
        """
        self._lock = threading.Lock()
        self._state: ExecutionState | None = None
        self._log_dir = log_dir

    @property
    def execution_state(self) -> ExecutionState | None:
        """A deep copy of the current or last Execution state, or None before the first Mission."""
        with self._lock:
            return self._state.model_copy(deep=True) if self._state is not None else None

    @property
    def running(self) -> bool:
        """True while a Mission is started and not yet terminal."""
        with self._lock:
            return self._state is not None and self._state.state not in TERMINAL_MISSION_STATES

    def start(self, query: str) -> None:
        """Begin a new Mission in state `planning` with a fresh mission id and start time.

        Raises:
            RuntimeError: If a Mission is already running.
        """
        with self._lock:
            if self._state is not None and self._state.state not in TERMINAL_MISSION_STATES:
                raise RuntimeError("A mission is already running")
            self._state = ExecutionState(
                mission_id=str(uuid.uuid4()),
                query=query,
                state="planning",
                message="Planning mission",
                started_at=time.time(),
            )

    def set_state(self, state: Literal["planning", "executing"], message: str) -> None:
        """Move the running Mission to a non-terminal state; `end` handles terminal ones."""
        with self._lock:
            self._state.state = state
            self._state.message = message

    def add_plan(self, plan: MissionPlan) -> None:
        """Append a plan to the Mission's plans."""
        with self._lock:
            self._state.plans.append(plan.model_copy(deep=True))

    def add_tool_record(self, record: ToolRecord) -> None:
        """Append the Tool record of an executed tool call."""
        with self._lock:
            self._state.tool_records.append(record.model_copy(deep=True))

    def count_replan(self) -> None:
        """Increment the Mission's replan count."""
        with self._lock:
            self._state.replan_count += 1

    def end(self, state: MissionState, message: str) -> None:
        """Move the Mission to a terminal state with its reason and stamp its end time."""
        with self._lock:
            self._state.state = state
            self._state.message = message
            self._state.ended_at = time.time()

    def log(
        self,
        *,
        model: str,
        start_robot_state: RobotState,
        end_robot_state: RobotState,
        start_scene: Scene,
    ) -> ExecutionState:
        """Stamp the node-level fields on the ended Mission and append it to the Mission log.

        The line is written only when the monitor has a log directory.

        Returns:
            A deep copy of the stamped final Execution state.

        Raises:
            RuntimeError: If no Mission has ended.
        """
        with self._lock:
            if self._state is None or self._state.state not in TERMINAL_MISSION_STATES:
                raise RuntimeError("No ended mission to log")
            self._state.model = model
            self._state.start_robot_state = start_robot_state.model_copy(deep=True)
            self._state.end_robot_state = end_robot_state.model_copy(deep=True)
            self._state.start_scene = start_scene.model_copy(deep=True)
            if self._log_dir is not None:
                os.makedirs(self._log_dir, exist_ok=True)
                path = os.path.join(self._log_dir, _MISSION_LOG_FILENAME)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(self._state.model_dump_json() + "\n")
            return self._state.model_copy(deep=True)
