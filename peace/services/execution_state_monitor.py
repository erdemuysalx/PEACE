"""Execution state monitor: holds the Execution state of the running Mission."""

import threading
import time
import uuid
from typing import Literal

from peace.schemas import (
    TERMINAL_MISSION_STATES,
    ExecutionState,
    MissionPlan,
    MissionState,
    ToolRecord,
)


class ExecutionStateMonitor:
    """Holds one Execution state behind one lock and hands out deep copies of it.

    The agent records into it from its worker thread; any other thread may read it.
    Recording calls other than `start` require a started Mission.
    """

    def __init__(self) -> None:
        """Start without an Execution state."""
        self._lock = threading.Lock()
        self._state: ExecutionState | None = None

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
