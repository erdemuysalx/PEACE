"""Memory — the Agent's bounded histories of past Robot states and World models."""

import threading
from collections import deque

from peace.schemas import RobotState, WorldModel


class Memory:
    """Thread-safe store of the last `window` past robot states and world models.

    Memory holds only snapshots recorded into it, never the live ones; whoever
    feeds it decides when to record. Histories are returned oldest first.
    """

    def __init__(self, window: int) -> None:
        """Create empty histories that keep the last `window` snapshots each.

        Args:
            window: Number of snapshots kept per history.
        """
        self._lock = threading.Lock()
        self._robot_states: deque[RobotState] = deque(maxlen=window)
        self._world_models: deque[WorldModel] = deque(maxlen=window)

    def record_robot_state(self, robot_state: RobotState) -> None:
        """Append a robot-state snapshot, dropping the oldest beyond the window."""
        with self._lock:
            self._robot_states.append(robot_state)

    def record_world_model(self, world_model: WorldModel) -> None:
        """Append a world-model snapshot, dropping the oldest beyond the window."""
        with self._lock:
            self._world_models.append(world_model)

    def get_robot_state_history(self) -> list[RobotState]:
        """Return the past robot states, oldest first."""
        with self._lock:
            return list(self._robot_states)

    def get_world_model_history(self) -> list[WorldModel]:
        """Return the past world models, oldest first."""
        with self._lock:
            return list(self._world_models)
