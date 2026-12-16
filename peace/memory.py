"""Memory — the Agent's bounded histories of past Robot states and Scenes."""

import threading
from collections import deque

from peace.schemas import RobotState, Scene


class Memory:
    """Thread-safe store of the last `window` past robot states and Scenes.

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
        self._scenes: deque[Scene] = deque(maxlen=window)

    def record_robot_state(self, robot_state: RobotState) -> None:
        """Append a robot-state snapshot, dropping the oldest beyond the window."""
        with self._lock:
            self._robot_states.append(robot_state)

    def record_scene(self, scene: Scene) -> None:
        """Append a past Scene, dropping the oldest beyond the window."""
        with self._lock:
            self._scenes.append(scene)

    def get_robot_state_history(self) -> list[RobotState]:
        """Return the past robot states, oldest first."""
        with self._lock:
            return list(self._robot_states)

    def get_scene_history(self) -> list[Scene]:
        """Return the past Scenes, oldest first."""
        with self._lock:
            return list(self._scenes)
