"""World model aggregation service — thread-safe environment observation collection."""

import threading
from collections import deque

from peace.schemas import WorldModel


class WorldModelAggregatorService:
    """
    Thread-safe aggregator for environment observations (localized objects).

    Nodes call the update_*() methods from ROS2 callbacks.
    The agent calls get_world_model() to obtain a complete snapshot for LLM reasoning.

    A single _world_model_lock covers the WorldModel snapshot and the history deque.
    """

    def __init__(self, context_window: int = 10, max_objects: int = 10) -> None:
        """Initialise the world model snapshot, bounded history deque, and thread lock."""
        self._max_objects = max_objects
        self._world_model = WorldModel()
        self._history: deque[WorldModel] = deque(maxlen=context_window)
        self._world_model_lock = threading.Lock()

    # ── Update methods (called from ROS2 callbacks) ──────────────────────────

    def update_objects(self, objects: list[dict]) -> None:
        """Store the latest localized objects (capped at max_objects) and snapshot to history."""
        with self._world_model_lock:
            self._world_model.objects = objects[: self._max_objects]
            self._history.append(self._world_model.model_copy())

    # ── Query methods (called from agent / LLM thread) ───────────────────────

    def get_world_model(self) -> WorldModel:
        """Return a complete snapshot of the world model."""
        with self._world_model_lock:
            return self._world_model.model_copy()

    def get_world_model_history(self, n: int) -> list[WorldModel]:
        """Return the last n world model snapshots taken on object updates, oldest first."""
        with self._world_model_lock:
            history = list(self._history)
        return history[-n:] if n < len(history) else history
