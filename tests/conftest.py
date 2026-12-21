"""Shared test fixtures: a fake detector and ROS module stubs."""

import sys
import types
from collections.abc import Callable, Iterator
from unittest.mock import MagicMock

import numpy as np
import pytest

from peace.schemas import Object

_ROS_MODULES = (
    "rclpy",
    "rclpy.node",
    "rclpy.callback_groups",
    "rclpy.client",
    "rclpy.executors",
    "rclpy.qos",
    "rclpy.signals",
    "cv_bridge",
    "geometry_msgs",
    "geometry_msgs.msg",
    "mavros_msgs",
    "mavros_msgs.msg",
    "mavros_msgs.srv",
    "nav_msgs",
    "nav_msgs.msg",
    "rcl_interfaces",
    "rcl_interfaces.msg",
    "rcl_interfaces.srv",
    "sensor_msgs",
    "sensor_msgs.msg",
    "std_msgs",
    "std_msgs.msg",
)


class FakeDetector:
    """Detector that returns canned Objects, or raises a canned error."""

    def __init__(self, objects: list[Object], error: Exception | None = None) -> None:
        self.objects = objects
        self.error = error
        self.frames: list[np.ndarray] = []

    @property
    def is_ready(self) -> bool:
        return True

    @property
    def error_message(self) -> str | None:
        return None

    def detect(self, image: np.ndarray) -> list[Object]:
        self.frames.append(image)
        if self.error is not None:
            raise self.error
        return [o.model_copy(deep=True) for o in self.objects]


@pytest.fixture
def fake_detector() -> Callable[..., FakeDetector]:
    """Factory for a FakeDetector returning the given Objects."""
    return FakeDetector


class _StubModule(types.ModuleType):
    """Module whose unknown attributes are MagicMocks (message classes, QoS enums, ...)."""

    def __getattr__(self, name: str) -> MagicMock:
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name=f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


class StubClock:
    """Stand-in for a node's ROS clock that only moves when `seconds` is set."""

    def __init__(self, seconds: float = 0.0) -> None:
        self.seconds = seconds

    def now(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(nanoseconds=round(self.seconds * 1e9))


class StubNode:
    """Stand-in for rclpy.node.Node that records publishers, subscriptions and timers."""

    def __init__(self, node_name: str, *args, **kwargs) -> None:
        self.node_name = node_name
        self.publishers: dict[str, MagicMock] = {}
        self.subscriptions: dict[str, Callable] = {}
        self.subscription_qos: dict[str, object] = {}
        self.timers: list[tuple[float, Callable]] = []
        self.clock = StubClock()
        self._logger = MagicMock(name="logger")

    def get_logger(self) -> MagicMock:
        return self._logger

    def get_clock(self) -> StubClock:
        return self.clock

    def create_subscription(
        self, msg_type, topic: str, callback: Callable, qos_profile: object, *args, **kwargs
    ) -> MagicMock:
        self.subscriptions[topic] = callback
        self.subscription_qos[topic] = qos_profile
        return MagicMock(name=f"subscription:{topic}")

    def create_publisher(self, msg_type, topic: str, *args, **kwargs) -> MagicMock:
        publisher = MagicMock(name=f"publisher:{topic}")
        self.publishers[topic] = publisher
        return publisher

    def create_timer(self, period: float, callback: Callable, *args, **kwargs) -> MagicMock:
        self.timers.append((period, callback))
        return MagicMock(name="timer")

    def create_client(self, srv_type, name: str, *args, **kwargs) -> MagicMock:
        return MagicMock(name=f"client:{name}")

    def destroy_node(self) -> None:
        pass


@pytest.fixture
def ros_stubs(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, types.ModuleType]]:
    """Replace ROS 2 packages in sys.modules with stubs so peace.nodes and peace.platforms import.

    Modules under peace.nodes and peace.platforms imported during the test are evicted
    afterwards so they never leak stubbed ROS symbols into other tests.
    """
    stubs: dict[str, types.ModuleType] = {name: _StubModule(name) for name in _ROS_MODULES}
    stubs["rclpy.node"].__dict__["Node"] = StubNode
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    _evict_ros_dependent_modules()
    yield stubs
    _evict_ros_dependent_modules()


def _evict_ros_dependent_modules() -> None:
    for name in list(sys.modules):
        if name.startswith(("peace.agent", "peace.nodes", "peace.platforms")):
            del sys.modules[name]
