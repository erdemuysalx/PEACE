"""UAVTools reads the flight mode from the Memory node for its OFFBOARD checks."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from peace.core.config import PeaceSettings
from peace.services.constraint_enforcement_service import ConstraintEnforcementService


@pytest.mark.parametrize(
    ("mode", "expected_modes"), [("OFFBOARD", ["AUTO.LOITER"]), ("POSCTL", [])]
)
def test_stop_safely_loiters_only_when_memory_reports_offboard(
    ros_stubs, monkeypatch, mode, expected_modes
):
    from peace.nodes import memory
    from peace.platforms import uav_tools

    settings = PeaceSettings(_env_file=None)
    monkeypatch.setattr(memory, "get_settings", lambda: settings)
    monkeypatch.setattr(uav_tools.time, "sleep", lambda _: None)
    memory_node = memory.MemoryNode()
    tools = uav_tools.UAVTools(
        node=MagicMock(name="node"),
        memory=memory_node,
        constraint_svc=MagicMock(name="constraint_svc"),
        settings=settings,
    )
    modes: list[str] = []
    tools._set_mode = lambda mode, timeout=5.0: modes.append(mode) or True

    memory_node.subscriptions["/mavros/state"](
        SimpleNamespace(mode=mode, armed=True, connected=True)
    )
    tools.stop_safely()

    assert modes == expected_modes


def test_interrupt_ends_a_waypoint_wait_at_once_and_stop_safely_still_loiters(
    ros_stubs, monkeypatch
):
    from peace.nodes import memory
    from peace.platforms import uav_tools

    settings = PeaceSettings(
        _env_file=None, action_enable_control=True, action_command_timeout=30.0
    )
    monkeypatch.setattr(memory, "get_settings", lambda: settings)
    memory_node = memory.MemoryNode()
    tools = uav_tools.UAVTools(
        node=MagicMock(name="node"),
        memory=memory_node,
        constraint_svc=ConstraintEnforcementService(
            min_altitude=1.0, max_altitude=50.0, horizontal_limit=500.0
        ),
        settings=settings,
    )
    modes: list[str] = []
    tools._set_mode = lambda mode, timeout=5.0: modes.append(mode) or True
    tools._start_position_stream = lambda *_: None
    memory_node.subscriptions["/mavros/state"](
        SimpleNamespace(mode="OFFBOARD", armed=True, connected=True)
    )
    results: list[str] = []
    flight = threading.Thread(
        target=lambda: results.append(tools.execute("waypoint", {"x": 20.0, "y": 0.0, "z": 5.0}))
    )

    flight.start()
    time.sleep(0.5)
    started = time.time()
    tools.interrupt()
    flight.join(5.0)

    assert not flight.is_alive()
    assert time.time() - started < 0.5
    assert results == ["Interrupted: 'waypoint' stopped before completion"]
    tools.stop_safely()
    assert modes == ["AUTO.LOITER"]
