"""UAVTools reads the flight mode from the Memory node for its OFFBOARD checks."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from peace.core.config import PeaceSettings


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
