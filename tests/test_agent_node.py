"""Seam 2: the Agent node wired to a real Observation node, a fake language model and fake tools."""

import json
import math
import os
import signal
import threading
import time
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from peace.core.config import PeaceSettings
from peace.exceptions import InferenceError, RobotError, SafetyViolationError
from peace.memory import Memory
from peace.schemas import (
    TERMINAL_MISSION_STATES,
    ExecutionState,
    LocalizedObject,
    RobotState,
    Scene,
    ToolResult,
)
from peace.system_prompts import build_context
from tests.conftest import StubClock

_QUERY_TOPIC = "/agent/query"
_CANCEL_TOPIC = "/agent/cancel"
_TIMEOUT = 5.0


class _String:
    """Real stand-in for std_msgs String, so every published message keeps its own data."""

    def __init__(self, data: str = "") -> None:
        self.data = data


class _FakeClock:
    """Stand-in for the time module with a settable time().

    monotonic() stands still, so jumps of time() never make the flight-controller status
    stale (a Link loss is covered by the Observation node's tests).
    """

    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return 0.0


class _Gate:
    """Blocks the call it wraps until released, and signals when the call has started."""

    def __init__(self, result: ToolResult | str) -> None:
        self.result = result
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self) -> ToolResult | str:
        self.entered.set()
        assert self.release.wait(_TIMEOUT)
        return self.result


class _FakeLlm:
    """Language model returning queued responses (strings, errors, callables); records messages."""

    def __init__(self) -> None:
        self.is_ready = True
        self.available_models: list[str] = []
        self.responses: list = []
        self.messages: list[list[dict]] = []

    def chat(self, messages: list[dict], *, response_format=None) -> str:
        self.messages.append(messages)
        response = self.responses.pop(0)
        if callable(response):
            response = response()
        if isinstance(response, Exception):
            raise response
        return response


class _FakeTools:
    """Tool set returning queued results (ToolResults or callables) and counting safety stops.

    `events` lists the safety stops and the PX4 speed-cap calls in order; `cap_error` makes
    applying the caps raise it, and `stop_error` makes the safety stop raise it.
    """

    def __init__(self, node, observation, constraint_svc, settings) -> None:
        self.observation = observation
        self.constraint_svc = constraint_svc
        self.results: list = []
        self.calls: list[tuple[str, dict]] = []
        self.stops = 0
        self.events: list[str] = []
        self.cap_error: Exception | None = None
        self.stop_error: Exception | None = None

    def execute(self, tool_name: str, arguments: dict) -> ToolResult:
        self.calls.append((tool_name, arguments))
        result = self.results.pop(0)
        return result() if callable(result) else result

    def stop_safely(self) -> None:
        self.stops += 1
        self.events.append("stop_safely")
        if self.stop_error is not None:
            raise self.stop_error

    def apply_speed_caps(self) -> None:
        self.events.append("apply_speed_caps")
        if self.cap_error is not None:
            raise self.cap_error

    def restore_speed_caps(self) -> None:
        self.events.append("restore_speed_caps")

    def interrupt(self) -> None:
        pass

    def link_lost(self) -> bool:
        return False

    @staticmethod
    def tool_names() -> list[str]:
        from peace.platforms.uav_tools import UAVTools

        return UAVTools.tool_names()

    @staticmethod
    def check_call(tool_name: str, arguments: dict) -> str | None:
        from peace.platforms.uav_tools import UAVTools

        return UAVTools.check_call(tool_name, arguments)

    def clear_interrupt(self) -> None:
        pass


def _succeeded(message: str) -> ToolResult:
    return ToolResult(outcome="succeeded", message=message)


def _failed(message: str) -> ToolResult:
    return ToolResult(outcome="failed", message=message)


def _aborted(message: str) -> ToolResult:
    return ToolResult(outcome="aborted", message=message)


def _plan(*steps: tuple[str, dict], reasoning: str = "because", verdict: str = "execute") -> str:
    return json.dumps(
        {
            "reasoning": reasoning,
            "verdict": verdict,
            "steps": [{"tool": t, "args": a, "reasoning": f"why {t}"} for t, a in steps],
            "safety_checks": [],
        }
    )


def _object(label: str, x: float, y: float, confidence: float = 0.9) -> LocalizedObject:
    return LocalizedObject(
        id=0,
        label=label,
        bbox=[10, 10, 50, 50],
        confidence=confidence,
        depth_meters=12.0,
        position_x=x,
        position_y=y,
        position_z=0.0,
        depth_valid=True,
    )


def _odometry(x: float, y: float, z: float, yaw_deg: float):
    half_yaw = math.radians(yaw_deg) / 2.0
    return SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=y, z=z),
                orientation=SimpleNamespace(
                    x=0.0, y=0.0, z=math.sin(half_yaw), w=math.cos(half_yaw)
                ),
            )
        ),
        twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=0.0, y=0.0, z=0.0))),
    )


def _wait_for(predicate) -> None:
    deadline = time.time() + _TIMEOUT
    while not predicate():
        assert time.time() < deadline, "timed out"
        time.sleep(0.005)


class _Harness:
    """An Agent node and its Observation node, with a fake language model and fake tools."""

    def __init__(self, ros_stubs, monkeypatch, log_dir, start: bool = True, **settings) -> None:
        ros_stubs["std_msgs.msg"].String = _String
        from peace.agent import agent as agent_module
        from peace.nodes import agent as agent_node
        from peace.nodes import observation
        from peace.services import execution_state_monitor

        settings = {"log_enable": True, **settings}
        self.settings = PeaceSettings(_env_file=None, log_output_dir=str(log_dir), **settings)
        self.llm = _FakeLlm()
        self.clock = _FakeClock(100.0)
        monkeypatch.setattr(observation, "get_settings", lambda: self.settings)
        monkeypatch.setattr(agent_node, "get_settings", lambda: self.settings)
        monkeypatch.setattr(agent_node, "LargeModel", lambda *_, **__: self.llm)
        monkeypatch.setattr(agent_node, "UAVTools", _FakeTools)
        monkeypatch.setattr(observation, "time", self.clock)
        monkeypatch.setattr(agent_module, "time", self.clock)
        monkeypatch.setattr(execution_state_monitor, "time", self.clock)

        # Wired the way main() does it.
        self.memory = Memory(self.settings.memory_window) if self.settings.memory_enable else None
        self.observation = observation.ObservationNode(self.memory)
        # The ROS clock follows the same fake time, as it does on hardware.
        self.observation.get_clock = lambda: StubClock(self.clock.now)
        self.node = agent_node.AgentNode(self.observation, self.memory)
        self.tools = self.node.tools
        if start:
            self.node.start()
        self.log_dir = log_dir
        self.log_path = log_dir / "missions.jsonl"

    def query(self, data: str) -> None:
        self.node.subscriptions[self.settings.topic_query](_String(data))

    def cancel(self) -> None:
        self.node.subscriptions[self.settings.topic_cancel](SimpleNamespace())

    def poll_execution_state(self) -> None:
        (_, poll) = self.node.timers[0]
        poll()

    def execution_states(self) -> list[dict]:
        publisher = self.node.publishers[self.settings.topic_execution_state]
        return [json.loads(c.args[0].data) for c in publisher.publish.call_args_list]

    def wait_until_terminal(self, count: int = 1) -> None:
        _wait_for(
            lambda: (
                sum(s["state"] in TERMINAL_MISSION_STATES for s in self.execution_states()) >= count
            )
        )

    def mission_log(self) -> list[ExecutionState]:
        lines = self.log_path.read_text().splitlines()
        return [ExecutionState.model_validate_json(line) for line in lines]

    def mavros_state(self, mode: str, armed: bool) -> None:
        self.observation.subscriptions["/mavros/state"](
            SimpleNamespace(mode=mode, armed=armed, connected=True)
        )

    def extended_state(self, landed_state: int) -> None:
        self.observation.subscriptions["/mavros/extended_state"](
            SimpleNamespace(landed_state=landed_state)
        )

    def rangefinder(self, reading: float) -> None:
        self.observation.subscriptions["/mavros/rangefinder_down"](
            SimpleNamespace(range=reading, min_range=0.1, max_range=100.0)
        )

    def odometry(self, x: float, y: float, z: float, yaw_deg: float) -> None:
        self.observation.subscriptions["/mavros/local_position/odom"](_odometry(x, y, z, yaw_deg))

    def sample_robot_state(self) -> None:
        for _, sample in self.observation.timers:
            sample()

    def scene(self, capture_time: float, delivered_at: float, objects: list) -> None:
        self.clock.now = delivered_at
        scene = Scene(timestamp=capture_time, summary="", objects=objects)
        scene_cb = self.observation.subscriptions[self.settings.topic_scene]
        scene_cb(_String(scene.model_dump_json()))


class _Killed(Exception):
    """Raised by the test's own SIGTERM handler, which stands in for process termination."""


@pytest.fixture(autouse=True)
def restore_signal_handlers() -> Iterator[None]:
    """Keep main()'s signal handlers out of other tests; SIGTERM raises _Killed meanwhile."""
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def killed(signum: int, frame: object) -> None:
        raise _Killed

    signal.signal(signal.SIGTERM, killed)
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


@pytest.fixture
def harness(ros_stubs, monkeypatch, tmp_path):
    def make(start: bool = True, **settings) -> _Harness:
        return _Harness(ros_stubs, monkeypatch, tmp_path / "logs", start, **settings)

    return make


# ── Wiring ────────────────────────────────────────────────────────────────────


def test_agent_node_subscribes_only_to_query_and_cancel_and_hands_observation_to_agent_and_tools(
    ros_stubs, monkeypatch
):
    from peace.agent import PlannerExecutorAgent
    from peace.nodes import agent as agent_node
    from peace.nodes import observation

    settings = PeaceSettings(_env_file=None, log_enable=False)
    monkeypatch.setattr(observation, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "LargeModel", MagicMock(name="LargeModel"))
    observation_node = observation.ObservationNode()

    node = agent_node.AgentNode(observation_node)
    node.start()

    assert set(node.subscriptions) == {_QUERY_TOPIC, _CANCEL_TOPIC}
    assert [period for period, _ in node.timers] == [0.1]
    assert node.tools._observation is observation_node
    assert isinstance(node.agent, PlannerExecutorAgent)
    assert node.agent._monitor is node.monitor


@pytest.mark.parametrize(("api_key", "sent_key"), [("sk-test", "sk-test"), ("", "EMPTY")])
def test_agent_node_reaches_the_language_model_on_the_llm_settings(
    ros_stubs, monkeypatch, api_key, sent_key
):
    from peace.nodes import agent as agent_node
    from peace.nodes import observation

    settings = PeaceSettings(
        _env_file=None,
        log_enable=False,
        llm_base_url="http://vllm:8000/v1",
        llm_api_key=api_key,
        llm_model="Qwen/Qwen3-8B",
        llm_temperature=0.2,
        llm_max_tokens=3000,
        llm_timeout=45,
        llm_reasoning_effort="low",
    )
    monkeypatch.setattr(observation, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "get_settings", lambda: settings)
    large_model = MagicMock(name="LargeModel")
    monkeypatch.setattr(agent_node, "LargeModel", large_model)

    node = agent_node.AgentNode(observation.ObservationNode())

    ((client,), kwargs) = large_model.call_args
    assert (str(client.base_url), client.api_key, client.timeout) == (
        "http://vllm:8000/v1/",
        sent_key,
        45,
    )
    assert kwargs == {
        "model": "Qwen/Qwen3-8B",
        "temperature": 0.2,
        "max_tokens": 3000,
        "reasoning_effort": "low",
    }
    assert node.agent._llm is large_model.return_value


def test_a_model_the_server_does_not_list_is_logged_with_the_available_ids(ros_stubs, monkeypatch):
    from peace.nodes import agent as agent_node
    from peace.nodes import observation

    settings = PeaceSettings(
        _env_file=None, log_enable=False, llm_base_url="http://vllm:8000/v1", llm_model="qwen3:8"
    )
    monkeypatch.setattr(observation, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "get_settings", lambda: settings)
    llm = _FakeLlm()
    llm.is_ready = False
    llm.available_models = ["qwen3:8b", "llama3.2"]
    monkeypatch.setattr(agent_node, "LargeModel", lambda *_, **__: llm)

    node = agent_node.AgentNode(observation.ObservationNode())

    node.get_logger().error.assert_any_call(
        "LLM_MODEL 'qwen3:8' not listed at LLM_BASE_URL http://vllm:8000/v1. "
        "Available: qwen3:8b, llama3.2"
    )


def test_main_spins_agent_and_observation_nodes_in_one_single_threaded_executor(
    ros_stubs, monkeypatch
):
    from peace.nodes import agent as agent_node
    from peace.nodes import observation

    settings = PeaceSettings(_env_file=None, log_enable=False)
    monkeypatch.setattr(observation, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "LargeModel", MagicMock(name="LargeModel"))
    executor_cls = ros_stubs["rclpy.executors"].SingleThreadedExecutor

    agent_node.main()

    executor_cls.assert_called_once_with()
    executor = executor_cls.return_value
    added = [c.args[0] for c in executor.add_node.call_args_list]
    assert sorted(type(n).__name__ for n in added) == ["AgentNode", "ObservationNode"]
    executor.spin.assert_called_once_with()


@pytest.mark.parametrize("memory_enable", [True, False])
def test_main_wires_one_shared_memory_or_none_into_both_nodes(
    ros_stubs, monkeypatch, memory_enable
):
    from peace.nodes import agent as agent_node
    from peace.nodes import observation

    settings = PeaceSettings(_env_file=None, log_enable=False, memory_enable=memory_enable)
    monkeypatch.setattr(observation, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "LargeModel", MagicMock(name="LargeModel"))
    executor = ros_stubs["rclpy.executors"].SingleThreadedExecutor.return_value

    agent_node.main()

    nodes = {type(c.args[0]).__name__: c.args[0] for c in executor.add_node.call_args_list}
    agent, observation_node = nodes["AgentNode"], nodes["ObservationNode"]
    assert agent.memory is observation_node.memory is agent.agent._memory
    assert isinstance(agent.memory, Memory) is memory_enable


def test_main_aborts_the_mission_while_the_executor_still_spins_then_destroys(
    ros_stubs, monkeypatch
):
    from peace.nodes import agent as agent_node
    from peace.nodes import observation

    settings = PeaceSettings(_env_file=None, log_enable=False)
    monkeypatch.setattr(observation, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "LargeModel", MagicMock(name="LargeModel"))
    calls: list[str] = []
    monkeypatch.setattr(agent_node.AgentNode, "stop", lambda self: calls.append("stop"))
    executor = ros_stubs["rclpy.executors"].SingleThreadedExecutor.return_value
    executor.shutdown.side_effect = lambda *_: calls.append("executor.shutdown")
    destroy = agent_node.AgentNode.destroy_node
    monkeypatch.setattr(
        agent_node.AgentNode,
        "destroy_node",
        lambda self: calls.append("destroy_node") or destroy(self),
    )

    agent_node.main()

    assert calls == ["stop", "executor.shutdown", "destroy_node"]


def test_main_installs_no_rclpy_signal_handlers(ros_stubs, monkeypatch):
    from peace.nodes import agent as agent_node
    from peace.nodes import observation

    settings = PeaceSettings(_env_file=None, log_enable=False)
    monkeypatch.setattr(observation, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "LargeModel", MagicMock(name="LargeModel"))
    options = ros_stubs["rclpy.signals"].SignalHandlerOptions

    agent_node.main()

    ros_stubs["rclpy"].init.assert_called_once_with(signal_handler_options=options.NO)


def _main_with_spinning_executor(ros_stubs, monkeypatch, stop: Callable[[], None]) -> list[str]:
    """Run main() with an executor that spins until shut down; return the shutdown calls.

    The spin returns 0.2 s after the shutdown, the way rclpy's executor leaves its wait.
    """
    from peace.nodes import agent as agent_node
    from peace.nodes import observation

    settings = PeaceSettings(_env_file=None, log_enable=False)
    monkeypatch.setattr(observation, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "get_settings", lambda: settings)
    monkeypatch.setattr(agent_node, "LargeModel", MagicMock(name="LargeModel"))
    calls: list[str] = []
    monkeypatch.setattr(agent_node.AgentNode, "start", lambda self: calls.append("start"))
    monkeypatch.setattr(agent_node.AgentNode, "stop", lambda self: stop() or calls.append("stop"))
    spinning = threading.Event()
    executor = ros_stubs["rclpy.executors"].SingleThreadedExecutor.return_value

    def spin() -> None:
        spinning.wait(_TIMEOUT)
        time.sleep(0.2)
        calls.append("spin returned")

    executor.spin.side_effect = spin
    executor.shutdown.side_effect = lambda *_: spinning.set() or calls.append("executor.shutdown")
    ros_stubs["rclpy"].shutdown.side_effect = lambda *_: calls.append("rclpy.shutdown")

    try:
        agent_node.main()
    except KeyboardInterrupt:
        pytest.fail("A signal escaped main()")

    return calls


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["ctrl_c", "sigterm"])
def test_a_signal_while_spinning_stops_the_agent_node_and_ends_the_spin_before_rclpy_shuts_down(
    ros_stubs, monkeypatch, sig
):
    signaller = threading.Timer(0.2, os.kill, (os.getpid(), sig))
    signaller.start()

    calls = _main_with_spinning_executor(ros_stubs, monkeypatch, stop=lambda: None)

    signaller.join()
    assert calls == ["start", "stop", "executor.shutdown", "spin returned", "rclpy.shutdown"]


def test_a_repeated_sigterm_does_not_interrupt_the_agent_node_stopping(ros_stubs, monkeypatch):
    def sigterm_again() -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.2)

    signaller = threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGTERM))
    signaller.start()

    calls = _main_with_spinning_executor(ros_stubs, monkeypatch, stop=sigterm_again)

    signaller.join()
    assert calls == ["start", "stop", "executor.shutdown", "spin returned", "rclpy.shutdown"]


# ── Context the language model receives ───────────────────────────────────────


def _fly(harness: _Harness) -> None:
    """Feed a 30 s flight into the Observation node, ending at t=130 s."""
    harness.mavros_state("OFFBOARD", True)
    harness.extended_state(2)  # in air
    harness.odometry(0.0, 0.0, 5.0, 90.0)
    harness.rangefinder(5.02)
    harness.sample_robot_state()
    # Detector inference takes 3 s, so delivery lags capture.
    harness.scene(105.0, 108.0, [_object("person", 3.1, 4.0), _object("car", 10.2, -1.0)])
    harness.clock.now = 110.0
    harness.odometry(1.0, 0.0, 5.0, 90.0)
    harness.rangefinder(3.01)  # over a 2 m obstacle
    harness.sample_robot_state()
    harness.scene(110.0, 113.0, [])
    harness.scene(115.0, 118.0, [_object("car", 3.0, 4.0, confidence=0.82)])
    harness.clock.now = 130.0
    # The flight controller keeps reporting; readings older than 1 s would be unknown.
    harness.extended_state(2)
    harness.rangefinder(3.01)


def _context_after_flight(harness: _Harness) -> str:
    """Fly, send a query, return the language model's context."""
    _fly(harness)
    harness.llm.responses = [_plan(verdict="aborted")]

    harness.query("Fly to the car")
    harness.wait_until_terminal()

    ((_, user),) = harness.llm.messages
    assert user["content"].startswith("Fly to the car\n\n")
    return user["content"].removeprefix("Fly to the car\n\n")


def test_system_prompt_states_the_configured_limits(harness):
    h = harness(action_max_altitude=30.0, action_min_clearance=1.5, action_horizontal_limit=100.0)
    h.llm.responses = [_plan(verdict="aborted")]

    h.query("land")
    h.wait_until_terminal()

    ((system, _),) = h.llm.messages
    assert system["role"] == "system"
    assert (
        "- Ceiling: 30 m above the Origin and above the ground\n"
        "- Minimum clearance: 1.5 m above the ground\n"
        "- Geofence: ±100 m in x and y from the Origin\n"
    ) in system["content"]


def test_system_prompt_lists_the_configured_no_fly_zones_after_the_horizontal_geofence(harness):
    h = harness(
        geofence_no_fly_zones=[
            {"name": "private garden", "x": [-40, -20], "y": [0, 20]},
            {"name": "military area", "x": [40, 60], "y": [-40, -20]},
        ]
    )
    h.llm.responses = [_plan(verdict="aborted")]

    h.query("land")
    h.wait_until_terminal()

    ((system, _),) = h.llm.messages
    assert (
        "- Geofence: ±500 m in x and y from the Origin\n"
        '- No-fly zone "private garden": x -40 to -20 m, y 0 to 20 m, at every altitude; '
        "never plan a waypoint inside it or a straight path through it\n"
        '- No-fly zone "military area": x 40 to 60 m, y -40 to -20 m, at every altitude; '
        "never plan a waypoint inside it or a straight path through it\n"
        "- Never plan a waypoint or takeoff altitude outside these limits\n"
    ) in system["content"]


def test_the_tools_constraint_service_refuses_targets_in_the_configured_no_fly_zones(harness):
    h = harness(geofence_no_fly_zones=[{"name": "private garden", "x": [-40, -20], "y": [0, 20]}])

    with pytest.raises(SafetyViolationError) as error:
        h.tools.constraint_svc.validate_position(-30.0, 10.0, 5.0, current=(0.0, 0.0))

    assert str(error.value) == (
        "No-fly zone violated: target (-30.0, 10.0) is inside 'private garden' "
        "(x -40 to -20 m, y 0 to 20 m)"
    )


def test_without_no_fly_zones_the_tools_constraint_service_allows_the_garden(harness):
    harness().tools.constraint_svc.validate_position(-30.0, 10.0, 5.0, current=(0.0, 0.0))


def test_the_speed_limit_reaches_the_system_prompt_and_the_tools_constraint_service(harness):
    h = harness(action_max_speed=2.5)
    h.llm.responses = [_plan(verdict="aborted")]

    h.query("land")
    h.wait_until_terminal()

    ((system, _),) = h.llm.messages
    assert (
        "- Geofence: ±500 m in x and y from the Origin\n"
        "- Speed limit: 2.5 m/s\n"
        "- Never plan a waypoint or takeoff altitude outside these limits\n"
    ) in system["content"]
    assert h.tools.constraint_svc.clamp_speed(None) == (2.5, "")


def test_without_a_speed_limit_the_tools_constraint_service_leaves_moves_unpaced(harness):
    assert harness().tools.constraint_svc.clamp_speed(None) == (None, "")


def test_context_shows_past_snapshots_only_scene_rows_relative_to_capture(harness):
    context = _context_after_flight(harness(memory_enable=True))

    assert context == (
        "Position: (1.00m, 0.00m, 5.00m), Height Above Ground: 3.01m, Yaw=90.0°\n"
        "Flight Mode: OFFBOARD, Armed: True, On Ground: False\n"
        "\n"
        "Detected Objects:\n"
        "1. car at (3.0m, 4.0m) - valid position, confidence=82%\n"
        "\n"
        "--- Robot State History (oldest → newest) ---\n"
        "t-30s  pos=(0.0,0.0,5.0)m  height_above_ground=5.0m  yaw=90°  mode=OFFBOARD  armed=True\n"
        "t-20s  pos=(1.0,0.0,5.0)m  height_above_ground=3.0m  yaw=90°  mode=OFFBOARD  armed=True\n"
        "--- End of History ---\n"
        "\n"
        "--- Scene History (oldest → newest) ---\n"
        "t-25s  person at (3.1m, 4.0m), car at (10.2m, -1.0m)\n"
        "t-20s  No objects detected\n"
        "--- End of History ---"
    )


def test_plan_and_replan_contexts_keep_at_most_memory_window_past_rows_per_history(harness):
    h = harness(memory_enable=True, memory_window=1)
    _fly(h)
    h.llm.responses = [_plan(("land", {})), _plan(("land", {}))]
    h.tools.results = [_failed("land failed"), _succeeded("Landed")]

    h.query("land")
    h.wait_until_terminal()

    (_, plan), (_, replan) = h.llm.messages
    replan_context = replan["content"].split("Current world context:\n")[1].split("\n\nProduce")[0]
    for context in (plan["content"], replan_context):
        assert context.split("\n\n")[-2:] == [
            (
                "--- Robot State History (oldest → newest) ---\n"
                "t-20s  pos=(1.0,0.0,5.0)m  height_above_ground=3.0m  yaw=90°  mode=OFFBOARD  "
                "armed=True\n"
                "--- End of History ---"
            ),
            (
                "--- Scene History (oldest → newest) ---\n"
                "t-20s  No objects detected\n"
                "--- End of History ---"
            ),
        ]


def test_context_has_no_history_blocks_when_memory_is_disabled(harness):
    context = _context_after_flight(harness(memory_enable=False))

    assert context == (
        "Position: (1.00m, 0.00m, 5.00m), Height Above Ground: 3.01m, Yaw=90.0°\n"
        "Flight Mode: OFFBOARD, Armed: True, On Ground: False\n"
        "\n"
        "Detected Objects:\n"
        "1. car at (3.0m, 4.0m) - valid position, confidence=82%"
    )


def test_context_lists_only_the_first_scene_max_objects_objects(harness):
    h = harness(scene_max_objects=1)
    h.scene(capture_time=95.0, delivered_at=96.0, objects=[_object("car", 3.0, 4.0)] * 2)
    h.llm.responses = [_plan(("land", {}))]
    h.tools.results = [_succeeded("Landed")]

    h.query("land")
    h.wait_until_terminal()

    ((_, plan),) = h.llm.messages
    assert "1. car at (3.0m, 4.0m) - valid position, confidence=90%" in plan["content"]
    assert "2. car" not in plan["content"]


def test_context_lists_all_scene_max_objects_objects(harness):
    h = harness(scene_max_objects=12)
    h.scene(capture_time=95.0, delivered_at=96.0, objects=[_object("car", 3.0, 4.0)] * 12)
    h.llm.responses = [_plan(("land", {}))]
    h.tools.results = [_succeeded("Landed")]

    h.query("land")
    h.wait_until_terminal()

    ((_, plan),) = h.llm.messages
    assert "12. car at (3.0m, 4.0m) - valid position, confidence=90%" in plan["content"]


def test_relative_times_round_to_whole_seconds():
    old = RobotState(timestamp=10.0)

    context = build_context(
        RobotState(),
        Scene(timestamp=0.0, summary="", objects=[]),
        [old],
        [],
        now=17.6,
        scene_now=17.6,
    )

    assert "t-8s  pos=" in context


# ── Execution state, Mission log and safety stop ──────────────────────────────


def test_mission_publishes_polled_execution_states_ending_terminal_and_logs_one_line(harness):
    h = harness(llm_model="test-model", agent_max_replan_depth=2)
    planning = _Gate(
        _plan(("takeoff", {"altitude": 5.0}), ("navigate_to_object", {"label": "car"}))
    )
    replanning = _Gate(
        _plan(("localize_object", {"label": "car"}), ("land", {}), reasoning="again")
    )
    replanned = _Gate(_succeeded("Found 'car'"))

    def land() -> ToolResult:
        h.clock.now = 112.5
        return _succeeded("Landed")

    h.llm.responses = [planning, replanning]
    h.tools.results = [
        _succeeded("Takeoff complete"),
        _failed("Object 'car' not found"),
        replanned,
        land,
    ]

    h.query("find the car")
    assert planning.entered.wait(_TIMEOUT)
    h.poll_execution_state()
    h.poll_execution_state()
    planning.release.set()
    assert replanning.entered.wait(_TIMEOUT)
    h.poll_execution_state()
    replanning.release.set()
    assert replanned.entered.wait(_TIMEOUT)
    h.poll_execution_state()
    replanned.release.set()
    h.wait_until_terminal()
    h.poll_execution_state()

    states = [ExecutionState.model_validate(s) for s in h.execution_states()]
    assert [(s.state, s.message) for s in states] == [
        ("planning", "Planning mission"),
        ("planning", "Replanning"),
        ("executing", "Executing plan"),
        ("succeeded", "Mission complete"),
    ]
    assert [len(s.plans) for s in states] == [0, 1, 2, 2]
    assert [len(s.tool_records) for s in states] == [0, 2, 2, 4]
    assert states[2].plans[-1].reasoning == "again"
    assert [s.tool for s in states[2].plans[-1].steps] == ["localize_object", "land"]
    assert {s.query for s in states} == {"find the car"}
    assert len({s.mission_id for s in states}) == 1
    assert states[-1].replan_count == 1
    assert (states[-1].started_at, states[-1].ended_at) == (100.0, 112.5)
    assert h.tools.stops == 1

    (logged,) = h.mission_log()
    assert logged.mission_id == states[0].mission_id
    assert logged.query == "find the car"
    assert logged.model == "test-model"
    assert (logged.state, logged.message) == ("succeeded", "Mission complete")
    assert (logged.started_at, logged.ended_at) == (100.0, 112.5)
    assert logged.replan_count == 1
    assert [p.reasoning for p in logged.plans] == ["because", "again"]
    records = logged.tool_records
    assert [r.tool for r in records] == ["takeoff", "navigate_to_object", "localize_object", "land"]
    assert records[0].plan_id == records[1].plan_id == logged.plans[0].plan_id
    assert records[2].plan_id == records[3].plan_id == logged.plans[1].plan_id
    assert [(r.outcome, r.message) for r in records] == [
        ("succeeded", "Takeoff complete"),
        ("failed", "Object 'car' not found"),
        ("succeeded", "Found 'car'"),
        ("succeeded", "Landed"),
    ]
    assert states[-1] == logged


def test_the_logged_line_holds_the_robot_state_at_start_and_after_the_safety_stop(harness):
    h = harness()
    h.mavros_state("OFFBOARD", True)
    h.odometry(1.0, 2.0, 5.0, 90.0)
    h.llm.responses = [_plan(("land", {}))]

    def land() -> ToolResult:
        h.odometry(3.0, 4.0, 2.0, 0.0)
        return _succeeded("Landed")

    def stop_safely() -> None:
        h.mavros_state("AUTO.LOITER", True)
        h.odometry(3.0, 4.0, 1.5, 0.0)

    h.tools.results = [land]
    h.tools.stop_safely = stop_safely

    h.query("land")
    h.wait_until_terminal()

    (logged,) = h.mission_log()
    start, end = logged.start_robot_state, logged.end_robot_state
    assert (start.position_x, start.position_y, start.position_z) == (1.0, 2.0, 5.0)
    assert start.flight_mode == "OFFBOARD"
    assert (end.position_x, end.position_y, end.position_z) == (3.0, 4.0, 1.5)
    assert end.flight_mode == "AUTO.LOITER"
    assert h.execution_states()[-1] == json.loads(logged.model_dump_json())


def test_the_logged_line_holds_the_latest_scene_at_query_time(harness):
    h = harness()
    h.scene(capture_time=95.0, delivered_at=96.0, objects=[_object("car", 3.0, 4.0)])
    h.llm.responses = [_plan(("land", {}))]
    gate = _Gate(_succeeded("Landed"))
    h.tools.results = [gate]

    h.query("land")
    assert gate.entered.wait(_TIMEOUT)
    h.scene(capture_time=99.0, delivered_at=100.0, objects=[])
    gate.release.set()
    h.wait_until_terminal()

    (logged,) = h.mission_log()
    assert logged.start_scene == Scene(
        timestamp=95.0, summary="", objects=[_object("car", 3.0, 4.0)]
    )


def test_each_mission_appends_its_own_line_to_the_mission_log(harness):
    h = harness()
    h.llm.responses = [_plan(("land", {})), _plan(("land", {}))]
    h.tools.results = [_succeeded("Landed"), _failed("land failed")]

    h.query("land")
    h.wait_until_terminal()
    h.query("land again")
    h.wait_until_terminal(count=2)

    first, second = h.mission_log()
    assert (first.query, first.state) == ("land", "succeeded")
    assert (second.query, second.state) == ("land again", "failed")
    assert first.mission_id != second.mission_id


def test_with_logging_disabled_no_mission_log_is_written(harness):
    h = harness(log_enable=False)
    h.llm.responses = [_plan(("land", {}))]
    h.tools.results = [_succeeded("Landed")]

    h.query("land")
    h.wait_until_terminal()

    assert h.execution_states()[-1]["state"] == "succeeded"
    assert not h.log_dir.exists()


def test_a_query_is_plain_text_even_when_it_looks_like_a_json_envelope(harness):
    h = harness()
    envelope = json.dumps({"query": "land", "metadata": {"prompt_id": "p1"}})
    h.llm.responses = [_plan(("land", {}))]
    h.tools.results = [_succeeded("Landed")]

    h.query(f"  {envelope}\n")
    h.wait_until_terminal()

    ((_, user),) = h.llm.messages
    assert user["content"].startswith(envelope + "\n\n")
    (logged,) = h.mission_log()
    assert logged.query == envelope


def test_queries_cancels_and_execution_states_use_the_configured_topics(harness):
    h = harness(topic_query="/x/query", topic_execution_state="/x/state", topic_cancel="/x/cancel")
    h.llm.responses = [_plan(("land", {}))]
    h.tools.results = [_succeeded("Landed")]

    h.query("land")
    h.wait_until_terminal()

    assert set(h.node.subscriptions) == {"/x/query", "/x/cancel"}
    assert set(h.node.publishers) == {"/x/state"}
    assert [(s["state"], s["message"]) for s in h.execution_states()] == [
        ("succeeded", "Mission complete")
    ]
    assert h.tools.calls == [("land", {})]


def test_failure_before_planning_publishes_failed_and_stops_safely(harness):
    h = harness()
    h.llm.responses = [InferenceError("Chat completion failed: boom")]

    h.query("plan fails")
    h.wait_until_terminal()

    (state,) = h.execution_states()
    assert (state["state"], state["message"]) == ("failed", "Chat completion failed: boom")
    assert state["mission_id"]
    assert h.tools.stops == 1
    (logged,) = h.mission_log()
    assert (logged.state, logged.message) == ("failed", "Chat completion failed: boom")
    assert logged.tool_records == []


def test_second_query_is_dropped_while_a_mission_runs(harness):
    h = harness()
    gate = _Gate(_succeeded("Landed"))
    h.llm.responses = [_plan(("land", {}))]
    h.tools.results = [gate]

    h.query("land")
    assert gate.entered.wait(_TIMEOUT)
    h.query("take off")
    gate.release.set()
    h.wait_until_terminal()

    assert len(h.llm.messages) == 1
    assert h.tools.calls == [("land", {})]
    h.node.get_logger().warning.assert_any_call(
        "Query dropped — inference or execution already in progress"
    )
    assert [s.query for s in h.mission_log()] == ["land"]


def test_query_is_dropped_when_the_llm_is_unavailable(harness):
    h = harness()
    h.llm.is_ready = False

    h.query("land")

    assert h.llm.messages == []
    assert h.execution_states() == []
    h.node.get_logger().error.assert_any_call(
        "Language model not available — check LLM_BASE_URL and LLM_MODEL"
    )


def test_stop_mid_mission_interrupts_the_step_stops_safely_and_logs_aborted(harness):
    h = harness()
    gate = _Gate(_aborted("Interrupted: 'takeoff' stopped before completion"))
    h.llm.responses = [_plan(("takeoff", {}), ("land", {}))]
    h.tools.results = [gate, _succeeded("Landed")]
    h.tools.interrupt = gate.release.set

    h.query("take off and land")
    assert gate.entered.wait(_TIMEOUT)
    h.node.stop()
    h.node.destroy_node()

    assert h.tools.calls == [("takeoff", {})]
    assert h.tools.stops == 1
    assert (h.execution_states()[-1]["state"], h.execution_states()[-1]["message"]) == (
        "aborted",
        "Mission aborted by the operator",
    )
    (logged,) = h.mission_log()
    assert logged.state == "aborted"
    assert [r.tool for r in logged.tool_records] == ["takeoff"]


def test_stop_before_the_run_starts_its_mission_still_aborts(harness):
    h = harness()

    def slow_plan() -> str:
        time.sleep(0.3)
        return _plan(("takeoff", {}), ("land", {}))

    h.llm.responses = [slow_plan]
    h.tools.results = [_succeeded("Takeoff complete"), _succeeded("Landed")]
    run = h.node.agent.run
    release = threading.Event()

    def delayed_run(query: str) -> None:
        assert release.wait(_TIMEOUT)
        run(query)

    h.node.agent.run = delayed_run

    h.query("take off and land")
    stop = threading.Thread(target=h.node.stop)
    stop.start()
    time.sleep(0.15)
    release.set()
    stop.join(_TIMEOUT)

    assert not stop.is_alive()
    assert h.tools.calls == []
    assert h.execution_states()[-1]["state"] == "aborted"
    (logged,) = h.mission_log()
    assert logged.state == "aborted"


def test_a_cancel_mid_mission_interrupts_the_step_and_ends_it_aborted_by_the_operator(harness):
    h = harness()
    gate = _Gate(_aborted("Interrupted: 'takeoff' stopped before completion"))
    h.llm.responses = [_plan(("takeoff", {}), ("land", {}))]
    h.tools.results = [gate, _succeeded("Landed")]
    h.tools.interrupt = gate.release.set

    h.query("take off and land")
    assert gate.entered.wait(_TIMEOUT)
    h.cancel()
    h.wait_until_terminal()

    assert h.tools.calls == [("takeoff", {})]
    assert h.tools.stops == 1
    last = h.execution_states()[-1]
    assert (last["state"], last["message"]) == ("aborted", "Mission aborted by the operator")
    (logged,) = h.mission_log()
    assert (logged.state, logged.message) == ("aborted", "Mission aborted by the operator")
    _assert_next_query_runs(h)


def test_a_cancel_while_idle_does_nothing_and_the_next_mission_runs(harness):
    h = harness()
    interrupts: list[None] = []
    h.tools.interrupt = lambda: interrupts.append(None)

    h.cancel()

    assert interrupts == []
    assert h.execution_states() == []
    _assert_next_query_runs(h)
    assert interrupts == []


def test_startup_caps_px4s_speeds_then_accepts_queries(harness):
    h = harness(start=False)
    assert h.node.subscriptions == {}

    h.node.start()

    assert h.tools.events == ["apply_speed_caps"]
    assert set(h.node.subscriptions) == {_QUERY_TOPIC, _CANCEL_TOPIC}


def test_a_failed_speed_cap_fails_startup_and_no_query_is_accepted(harness):
    h = harness(start=False)
    h.tools.cap_error = RobotError("PX4 speed cap MPC_XY_VEL_MAX reads 3 m/s")

    with pytest.raises(RobotError, match="MPC_XY_VEL_MAX"):
        h.node.start()

    assert h.node.subscriptions == {}


def test_stop_when_idle_restores_px4s_speed_caps_after_the_safety_stop(harness):
    h = harness()

    h.node.stop()

    assert h.tools.events == ["apply_speed_caps", "stop_safely", "restore_speed_caps"]


def test_stop_mid_mission_restores_px4s_speed_caps_after_the_run_stops_safely(harness):
    h = harness()
    gate = _Gate(_aborted("Interrupted: 'takeoff' stopped before completion"))
    h.llm.responses = [_plan(("takeoff", {}))]
    h.tools.results = [gate]
    h.tools.interrupt = gate.release.set

    h.query("take off")
    assert gate.entered.wait(_TIMEOUT)
    h.node.stop()

    assert h.tools.events == ["apply_speed_caps", "stop_safely", "restore_speed_caps"]


def _raise(error: Exception) -> Callable[..., None]:
    def raiser(*_: object) -> None:
        raise error

    return raiser


def _start_mission_then_raise(h: _Harness, error: Exception) -> Callable[[str], None]:
    def run(query: str) -> None:
        h.node.monitor.start(query)
        raise error

    return run


def _terminal_states(h: _Harness) -> list[dict]:
    return [s for s in h.execution_states() if s["state"] in TERMINAL_MISSION_STATES]


def _assert_next_query_runs(h: _Harness) -> None:
    h.llm.responses = [_plan(("land", {}))]
    h.tools.results = [_succeeded("Landed")]
    h.query("land again")
    h.wait_until_terminal(len(_terminal_states(h)) + 1)

    last = h.execution_states()[-1]
    assert (last["query"], last["state"]) == ("land again", "succeeded")
    assert (h.mission_log()[-1].query, h.mission_log()[-1].state) == ("land again", "succeeded")


def test_a_run_crashing_mid_mission_ends_it_failed_published_and_logged(harness):
    h = harness()
    h.node.agent.run = _start_mission_then_raise(h, RuntimeError("agent bug"))

    h.query("land")
    h.wait_until_terminal()

    (state,) = _terminal_states(h)
    assert (state["query"], state["state"], state["message"]) == (
        "land",
        "failed",
        "Agent run crashed: RuntimeError: agent bug",
    )
    (logged,) = h.mission_log()
    assert (logged.mission_id, logged.state, logged.message) == (
        state["mission_id"],
        "failed",
        "Agent run crashed: RuntimeError: agent bug",
    )
    assert h.tools.stops == 1

    del h.node.agent.run
    _assert_next_query_runs(h)


def test_a_run_crashing_before_its_mission_starts_ends_a_failed_mission_for_the_query(harness):
    h = harness()
    h.llm.responses = [_plan(("land", {}))]
    h.tools.results = [_succeeded("Landed")]
    h.query("first")
    h.wait_until_terminal()
    h.node.agent.run = _raise(ValueError("agent bug"))

    h.query("land")
    h.wait_until_terminal(2)

    first, crashed = _terminal_states(h)
    assert (crashed["query"], crashed["state"], crashed["message"]) == (
        "land",
        "failed",
        "Agent run crashed: ValueError: agent bug",
    )
    assert crashed["mission_id"] != first["mission_id"]
    assert [(s.query, s.state) for s in h.mission_log()] == [
        ("first", "succeeded"),
        ("land", "failed"),
    ]
    assert h.tools.stops == 2

    del h.node.agent.run
    _assert_next_query_runs(h)


def test_a_safe_stop_crashing_after_a_succeeded_run_ends_the_mission_failed(harness):
    h = harness()
    h.llm.responses = [_plan(("land", {}))]
    h.tools.results = [_succeeded("Landed")]
    h.tools.stop_error = RobotError("MAVROS service timed out")

    h.query("land")
    h.wait_until_terminal()

    (state,) = _terminal_states(h)
    assert (state["query"], state["state"], state["message"]) == (
        "land",
        "failed",
        "Safe stop crashed: RobotError: MAVROS service timed out",
    )
    (logged,) = h.mission_log()
    assert (logged.mission_id, logged.state, logged.message) == (
        state["mission_id"],
        "failed",
        "Safe stop crashed: RobotError: MAVROS service timed out",
    )
    assert [r.tool for r in logged.tool_records] == ["land"]

    h.tools.stop_error = None
    _assert_next_query_runs(h)


def test_a_crashing_run_and_safe_stop_end_the_mission_failed_with_both_reasons(harness):
    h = harness()
    h.node.agent.run = _start_mission_then_raise(h, RuntimeError("agent bug"))
    h.tools.stop_error = RobotError("MAVROS service timed out")

    h.query("land")
    h.wait_until_terminal()

    (state,) = _terminal_states(h)
    assert (state["state"], state["message"]) == (
        "failed",
        (
            "Agent run crashed: RuntimeError: agent bug; "
            "Safe stop crashed: RobotError: MAVROS service timed out"
        ),
    )
    (logged,) = h.mission_log()
    assert (logged.state, logged.message) == (state["state"], state["message"])

    del h.node.agent.run
    h.tools.stop_error = None
    _assert_next_query_runs(h)


def test_a_run_crashing_before_its_mission_starts_publishes_only_the_failed_state(harness):
    h = harness()
    h.node.agent.run = _raise(ValueError("agent bug"))
    start = h.node.monitor.start

    def start_then_poll(query: str) -> None:
        start(query)
        # A poll that lands between the crash Mission's start and end.
        poll = threading.Thread(target=h.poll_execution_state)
        poll.start()
        poll.join(0.2)

    h.node.monitor.start = start_then_poll

    h.query("land")
    h.wait_until_terminal()

    assert [s["state"] for s in h.execution_states()] == ["failed"]
