"""CLI seam: which Execution states the CLI follows, its options and its shutdown."""

import io
import os
import re
import shlex
import signal
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from rich.console import Console

from peace.core.config import get_settings
from peace.schemas import ExecutionState, MissionState

_SEND_TIME = 1000.0
_README = Path(__file__).resolve().parents[1] / "README.md"


class _String:
    """Real stand-in for std_msgs String, so every published message keeps its own data."""

    def __init__(self, data: str = "") -> None:
        self.data = data


class _FakeTime:
    """Stand-in for the time module whose clock only moves when the CLI sleeps or spins."""

    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _Harness:
    """Runs the CLI on ROS stubs; `script` holds (seconds after the send, Execution state)."""

    def __init__(self, ros_stubs, monkeypatch) -> None:
        ros_stubs["std_msgs.msg"].String = _String
        from peace.nodes import cli

        self.cli = cli
        self.nodes: list[cli.AgentCLI] = []
        harness = self

        class _RecordedCLI(cli.AgentCLI):
            def __init__(self) -> None:
                super().__init__()
                harness.nodes.append(self)

        monkeypatch.setattr(cli, "AgentCLI", _RecordedCLI)
        self.rclpy = ros_stubs["rclpy"]
        # The CLI's start-up pause ends exactly at the send time.
        self.clock = _FakeTime(_SEND_TIME - 0.5)
        self.output = io.StringIO()
        monkeypatch.setattr(cli, "time", self.clock)
        monkeypatch.setattr(cli, "_console", Console(file=self.output, width=200))
        self.rclpy.spin_once = self._spin_once
        self.script: list[tuple[float, ExecutionState]] = []
        self.on_spin: Callable[[], None] | None = None
        self.context_up = True
        self.rclpy.shutdown = self._shutdown
        self.rclpy.try_shutdown = self._try_shutdown

    def _spin_once(self, node, timeout_sec: float) -> None:
        if self.on_spin is not None:
            self.on_spin()
        self.clock.now += timeout_sec
        assert self.clock.now < _SEND_TIME + 100_000, "the CLI never stopped waiting"
        topic = get_settings().topic_execution_state
        while self.script and _SEND_TIME + self.script[0][0] <= self.clock.now:
            _, state = self.script.pop(0)
            node.subscriptions[topic](_String(state.model_dump_json()))

    def _shutdown(self) -> None:
        if not self.context_up:
            raise RuntimeError("rcl_shutdown already called on the given context")
        self.context_up = False

    def _try_shutdown(self) -> None:
        self.context_up = False

    def run(self, *argv: str) -> str:
        """Run `peace-cli` with `argv` and return what it printed."""
        sys.argv = ["peace-cli", *argv]
        self.cli.main()
        return self.output.getvalue()


def _state(query: str, state: MissionState, message: str, started_at: float) -> ExecutionState:
    return ExecutionState(
        mission_id=f"{query}-{started_at}",
        query=query,
        state=state,
        message=message,
        started_at=started_at,
    )


@pytest.fixture
def harness(ros_stubs, monkeypatch) -> Iterator[_Harness]:
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    sigterm_handler = signal.getsignal(signal.SIGTERM)
    yield _Harness(ros_stubs, monkeypatch)
    signal.signal(signal.SIGTERM, sigterm_handler)


def test_states_of_another_mission_are_not_shown(harness: _Harness) -> None:
    query = "take off to 5 m"
    harness.script = [
        # An earlier Mission with the same query, still publishing its end.
        (0.1, _state(query, "succeeded", "EARLIER RESULT", _SEND_TIME - 30.0)),
        # Another client's Mission.
        (0.2, _state("land", "failed", "OTHER RESULT", _SEND_TIME + 0.1)),
        (0.3, _state(query, "planning", "Planning...", _SEND_TIME + 0.2)),
        (5.0, _state(query, "succeeded", "MY RESULT", _SEND_TIME + 0.2)),
    ]

    output = harness.run("--query", query)

    assert "MY RESULT" in output
    assert "EARLIER RESULT" not in output
    assert "OTHER RESULT" not in output


def test_only_other_missions_states_print_not_accepted(harness: _Harness) -> None:
    query = "take off to 5 m"
    harness.script = [
        (0.1, _state(query, "succeeded", "EARLIER RESULT", _SEND_TIME - 30.0)),
        (0.2, _state("land", "failed", "OTHER RESULT", _SEND_TIME + 0.1)),
    ]

    output = harness.run("--query", query)

    assert "not accepted" in output
    assert "EARLIER RESULT" not in output
    assert "OTHER RESULT" not in output


def test_no_matching_state_within_the_window_prints_not_accepted(harness: _Harness) -> None:
    output = harness.run("--query", "take off to 5 m")

    assert re.search(
        r"not accepted.*Agent node busy.*language model not ready.*Agent node not running", output
    )
    assert 10.0 <= harness.clock.now - _SEND_TIME < 15.0


def test_a_long_mission_is_followed_to_its_terminal_state(harness: _Harness) -> None:
    query = "survey the field"
    harness.script = [
        (0.5, _state(query, "planning", "Planning...", _SEND_TIME + 0.4)),
        (2.0, _state(query, "executing", "Executing", _SEND_TIME + 0.4)),
        (1000.0, _state(query, "succeeded", "Survey done", _SEND_TIME + 0.4)),
    ]

    output = harness.run("--query", query)

    assert "Survey done" in output
    assert "not accepted" not in output
    assert "No terminal" not in output
    assert harness.script == []


def test_the_query_is_matched_without_surrounding_whitespace(harness: _Harness) -> None:
    # The Agent node strips the query before starting the Mission.
    harness.script = [
        (0.5, _state("hover", "succeeded", "Hovered", _SEND_TIME + 0.4)),
    ]

    output = harness.run("--query", " hover ")

    assert "Hovered" in output


def test_monitor_option_is_rejected(harness: _Harness) -> None:
    with pytest.raises(SystemExit) as exit_info:
        harness.run("--query", "hover", "--monitor")

    assert exit_info.value.code == 2


def test_ctrl_c_after_the_context_is_down_raises_no_error(harness: _Harness) -> None:
    def signal_arrives() -> None:
        harness.context_up = False
        raise KeyboardInterrupt()

    harness.on_spin = signal_arrives

    harness.run("--query", "hover")

    assert harness.context_up is False


def test_sigterm_at_the_prompt_exits_cleanly(harness: _Harness, monkeypatch) -> None:
    def input_until_sigterm(prompt: str) -> str:
        os.kill(os.getpid(), signal.SIGTERM)
        return "hover"

    monkeypatch.setattr(harness.cli._console, "input", input_until_sigterm)

    with pytest.raises(SystemExit) as exit_info:
        harness.run()

    assert exit_info.value.code == 0
    query_publisher = harness.nodes[0].publishers[get_settings().topic_query]
    query_publisher.publish.assert_not_called()
    assert harness.context_up is False


def test_readme_documents_no_monitor_option() -> None:
    assert "--monitor" not in _README.read_text(encoding="utf-8")


def test_readme_single_query_example_runs_as_written(harness: _Harness) -> None:
    commands = [
        shlex.split(line)
        for line in _README.read_text(encoding="utf-8").splitlines()
        if line.startswith("peace-cli ")
    ]
    assert commands, "README has no single-query peace-cli example"
    for command in commands:
        assert command[1] == "--query"
        query = " ".join(command[2:])
        harness.clock.now = _SEND_TIME - 0.5
        harness.output.seek(0)
        harness.output.truncate()
        harness.script = [(0.5, _state(query, "succeeded", "Example done", _SEND_TIME + 0.4))]

        output = harness.run(*command[1:])

        assert "Example done" in output
