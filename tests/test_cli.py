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
                settings = get_settings()
                for topic in (settings.topic_query, settings.topic_cancel):
                    self.publishers[topic].get_subscription_count.side_effect = lambda topic=topic: (
                        int(harness._matched(topic))
                    )
                self.publishers[settings.topic_query].publish.side_effect = harness._send_query
                self.publishers[settings.topic_cancel].publish.side_effect = harness._send_cancel

        monkeypatch.setattr(cli, "AgentCLI", _RecordedCLI)
        self.rclpy = ros_stubs["rclpy"]
        # Starts 0.5 s before the send time, when the Agent node's readers match by default.
        self.clock = _FakeTime(_SEND_TIME - 0.5)
        self.reader_matched_at: dict[str, float | None] = {}
        self.match_readers(query=0.0, cancel=0.0)
        # Seconds after the send at which the CLI published a query the Agent node received.
        self.queries: list[float] = []
        self.output = io.StringIO()
        monkeypatch.setattr(cli, "time", self.clock)
        monkeypatch.setattr(cli, "_console", Console(file=self.output, width=200))
        self.rclpy.spin_once = self._spin_once
        self.script: list[tuple[float, ExecutionState]] = []
        self.on_spin: Callable[[], None] | None = None
        # Seconds after the send at which Ctrl+C arrives while the CLI spins.
        self.ctrl_c_at: list[float] = []
        # Seconds after the send at which the CLI published a cancel.
        self.cancels: list[float] = []
        # Cancels published before the Agent node's reader matched.
        self.lost_cancels = 0
        self.inputs: list[str | type[BaseException]] = []
        monkeypatch.setattr(cli._console, "input", self._input)
        self.context_up = True
        self.rclpy.shutdown = self._shutdown
        self.rclpy.try_shutdown = self._try_shutdown

    def match_readers(self, query: float | None, cancel: float | None) -> None:
        """Set when the Agent node's query and cancel readers match the CLI's writers.

        Args:
            query: Seconds after the send for the query reader; None never.
            cancel: Seconds after the send for the cancel reader; None never.
        """
        # A message published before its reader matched is lost.
        self.reader_matched_at = {
            get_settings().topic_query: query,
            get_settings().topic_cancel: cancel,
        }

    def _matched(self, topic: str) -> bool:
        matched_at = self.reader_matched_at[topic]
        return matched_at is not None and _SEND_TIME + matched_at <= self.clock.now

    def _send_query(self, msg: _String) -> None:
        if self._matched(get_settings().topic_query):
            self.queries.append(self.clock.now - _SEND_TIME)

    def _send_cancel(self, msg: _String) -> None:
        if self._matched(get_settings().topic_cancel):
            self.cancels.append(self.clock.now - _SEND_TIME)
        else:
            self.lost_cancels += 1

    def _spin_once(self, node, timeout_sec: float) -> None:
        if self.on_spin is not None:
            self.on_spin()
        if self.ctrl_c_at and _SEND_TIME + self.ctrl_c_at[0] <= self.clock.now:
            self.ctrl_c_at.pop(0)
            raise KeyboardInterrupt
        self.clock.now += timeout_sec
        assert self.clock.now < _SEND_TIME + 100_000, "the CLI never stopped waiting"
        topic = get_settings().topic_execution_state
        while self.queries and self.script and _SEND_TIME + self.script[0][0] <= self.clock.now:
            _, state = self.script.pop(0)
            node.subscriptions[topic](_String(state.model_dump_json()))

    def _shutdown(self) -> None:
        if not self.context_up:
            raise RuntimeError("rcl_shutdown already called on the given context")
        self.context_up = False

    def _try_shutdown(self) -> None:
        self.context_up = False

    def _input(self, prompt: str) -> str:
        """Return the next scripted prompt input, or raise it if it is an exception type."""
        line = self.inputs.pop(0)
        if not isinstance(line, str):
            raise line
        # Each query is sent at the start-up send time, so one script serves every query.
        self.clock.now = _SEND_TIME
        return line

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


def test_a_query_is_sent_once_the_agent_node_is_discovered(harness: _Harness) -> None:
    # Measured live: the CLI's writer matched the Agent node's reader up to 2.6 s after start.
    query = "land"
    harness.match_readers(query=1.9, cancel=1.9)
    harness.script = [(2.5, _state(query, "succeeded", "Landed", _SEND_TIME + 2.0))]

    output = harness.run("--query", query)

    assert "Landed" in output
    assert "not accepted" not in output
    assert [round(t, 1) for t in harness.queries] == [1.9]


def test_a_query_typed_at_the_first_prompt_is_sent_once_the_agent_node_is_discovered(
    harness: _Harness,
) -> None:
    harness.match_readers(query=2.0, cancel=2.0)
    harness.script = [(2.5, _state("hover", "succeeded", "Hovered", _SEND_TIME + 2.1))]
    harness.inputs = ["hover", "exit"]

    output = harness.run()

    assert "Hovered" in output
    assert "not accepted" not in output
    assert [round(t, 1) for t in harness.queries] == [2.0]


def test_ctrl_c_before_the_agent_node_can_receive_a_cancel_sends_it_once_it_can(
    harness: _Harness,
) -> None:
    query = "survey the field"
    harness.match_readers(query=0.0, cancel=2.0)
    harness.script = [
        (0.5, _state(query, "executing", "Executing", _SEND_TIME + 0.4)),
        (5.0, _state(query, "aborted", "Mission aborted by the operator", _SEND_TIME + 0.4)),
    ]
    harness.ctrl_c_at = [1.0]

    output = harness.run("--query", query)

    assert [round(t, 1) for t in harness.queries] == [0.0]
    assert [round(t, 1) for t in harness.cancels] == [2.0]
    assert harness.lost_cancels == 0
    assert "Mission aborted by the operator" in output


def test_a_query_is_sent_whether_or_not_the_agent_node_reads_cancels(harness: _Harness) -> None:
    harness.match_readers(query=0.0, cancel=None)
    harness.script = [(0.5, _state("hover", "succeeded", "Hovered", _SEND_TIME + 0.4))]

    output = harness.run("--query", "hover")

    assert "Hovered" in output
    assert [round(t, 1) for t in harness.queries] == [0.0]


def test_no_agent_node_within_the_window_prints_not_accepted_and_sends_nothing(
    harness: _Harness,
) -> None:
    harness.match_readers(query=None, cancel=None)
    started = harness.clock.now

    output = harness.run("--query", "hover")

    assert re.search(r"not accepted.*Agent node not running", output)
    assert harness.nodes[0].publishers[get_settings().topic_query].publish.call_count == 0
    assert 10.0 <= harness.clock.now - started < 15.0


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


def test_ctrl_c_during_a_mission_publishes_a_cancel_and_waits_for_its_terminal_state(
    harness: _Harness,
) -> None:
    query = "survey the field"
    harness.script = [
        (0.5, _state(query, "executing", "Executing", _SEND_TIME + 0.4)),
        (5.0, _state(query, "aborted", "Mission aborted by the operator", _SEND_TIME + 0.4)),
    ]
    harness.ctrl_c_at = [2.0]

    output = harness.run("--query", query)

    assert [round(t, 1) for t in harness.cancels] == [2.0]
    assert harness.script == []
    assert "Mission aborted by the operator" in output


def test_the_cli_stays_open_for_the_next_query_after_ctrl_c_aborts_a_mission(
    harness: _Harness,
) -> None:
    harness.script = [
        (0.5, _state("hover", "executing", "Executing", _SEND_TIME + 0.4)),
        (3.0, _state("hover", "aborted", "Mission aborted by the operator", _SEND_TIME + 0.4)),
    ]
    harness.ctrl_c_at = [1.0]
    harness.inputs = ["hover", "exit"]

    output = harness.run()

    assert harness.inputs == []
    assert len(harness.cancels) == 1
    assert "Mission aborted by the operator" in output
    assert harness.context_up is False


def test_ctrl_c_during_the_acceptance_check_still_cancels_and_keeps_waiting(
    harness: _Harness,
) -> None:
    query = "survey the field"
    harness.script = [
        (1.0, _state(query, "executing", "Executing", _SEND_TIME + 0.9)),
        (5.0, _state(query, "aborted", "Mission aborted by the operator", _SEND_TIME + 0.9)),
    ]
    read_clock = harness.clock.time
    interrupted: list[None] = []

    def clock_interrupted_once() -> float:
        if not interrupted and harness.clock.now >= _SEND_TIME + 0.3:
            interrupted.append(None)
            raise KeyboardInterrupt
        return read_clock()

    harness.clock.time = clock_interrupted_once

    output = harness.run("--query", query)

    assert interrupted
    assert [round(t, 1) for t in harness.cancels] == [1.0]
    assert "Mission aborted by the operator" in output


def test_ctrl_c_before_the_mission_starts_sends_the_cancel_once_it_starts(
    harness: _Harness,
) -> None:
    query = "survey the field"
    harness.script = [
        (2.0, _state(query, "planning", "Planning...", _SEND_TIME + 1.9)),
        (4.0, _state(query, "aborted", "Mission aborted by the operator", _SEND_TIME + 1.9)),
    ]
    harness.ctrl_c_at = [0.5]

    output = harness.run("--query", query)

    assert [round(t, 1) for t in harness.cancels] == [2.0]
    assert "Mission aborted by the operator" in output


def test_ctrl_c_on_a_query_that_is_never_accepted_sends_no_cancel(harness: _Harness) -> None:
    harness.script = [(1.0, _state("land", "executing", "OTHER MISSION", _SEND_TIME - 5.0))]
    harness.ctrl_c_at = [0.5]

    output = harness.run("--query", "hover")

    assert harness.cancels == []
    assert "not accepted" in output


def test_a_second_ctrl_c_during_a_mission_exits_the_cli(harness: _Harness) -> None:
    query = "survey the field"
    harness.script = [
        (0.5, _state(query, "executing", "Executing", _SEND_TIME + 0.4)),
        (50.0, _state(query, "aborted", "Mission aborted by the operator", _SEND_TIME + 0.4)),
    ]
    harness.ctrl_c_at = [1.0, 2.0]

    harness.run("--query", query)

    assert len(harness.cancels) == 1
    assert len(harness.script) == 1
    assert harness.context_up is False


def test_ctrl_c_at_the_prompt_exits_the_cli(harness: _Harness) -> None:
    harness.inputs = [KeyboardInterrupt, "hover"]

    harness.run()

    assert harness.inputs == ["hover"]
    query_publisher = harness.nodes[0].publishers[get_settings().topic_query]
    query_publisher.publish.assert_not_called()
    assert harness.cancels == []
    assert harness.context_up is False


def test_the_welcome_text_says_ctrl_c_aborts_the_running_mission_and_has_no_question_hint(
    harness: _Harness,
) -> None:
    harness.inputs = ["exit"]

    output = harness.run()

    assert re.search(r"Ctrl\+C\s+abort the running Mission", output)
    assert "for shortcuts" not in output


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
