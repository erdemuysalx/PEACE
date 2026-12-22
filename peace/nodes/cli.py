"""Command-line interface for PEACE."""

import argparse
import signal
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.rule import Rule
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text
from std_msgs.msg import Empty, String

import peace
from peace.core.config import get_settings
from peace.schemas import (
    TERMINAL_MISSION_STATES,
    ExecutionState,
    MissionPlan,
    ToolCall,
    ToolRecord,
)

_ACCENT = "#ffb86c"

# How long the query writer gets to match the Agent node's reader, and then how long the
# Agent node gets to start the Mission, before the query counts as not accepted.
_ACCEPT_WINDOW = 10.0  # seconds

_STATE_STYLE = {"succeeded": "green", "failed": "red", "aborted": "red"}

_console = Console()

_DRONE_ART = """\
  o     o
   \\   /
  --+--
   /   \\
  o     o"""


def _print_welcome(model: str) -> None:
    """Print the welcome panel."""
    left = Text()
    left.append("\n  Welcome to PEACE!\n\n", style=f"bold {_ACCENT}")
    left.append(_DRONE_ART + "\n\n", style=_ACCENT)
    left.append(f"  {model}\n", style="dim")
    left.append("  ROS 2 / MAVROS\n", style="dim")

    right = Text()
    right.append("\n  Tips for getting started\n", style=f"bold {_ACCENT}")
    right.append("  Describe your mission in plain language.\n", style="")
    right.append('  Try: "take off to 5m and hover for 10s"\n\n', style="dim")
    right.append("  Shortcuts\n", style=f"bold {_ACCENT}")
    right.append("  exit / q  quit the session\n", style="")
    right.append("  Ctrl+C    abort the running Mission\n", style="")
    right.append("            (at the prompt: quit)\n", style="dim")

    grid = Table.grid(expand=True)
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)
    grid.add_row(left, right)

    _console.print(
        Panel(
            grid,
            border_style=_ACCENT,
            title=f"[bold {_ACCENT}]PEACE v{peace.__version__}[/bold {_ACCENT}]",
            title_align="left",
            padding=(0, 1),
        )
    )
    _console.print()


class AgentCLI(Node):
    """CLI client: publishes queries and cancels, and follows the Execution state of each Mission."""

    def __init__(self) -> None:
        """Create the query and cancel publishers and the Execution state subscriber."""
        super().__init__("agent_cli")

        settings = get_settings()
        self._state_sub = self.create_subscription(
            String, settings.topic_execution_state, self._execution_state_cb, 10
        )
        self._query_pub = self.create_publisher(String, settings.topic_query, 10)
        self._cancel_pub = self.create_publisher(Empty, settings.topic_cancel, 10)

        self._state: ExecutionState | None = None
        self._sent_query: str | None = None
        self._sent_at = 0.0

    @property
    def _mission_done(self) -> bool:
        return self._state is not None and self._state.state in TERMINAL_MISSION_STATES

    def _execution_state_cb(self, msg: String) -> None:
        """Keep the latest Execution state of the Mission the last query started."""
        try:
            state = ExecutionState.model_validate_json(msg.data)
        except ValueError as e:
            self.get_logger().debug(f"Failed to parse the Execution state: {e}")
            return
        # Another client's Mission, or an earlier Mission with the same query.
        if state.query != self._sent_query or state.started_at < self._sent_at:
            return
        self._state = state

    def send_query(self, query: str) -> bool:
        """Publish a plain-text query to the Agent node and follow only the Mission it starts.

        Blocks until the query writer has matched the Agent node's reader, for at most the
        acceptance window.

        Returns:
            Whether the query was published; False for an empty query or no Agent node.
        """
        # The Agent node strips the query before starting the Mission.
        query = query.strip()
        if not query:
            _console.print("[red]Query cannot be empty[/red]")
            return False
        if not self._wait_for_agent_node():
            _console.print(
                "[yellow]Query not accepted (Agent node not running: nothing subscribed to "
                f"{self._query_pub.topic_name})[/yellow]"
            )
            return False
        self._state = None
        self._sent_query = query
        self._sent_at = time.time()
        msg = String()
        msg.data = query
        self._query_pub.publish(msg)
        return True

    def _wait_for_agent_node(self) -> bool:
        """Wait until the query writer has matched the Agent node's reader.

        A reliable, volatile writer drops a message published before it has matched a reader,
        and matching can take seconds after the CLI starts.

        Returns:
            Whether the writer matched within the acceptance window.
        """
        deadline = time.time() + _ACCEPT_WINDOW
        while self._query_pub.get_subscription_count() == 0:
            if time.time() >= deadline:
                return False
            time.sleep(0.01)
        return True

    def _render(self) -> Group:
        """Build every plan's reasoning and step list, marking each step by its Tool record."""
        spinner = Spinner("dots")
        items: list = []
        state = self._state
        if state is not None:
            for n, plan in enumerate(state.plans):
                records = [r for r in state.tool_records if r.plan_id == plan.plan_id]
                is_current = n == len(state.plans) - 1
                items.extend(
                    _render_plan(plan, records, is_current and state.state == "executing", spinner)
                )
        if state is None or state.state == "planning":
            message = state.message if state is not None else "Planning..."
            line = Table.grid(padding=(0, 1))
            line.add_row(Text("  ", style=""), spinner, Text(message))
            items.append(line)
        return Group(*items)

    def wait_for_completion(self) -> None:
        """Block until the sent query's Mission reaches a terminal state, however long it runs.

        Returns early, printing that the query was not accepted, if the Mission hasn't
        started within the acceptance window. The first Ctrl+C cancels the Mission and keeps
        waiting for its terminal state; a cancel before the Mission has started is sent once
        its first Execution state arrives, so it never reaches another client's Mission, and
        a cancel is held until its writer has matched the Agent node's reader, so it isn't lost.

        Raises:
            KeyboardInterrupt: On a second Ctrl+C while waiting.
        """
        accept_deadline = self._sent_at + _ACCEPT_WINDOW
        cancel_requested = False
        cancel_sent = False
        with Live(self._render(), console=_console, refresh_per_second=10, transient=False) as live:
            while not self._mission_done:
                try:
                    if self._state is None and time.time() >= accept_deadline:
                        break
                    if (
                        cancel_requested
                        and not cancel_sent
                        and self._state is not None
                        and self._cancel_pub.get_subscription_count() > 0
                    ):
                        self._cancel_pub.publish(Empty())
                        cancel_sent = True
                    live.update(self._render())
                    rclpy.spin_once(self, timeout_sec=0.1)
                except KeyboardInterrupt:
                    if cancel_requested:
                        raise
                    cancel_requested = True
                    live.console.print(Text("  Aborting the Mission...", style="yellow"))
            live.update(self._render())

        if self._state is None:
            _console.print(
                "[yellow]Query not accepted (Agent node busy, language model not ready, "
                "or Agent node not running)[/yellow]"
            )
            return

        state = self._state
        assert state is not None
        plans = state.plans
        # An ending verdict's message is the last plan's reasoning, already shown above.
        if plans and plans[-1].verdict != "execute" and plans[-1].reasoning == state.message:
            _console.print(Text(f"  Mission {state.state}", style=_STATE_STYLE[state.state]))
        else:
            _console.print(Text(f"  {state.message}", style=_STATE_STYLE[state.state]))


def _render_plan(
    plan: MissionPlan, records: list[ToolRecord], running: bool, spinner: Spinner
) -> list:
    """Build one plan's reasoning and step lines; a failed step also shows the tool's message.

    Args:
        plan: The plan to render.
        records: The plan's Tool records, in execution order.
        running: Whether the step after the last record is executing now.
        spinner: Spinner shown on the running step.

    Returns:
        Renderables for the plan, in display order.
    """
    items: list = []
    if plan.reasoning:
        style = "dim italic" if plan.verdict == "execute" else "red"
        items.append(Text(f"  {plan.reasoning}", style=style))
    if plan.error is not None:
        items.append(Text(f"  ✖ Invalid plan: {plan.error}", style="red"))
    total = len(plan.steps)
    for i, step in enumerate(plan.steps):
        label = f"Step {i + 1}/{total}: {_format_step_call(step)}"
        if i < len(records):
            ok = records[i].outcome == "succeeded"
            items.append(Text(f"  {'✔' if ok else '✖'} {label}", style="green" if ok else "red"))
            if not ok:
                items.append(Text(f"      {records[i].message}", style="dim red"))
        elif i == len(records) and running:
            line = Table.grid(padding=(0, 1))
            line.add_row(Text("  ", style=""), spinner, Text(label))
            items.append(line)
        else:
            items.append(Text(f"  · {label}", style="dim"))
    return items


def _format_step_call(step: ToolCall) -> str:
    """Render a step as `tool(k=v, ...)`, or the bare tool name without arguments."""
    if not step.args:
        return step.tool
    return f"{step.tool}({', '.join(f'{k}={v}' for k, v in step.args.items())})"


def _exit_on_sigterm(signum: int, frame: object) -> None:
    """Exit with status 0, unwinding through the cleanup in `main`."""
    raise SystemExit(0)


def main(args=None) -> None:
    """Entry point for interactive and single-query CLI modes."""
    parser = argparse.ArgumentParser(description="PEACE CLI")
    parser.add_argument("--query", nargs="*", help="Query to send (omit for interactive mode)")

    # Separate CLI args from ROS 2 args
    cli_args: list[str] = []
    ros_args: list[str] = []
    in_ros = False
    for arg in sys.argv[1:]:
        if arg == "--ros-args":
            in_ros = True
        (ros_args if in_ros else cli_args).append(arg)

    parsed = parser.parse_args(cli_args)

    # rclpy's handlers would invalidate the context under a CLI still waiting at the prompt.
    rclpy.init(args=ros_args or None, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    cli = AgentCLI()

    try:
        if parsed.query:
            query_text = " ".join(parsed.query)
            _console.print(f"\n[dim]{query_text}[/dim]")
            if cli.send_query(query_text):
                cli.wait_for_completion()
        else:
            model = get_settings().llm_model
            _print_welcome(model)
            while True:
                try:
                    _console.print(Rule(style=_ACCENT))
                    query = _console.input(f"[bold {_ACCENT}]> [/bold {_ACCENT}]").strip()
                    if not query:
                        continue
                    if query.lower() in ("exit", "quit", "q"):
                        break
                    if cli.send_query(query):
                        cli.wait_for_completion()
                        _console.print()
                except KeyboardInterrupt:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cli.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
