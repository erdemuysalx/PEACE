"""Command-line interface for PEACE."""

import argparse
import json
import sys
import time
from typing import Optional

import rclpy
from rclpy.node import Node
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.rule import Rule
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text
from std_msgs.msg import String

import peace
from peace.core.config import get_settings
from peace.schemas import TERMINAL_MISSION_STATES, ExecutionState, ToolCall

_ACCENT = "#ffb86c"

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
    right.append("  exit / q    quit the session\n", style="")
    right.append("  Ctrl+C      interrupt current mission\n", style="")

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
    _console.print(f"[dim]  ? for shortcuts · type exit to quit[/dim]\n")


class AgentCLI(Node):
    """CLI client: publishes queries and follows the live Execution state."""

    def __init__(self) -> None:
        """Create the query publisher and the Execution state subscriber."""
        super().__init__("agent_cli")

        settings = get_settings()
        self._state_sub = self.create_subscription(
            String, settings.topic_execution_state, self._execution_state_cb, 10
        )
        self._query_pub = self.create_publisher(String, settings.topic_query, 10)

        self._state: ExecutionState | None = None

        # Brief pause so publishers register before first message
        time.sleep(0.5)

    @property
    def _mission_done(self) -> bool:
        return self._state is not None and self._state.state in TERMINAL_MISSION_STATES

    def _execution_state_cb(self, msg: String) -> None:
        """Keep the latest Execution state."""
        try:
            self._state = ExecutionState.model_validate_json(msg.data)
        except ValueError as e:
            self.get_logger().debug(f"Failed to parse the Execution state: {e}")

    def send_query(
        self, query: str, metadata: Optional[dict[str, str]] = None
    ) -> bool:
        """Publish a query to the agent and forget the last Execution state.

        When ``metadata`` is non-empty the message is sent as a JSON envelope
        so callers (e.g. an evaluation harness) can attach arbitrary tags that
        the mission logger writes opaquely. The agent itself never inspects
        the metadata contents.
        """
        if not query.strip():
            _console.print("[red]Query cannot be empty[/red]")
            return False
        self._state = None
        msg = String()
        if metadata:
            msg.data = json.dumps({"query": query, "metadata": metadata})
        else:
            msg.data = query
        self._query_pub.publish(msg)
        return True

    def _render(self) -> Group:
        """Build the last plan's reasoning and step list, marking each step by its Tool record."""
        spinner = Spinner("dots")
        items: list = []
        state = self._state
        if state is not None and state.plans:
            plan = state.plans[-1]
            records = [r for r in state.tool_records if r.plan_id == plan.plan_id]
            if plan.reasoning:
                items.append(Text(f"  {plan.reasoning}", style="dim italic"))
            total = len(plan.steps)
            for i, step in enumerate(plan.steps):
                label = f"Step {i + 1}/{total}: {_format_step_call(step)}"
                if i < len(records):
                    ok = records[i].outcome == "succeeded"
                    items.append(
                        Text(f"  {'✔' if ok else '✖'} {label}", style="green" if ok else "red")
                    )
                elif i == len(records) and state.state == "executing":
                    line = Table.grid(padding=(0, 1))
                    line.add_row(Text("  ", style=""), spinner, Text(label))
                    items.append(line)
                else:
                    items.append(Text(f"  · {label}", style="dim"))
        if state is None or state.state == "planning":
            message = state.message if state is not None else "Planning..."
            line = Table.grid(padding=(0, 1))
            line.add_row(Text("  ", style=""), spinner, Text(message))
            items.append(line)
        return Group(*items)

    def wait_for_completion(self, timeout: float = 300.0) -> None:
        """Block until a terminal Execution state is received or timeout expires."""
        deadline = time.time() + timeout
        with Live(self._render(), console=_console, refresh_per_second=10, transient=False) as live:
            while not self._mission_done and time.time() < deadline:
                live.update(self._render())
                rclpy.spin_once(self, timeout_sec=0.1)
            live.update(self._render())

        if not self._mission_done:
            _console.print(
                "[yellow]No terminal Execution state received — returning to prompt[/yellow]"
            )
            return

        style = _STATE_STYLE[self._state.state]
        _console.print(Text(f"  {self._state.message}", style=style))


def _format_step_call(step: ToolCall) -> str:
    """Render a step as `tool(k=v, ...)`, or the bare tool name without arguments."""
    if not step.args:
        return step.tool
    return f"{step.tool}({', '.join(f'{k}={v}' for k, v in step.args.items())})"


def main(args=None) -> None:
    """Entry point for interactive and single-query CLI modes."""
    parser = argparse.ArgumentParser(description="PEACE CLI")
    parser.add_argument("--query", nargs="*", help="Query to send (omit for interactive mode)")
    parser.add_argument(
        "--monitor", action="store_true", help="Keep running to monitor the Execution state"
    )

    # Separate CLI args from ROS 2 args
    cli_args: list[str] = []
    ros_args: list[str] = []
    in_ros = False
    for arg in sys.argv[1:]:
        if arg == "--ros-args":
            in_ros = True
        (ros_args if in_ros else cli_args).append(arg)

    parsed = parser.parse_args(cli_args)

    rclpy.init(args=ros_args or None)
    cli = AgentCLI()

    try:
        if parsed.query:
            query_text = " ".join(parsed.query)
            _console.print(f"\n[dim]{query_text}[/dim]")
            if cli.send_query(query_text):
                if parsed.monitor:
                    _console.print("[dim]Monitoring execution (Ctrl+C to exit)...[/dim]")
                    rclpy.spin(cli)
                else:
                    cli.wait_for_completion()
        else:
            model = get_settings().language_model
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
    finally:
        cli.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
