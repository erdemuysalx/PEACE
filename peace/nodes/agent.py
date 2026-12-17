"""
Agent node — the ROS driver that runs an Agent on mission queries.

The node wires the language model client, the Observation node, the optional
Memory, the tools and the Execution state monitor into the agent, runs one
mission at a time on a worker thread, publishes the Execution state by polling
the monitor, and after every mission stops the robot safely and writes one CSV row.
"""

import concurrent.futures
import json
import logging
import threading

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from peace.agent import PlannerExecutorAgent
from peace.core.config import get_settings
from peace.llm import OllamaClient
from peace.memory import Memory
from peace.nodes.observation import ObservationNode
from peace.platforms import UAVTools
from peace.schemas import TERMINAL_MISSION_STATES, ExecutionState, RobotState, Scene
from peace.services.constraint_enforcement_service import ConstraintEnforcementService
from peace.services.execution_state_monitor import ExecutionStateMonitor
from peace.services.mission_logger_service import MissionLoggerService
from peace.system_prompts import get_planner_executor_system_prompt

_POLL_PERIOD = 0.1  # seconds


class AgentNode(Node):
    """
    ROS driver for an Agent; contains no agentic logic.

    Subscribes to:
      - TOPIC_QUERY — natural-language mission queries from the CLI

    Publishes:
      - TOPIC_EXECUTION_STATE — JSON-serialised ExecutionState for the CLI

    A query is dropped while a mission runs or when the language model is
    unavailable. Otherwise the node records the robot state and latest Scene,
    runs `agent.run(query)` on a worker thread, and polls the Execution state
    monitor at 10 Hz, publishing the Execution state whenever its content changes.
    After the run it stops the robot safely, writes the mission's CSV row and
    always publishes the terminal Execution state.
    """

    def __init__(self, observation: ObservationNode, memory: Memory | None = None) -> None:
        """Set up the LLM client, services, monitor, tools, agent, subscriber, publisher and timer.

        Args:
            observation: Observation node the tools and the agent read the live state from.
            memory: Memory handed to the agent, or None to run it without history.
        """
        super().__init__("agent_node")
        self.settings = get_settings()
        self.observation = observation
        self.memory = memory

        if not self.settings.action_enable_control:
            self.get_logger().warning(
                "Control disabled — set ACTION_ENABLE_CONTROL=True to enable flight commands"
            )

        # ── Mission state ─────────────────────────────────────────────────────
        self._lock = threading.Lock()
        self._busy = False
        self._mission_future: concurrent.futures.Future | None = None
        self._worker_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._publish_lock = threading.Lock()
        self._last_published: ExecutionState | None = None

        # ── LLM client ───────────────────────────────────────────────────────
        self.llm = OllamaClient(
            endpoint=self.settings.ollama_endpoint,
            model=self.settings.language_model,
            temperature=self.settings.language_model_temperature,
            num_predict=self.settings.language_model_num_predict,
            timeout=self.settings.language_model_timeout,
            api_key=self.settings.ollama_api_key,
        )
        if not self.llm.is_ready:
            available = ", ".join(self.llm.available_models) or "none"
            self.get_logger().error(
                f"LLM '{self.settings.language_model}' not found at "
                f"{self.settings.ollama_endpoint}. Available: {available}"
            )

        # ── Services ─────────────────────────────────────────────────────────
        self.constraint_svc = ConstraintEnforcementService(
            min_clearance=self.settings.action_min_clearance,
            max_altitude=self.settings.action_max_altitude,
            horizontal_limit=self.settings.action_horizontal_limit,
            no_fly_zones=self.settings.geofence_no_fly_zones,
            max_speed=self.settings.action_max_speed,
        )
        self.mission_logger = MissionLoggerService(
            output_dir=self.settings.log_output_dir,
            enabled=self.settings.log_enable,
        )
        self.monitor = ExecutionStateMonitor()

        # ── Tools and agent ──────────────────────────────────────────────────
        self.tools = UAVTools(self, self.observation, self.constraint_svc, self.settings)
        self.agent = PlannerExecutorAgent(
            llm=self.llm,
            observation=self.observation,
            tools=self.tools,
            monitor=self.monitor,
            system_prompt=get_planner_executor_system_prompt(
                max_altitude=self.settings.action_max_altitude,
                min_clearance=self.settings.action_min_clearance,
                horizontal_limit=self.settings.action_horizontal_limit,
                no_fly_zones=self.settings.geofence_no_fly_zones,
                max_speed=self.settings.action_max_speed,
            ),
            max_replan_depth=self.settings.agent_max_replan_depth,
            memory=self.memory,
        )

        # ── ROS interfaces ───────────────────────────────────────────────────
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        reentrant_cb = ReentrantCallbackGroup()
        self.create_subscription(
            String,
            self.settings.topic_query,
            self._query_cb,
            reliable_qos,
            callback_group=reentrant_cb,
        )
        self._state_pub = self.create_publisher(
            String, self.settings.topic_execution_state, reliable_qos
        )
        self.create_timer(_POLL_PERIOD, self._poll_execution_state, callback_group=reentrant_cb)

        self.get_logger().info(
            f"Agent Node ready | model={self.settings.language_model} | "
            f"control={'enabled' if self.settings.action_enable_control else 'disabled'} | "
            f"min clearance={self.settings.action_min_clearance}m | "
            f"ceiling={self.settings.action_max_altitude}m"
        )

    def stop(self) -> None:
        """Abort a running mission and wait for it to end, or stop the robot safely when idle.

        Call it while the executor still spins: the aborted run's `stop_safely`
        needs MAVROS service replies, and its tools read live odometry.
        """
        future = self._mission_future
        if future is not None and not future.done():
            # Re-issued: a cancel before the run has started its Mission is a no-op.
            while not concurrent.futures.wait([future], timeout=_POLL_PERIOD).done:
                self.agent.cancel()
        else:
            self.tools.stop_safely()

    # ── Query handling ────────────────────────────────────────────────────────

    def _query_cb(self, msg: String) -> None:
        """Accept an incoming query and run it on the worker thread if idle.

        The query payload may be either a plain string (free-form CLI prompt) or
        a JSON object ``{"query": str, "metadata": {...}}``. The ``metadata``
        dict is passed opaquely through to the mission logger; the agent
        never sees it.
        """
        raw = msg.data.strip()
        if not raw:
            return

        metadata: dict[str, str] = {}
        query = raw
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict) and "query" in payload:
                query = str(payload.get("query", "")).strip()
                meta = payload.get("metadata") or {}
                if isinstance(meta, dict):
                    metadata = {str(k): str(v) for k, v in meta.items()}
        except (ValueError, TypeError):
            pass
        if not query:
            return

        with self._lock:
            if self._busy:
                self.get_logger().warning(
                    "Query dropped — inference or execution already in progress"
                )
                return
            if not self.llm.is_ready:
                self.get_logger().error("LLM not available — check Ollama connection")
                return
            self._busy = True

        self.get_logger().info(f"Query: {query}")
        robot_state = self.observation.get_robot_state()
        scene = self.observation.get_scene()
        self._mission_future = self._worker_pool.submit(
            self._run_mission, query, metadata, robot_state, scene
        )
        self._mission_future.add_done_callback(self._log_run_error)

    def _log_run_error(self, future: concurrent.futures.Future) -> None:
        """Log an exception that escaped a mission run, which the worker pool would swallow."""
        if future.exception() is not None:
            self.get_logger().error(f"Mission run crashed: {future.exception()!r}")

    def _run_mission(
        self,
        query: str,
        metadata: dict[str, str],
        robot_state: RobotState,
        scene: Scene,
    ) -> None:
        """Run the agent, then stop safely, log the mission and publish its terminal state."""
        try:
            self.agent.run(query)
        finally:
            self.tools.stop_safely()
            # The next mission queues behind this worker, so the snapshot below stays this one.
            with self._lock:
                self._busy = False
        state = self.monitor.execution_state
        self.mission_logger.log_mission(
            state.mission_id,
            state.query,
            state.plans[-1].reasoning if state.plans else "",
            [record.model_dump() for record in state.tool_records],
            state.state,
            robot_state,
            scene,
            metadata=metadata,
            final_robot_state=self.observation.get_robot_state(),
            started_at=state.started_at,
            duration_s=state.ended_at - state.started_at,
            replan_count=state.replan_count,
            model=self.settings.language_model,
        )
        with self._publish_lock:
            self._publish(state)

    # ── Execution state publishing ────────────────────────────────────────────

    def _poll_execution_state(self) -> None:
        """Publish the running Mission's Execution state if its content changed.

        Terminal Execution states are left to the run, which publishes them after logging.
        """
        with self._publish_lock:
            state = self.monitor.execution_state
            if (
                state is None
                or state.state in TERMINAL_MISSION_STATES
                or state == self._last_published
            ):
                return
            self._publish(state)

    def _publish(self, state: ExecutionState) -> None:
        """Publish the Execution state and remember it as the last one published."""
        self._last_published = state
        self.get_logger().info(f"Execution state: {state.state} — {state.message}")
        msg = String()
        msg.data = state.model_dump_json()
        self._state_pub.publish(msg)


def main(args: list[str] | None = None) -> None:
    """Spin the Agent and Observation nodes; on exit, abort a running mission, then shut down."""
    logging.basicConfig(format="[%(levelname)s] [%(name)s]: %(message)s")
    logging.getLogger("peace").setLevel(logging.INFO)
    # Ctrl+C must reach Python as KeyboardInterrupt: rclpy's SIGINT handler invalidates the
    # context before stop() can publish the aborted Execution state.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.SIGTERM)
    settings = get_settings()
    memory = Memory(settings.memory_window) if settings.memory_enable else None
    observation = ObservationNode(memory)
    node = AgentNode(observation, memory)
    executor = SingleThreadedExecutor()
    executor.add_node(observation)
    executor.add_node(node)
    # Spun on a thread so the nodes keep receiving while Ctrl+C aborts a running mission.
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    try:
        spin_thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        executor.shutdown()
        node.destroy_node()
        observation.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
