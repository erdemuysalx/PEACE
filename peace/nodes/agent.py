"""
Agent node — the ROS driver that runs an Agent on mission queries.

The node wires the language model client, the Observation node, the optional
Memory and the tools into the agent, runs one mission at a time on a worker
thread, publishes the mission's progress by polling the agent, and after every
mission stops the robot safely and writes one CSV row.
"""

import concurrent.futures
import json
import logging
import threading
import time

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
from peace.schemas import TERMINAL_MISSION_STATES, ExecutionStatus, Mission, RobotState, WorldModel
from peace.services.constraint_enforcement_service import ConstraintEnforcementService
from peace.services.mission_logger_service import MissionLoggerService
from peace.system_prompts import get_planner_executor_system_prompt

_STATUS_POLL_PERIOD = 0.1  # seconds


class AgentNode(Node):
    """
    ROS driver for an Agent; contains no agentic logic.

    Subscribes to:
      - TOPIC_QUERY — natural-language mission queries from the CLI

    Publishes:
      - TOPIC_EXECUTION_STATUS — JSON-serialised ExecutionStatus for the CLI

    A query is dropped while a mission runs or when the language model is
    unavailable. Otherwise the node records the robot state and world model,
    runs `agent.run(query)` on a worker thread, and polls `agent.mission` at
    10 Hz, publishing a status whenever it changes. After the run it stops the
    robot safely, writes the mission's CSV row and publishes the terminal status.
    """

    def __init__(self, observation: ObservationNode, memory: Memory | None = None) -> None:
        """Set up the LLM client, services, tools, agent, subscriber, publisher and poll timer.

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
        self._status_lock = threading.Lock()
        self._last_status: dict | None = None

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

        # ── Tools and agent ──────────────────────────────────────────────────
        self.tools = UAVTools(self, self.observation, self.constraint_svc, self.settings)
        self.agent = PlannerExecutorAgent(
            llm=self.llm,
            observation=self.observation,
            tools=self.tools,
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
        self._status_pub = self.create_publisher(
            String, self.settings.topic_execution_status, reliable_qos
        )
        self.create_timer(_STATUS_POLL_PERIOD, self._poll_status, callback_group=reentrant_cb)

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
            while not concurrent.futures.wait([future], timeout=_STATUS_POLL_PERIOD).done:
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
        world_model = self.observation.get_world_model()
        self._mission_future = self._worker_pool.submit(
            self._run_mission, query, metadata, robot_state, world_model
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
        world_model: WorldModel,
    ) -> None:
        """Run the agent, then stop safely, log the mission and publish its terminal status."""
        try:
            self.agent.run(query)
        finally:
            self.tools.stop_safely()
            # The next mission queues behind this worker, so the snapshot below stays this one.
            with self._lock:
                self._busy = False
        mission = self.agent.mission
        self.mission_logger.log_mission(
            mission.mission_id,
            mission.query,
            mission.reasoning,
            [step.model_dump() for step in mission.executed_steps],
            mission.state,
            robot_state,
            world_model,
            metadata=metadata,
            final_robot_state=self.observation.get_robot_state(),
            started_at=mission.started_at,
            duration_s=mission.ended_at - mission.started_at,
            replan_count=mission.replan_count,
            model=self.settings.language_model,
        )
        with self._status_lock:
            self._publish_if_changed(mission)

    # ── Status publishing ─────────────────────────────────────────────────────

    def _poll_status(self) -> None:
        """Publish the running mission's status if it changed; the run publishes terminal ones."""
        with self._status_lock:
            mission = self.agent.mission
            if mission is None or mission.state in TERMINAL_MISSION_STATES:
                return
            self._publish_if_changed(mission)

    def _publish_if_changed(self, mission: Mission) -> None:
        """Publish the Mission as an ExecutionStatus unless it equals the last one published."""
        planning = mission.state == "planning"
        status = ExecutionStatus(
            mission_id=mission.mission_id,
            current_waypoint_index=mission.current_step,
            total_waypoints=mission.total_steps,
            state="executing" if planning else mission.state,
            position_error=0.0,
            message="Planning mission" if planning else mission.message,
            timestamp=time.time(),
            reasoning=mission.reasoning,
            steps=mission.planned_steps,
        )
        content = status.model_dump(exclude={"timestamp"})
        if content == self._last_status:
            return
        self._last_status = content
        self.get_logger().info(f"Status: {status.state} — {status.message}")
        msg = String()
        msg.data = status.model_dump_json()
        self._status_pub.publish(msg)


def main(args: list[str] | None = None) -> None:
    """Spin the Agent and Observation nodes; on exit, abort a running mission, then shut down."""
    logging.basicConfig(format="[%(levelname)s] [%(name)s]: %(message)s")
    logging.getLogger("peace").setLevel(logging.INFO)
    # Ctrl+C must reach Python as KeyboardInterrupt: rclpy's SIGINT handler invalidates the
    # context before stop() can publish the aborted status.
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
