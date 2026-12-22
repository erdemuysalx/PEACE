"""
Agent node — the ROS driver that runs an Agent on mission queries.

The node wires the language model, the Observation node, the optional
Memory, the tools and the Execution state monitor into the agent, runs one
mission at a time on a worker thread, aborts it on the operator's cancel,
publishes the Execution state by polling the monitor, and after every mission
stops the robot safely and has the monitor append the final Execution state to
the Mission log.
"""

import concurrent.futures
import logging
import signal
import threading
import traceback

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Empty, String

from peace.agent import PlannerExecutorAgent
from peace.core.config import get_settings
from peace.large_model import LargeModel, make_openai_client
from peace.memory import Memory
from peace.nodes.observation import ObservationNode
from peace.platforms import UAVTools
from peace.schemas import TERMINAL_MISSION_STATES, ExecutionState, RobotState, Scene
from peace.services.constraint_enforcement_service import ConstraintEnforcementService
from peace.services.execution_state_monitor import ExecutionStateMonitor
from peace.system_prompts import get_planner_executor_system_prompt

_POLL_PERIOD = 0.1  # seconds


def _terminate_like_ctrl_c(signum: int, frame: object) -> None:
    """SIGTERM handler: take the Ctrl+C exit path, and ignore any further SIGTERM.

    A repeated SIGTERM would otherwise interrupt the safe stop it started.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


class AgentNode(Node):
    """
    ROS driver for an Agent; contains no agentic logic.

    Subscribes to:
      - TOPIC_QUERY — natural-language mission queries from the CLI
      - TOPIC_CANCEL — operator stop from the CLI: aborts the running Mission, no-op when idle

    Publishes:
      - TOPIC_EXECUTION_STATE — JSON-serialised ExecutionState for the CLI

    A query is dropped while a mission runs or when the language model is
    unavailable, and none is received before `start` has capped PX4's speeds.
    Otherwise the node records the robot state and latest Scene,
    runs `agent.run(query)` on a worker thread, and polls the Execution state
    monitor at 10 Hz, publishing the Execution state whenever its content changes.
    After the run it stops the robot safely, has the monitor stamp the model, the
    start and end robot states and the start Scene on the final Execution state and
    append it to the Mission log, and always publishes that terminal Execution state.
    If the run or the safe stop raises, the Mission ends as failed with the exception as
    its reason, is logged and published the same way, and the next query is accepted.
    """

    def __init__(self, observation: ObservationNode, memory: Memory | None = None) -> None:
        """Set up the language model, services, monitor, tools, agent, subscriber, publisher, timer.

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

        # ── Language model ───────────────────────────────────────────────────
        self.llm = LargeModel(
            make_openai_client(
                self.settings.llm_base_url, self.settings.llm_api_key, self.settings.llm_timeout
            ),
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            reasoning_effort=self.settings.llm_reasoning_effort,
        )
        if not self.llm.is_ready:
            available = ", ".join(self.llm.available_models) or "none"
            self.get_logger().error(
                f"LLM_MODEL '{self.settings.llm_model}' not listed at LLM_BASE_URL "
                f"{self.settings.llm_base_url}. Available: {available}"
            )

        # ── Services ─────────────────────────────────────────────────────────
        self.constraint_svc = ConstraintEnforcementService(
            min_clearance=self.settings.action_min_clearance,
            max_altitude=self.settings.action_max_altitude,
            horizontal_limit=self.settings.action_horizontal_limit,
            no_fly_zones=self.settings.geofence_no_fly_zones,
            max_speed=self.settings.action_max_speed,
        )
        self.monitor = ExecutionStateMonitor(
            self.settings.log_output_dir if self.settings.log_enable else None
        )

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
        self._reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self._reentrant_cb = ReentrantCallbackGroup()
        self._state_pub = self.create_publisher(
            String, self.settings.topic_execution_state, self._reliable_qos
        )
        self.create_timer(
            _POLL_PERIOD, self._poll_execution_state, callback_group=self._reentrant_cb
        )

        self.get_logger().info(
            f"Agent Node ready | model={self.settings.llm_model} | "
            f"control={'enabled' if self.settings.action_enable_control else 'disabled'} | "
            f"min clearance={self.settings.action_min_clearance}m | "
            f"ceiling={self.settings.action_max_altitude}m"
        )

    def start(self) -> None:
        """Cap PX4's speeds at the Speed limit, then subscribe to mission queries and cancels.

        Call it while the executor spins: the caps need MAVROS service replies.

        Raises:
            RobotError: PX4's speed caps could not be set; no query is accepted.
        """
        self.tools.apply_speed_caps()
        self.create_subscription(
            String,
            self.settings.topic_query,
            self._query_cb,
            self._reliable_qos,
            callback_group=self._reentrant_cb,
        )
        self.create_subscription(
            Empty,
            self.settings.topic_cancel,
            self._cancel_cb,
            self._reliable_qos,
            callback_group=self._reentrant_cb,
        )

    def stop(self) -> None:
        """Abort a running mission and wait for it to end, or stop the robot safely when idle.

        Then restore PX4's speed caps. Call it while the executor still spins: the aborted
        run's `stop_safely` and the restore need MAVROS service replies, and the tools read
        live odometry.
        """
        future = self._mission_future
        if future is not None and not future.done():
            # Re-issued: a cancel before the run has started its Mission is a no-op.
            while not concurrent.futures.wait([future], timeout=_POLL_PERIOD).done:
                self.agent.cancel()
        else:
            self.tools.stop_safely()
        self.tools.restore_speed_caps()

    # ── Query handling ────────────────────────────────────────────────────────

    def _query_cb(self, msg: String) -> None:
        """Accept an incoming plain-text query and run it on the worker thread if idle."""
        query = msg.data.strip()
        if not query:
            return

        with self._lock:
            if self._busy:
                self.get_logger().warning(
                    "Query dropped — inference or execution already in progress"
                )
                return
            if not self.llm.is_ready:
                self.get_logger().error("LLM not available — check LLM_BASE_URL and LLM_MODEL")
                return
            self._busy = True

        self.get_logger().info(f"Query: {query}")
        robot_state = self.observation.get_robot_state()
        scene = self.observation.get_scene()
        self._mission_future = self._worker_pool.submit(
            self._run_mission, query, robot_state, scene
        )
        self._mission_future.add_done_callback(self._log_run_error)

    def _cancel_cb(self, msg: Empty) -> None:
        """Abort the running Mission on the operator's request; no-op while no Mission runs.

        A cancel between accepting a query and the run starting its Mission is a no-op too.
        """
        self.get_logger().info("Cancel received")
        self.agent.cancel()

    def _log_run_error(self, future: concurrent.futures.Future) -> None:
        """Log an exception that escaped a mission run, which the worker pool would swallow."""
        if future.exception() is not None:
            self.get_logger().error(f"Mission run crashed: {future.exception()!r}")

    def _run_mission(
        self,
        query: str,
        robot_state: RobotState,
        scene: Scene,
    ) -> None:
        """Run the agent, then stop safely, log the Mission and publish its terminal state.

        If the agent's run or the safe stop raises, the Mission ends as `failed` with the
        exception as its reason, and is logged and published all the same.
        """
        previous = self.monitor.execution_state
        previous_id = previous.mission_id if previous is not None else None
        crashes: list[str] = []
        try:
            try:
                self.agent.run(query)
            except Exception as e:
                crashes.append(self._log_crash("Agent run", e))
                self._end_crashed(query, previous_id, crashes)
            try:
                self.tools.stop_safely()
            except Exception as e:
                crashes.append(self._log_crash("Safe stop", e))
                self._end_crashed(query, previous_id, crashes)
        finally:
            # The next mission queues behind this worker, so the snapshot below stays this one.
            with self._lock:
                self._busy = False
        state = self.monitor.log(
            model=self.settings.llm_model,
            start_robot_state=robot_state,
            end_robot_state=self.observation.get_robot_state(),
            start_scene=scene,
        )
        with self._publish_lock:
            self._publish(state)

    def _log_crash(self, stage: str, error: Exception) -> str:
        """Log the traceback of an exception that escaped `stage`; return its Mission reason."""
        trace = "".join(traceback.format_exception(error))
        self.get_logger().error(f"{stage} crashed:\n{trace}")
        return f"{stage} crashed: {type(error).__name__}: {error}"

    def _end_crashed(self, query: str, previous_id: str | None, crashes: list[str]) -> None:
        """End this run's Mission as `failed` with every crash so far as its reason.

        Args:
            query: The run's query, for a Mission the run never started.
            previous_id: Mission id the monitor held before the run, or None.
            crashes: Reason lines of the crashes, in order.
        """
        # Held so the poll never publishes a Mission started here before it ends.
        with self._publish_lock:
            state = self.monitor.execution_state
            if state is None or state.mission_id == previous_id:
                # The run raised before starting its Mission; record one so the crash is logged.
                self.monitor.start(query)
            self.monitor.end("failed", "; ".join(crashes))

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
    """Spin the Agent and Observation nodes, start the Agent node, and stop it on exit.

    Stopping aborts a running mission and restores PX4's speed caps; it runs when the start
    fails and on Ctrl+C or SIGTERM too. Then the nodes shut down.
    """
    logging.basicConfig(format="[%(levelname)s] [%(name)s]: %(message)s")
    logging.getLogger("peace").setLevel(logging.INFO)
    # Signals must reach Python as KeyboardInterrupt: rclpy's handlers invalidate the context
    # before stop() can publish the aborted Execution state and reach MAVROS.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, _terminate_like_ctrl_c)
    settings = get_settings()
    memory = Memory(settings.memory_window) if settings.memory_enable else None
    observation = ObservationNode(memory)
    node = AgentNode(observation, memory)
    executor = SingleThreadedExecutor()
    executor.add_node(observation)
    executor.add_node(node)
    # Spun on a thread so the nodes keep receiving while a signal aborts a running mission.
    # Waited on via an Event: a signal inside Thread.join() voids later joins (bpo-45274).
    spin_ended = threading.Event()

    def spin_until_shutdown() -> None:
        try:
            executor.spin()
        finally:
            spin_ended.set()

    spin_thread = threading.Thread(target=spin_until_shutdown, daemon=True)
    spin_thread.start()
    try:
        node.start()
        spin_ended.wait()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        executor.shutdown()
        spin_thread.join()
        node.destroy_node()
        observation.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
