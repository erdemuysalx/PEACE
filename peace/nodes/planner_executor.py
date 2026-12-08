"""
Agent node — implementing planner and executor pattern.

The LLM outputs a full MissionPlan (List[ToolCall]) in a single call;
UAVTools executes the steps deterministically with no LLM in the execution loop.
"""

import concurrent.futures
import json
import threading
import time
import uuid
from typing import Optional

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from peace.core.config import get_settings
from peace.exceptions import InferenceError
from peace.llm import OllamaClient
from peace.nodes.memory import MemoryNode
from peace.platforms import UAVTools
from peace.system_prompts import LANGUAGE_SYSTEM_PROMPT, build_context
from peace.schemas import RobotState, ExecutionStatus, MissionPlan, ToolCall, WorldModel
from peace.services.mission_logger_service import MissionLoggerService
from peace.services.constraint_enforcement_service import ConstraintEnforcementService


class AgentNode(Node):
    """
    Mission planning and flight execution node using the planner-executor pattern.

    Subscribes to:
      - /agent/query             — natural-language mission queries from the CLI

    Publishes:
      - /agent/execution_status  — JSON-serialised ExecutionStatus for the CLI

    On each query the LLM produces a full MissionPlan (list of ToolCalls) in a
    single inference call. UAVTools then executes each step deterministically
    with no LLM involvement. If a step fails and the replan budget allows,
    a new plan is generated for the remaining objectives (_replan_remaining).

    Robot state and world model are read from the Memory node, which owns the
    telemetry and scene-description subscriptions.
    """

    def __init__(self, memory: MemoryNode) -> None:
        """Set up the LLM client, services, subscriber, publisher, and tools."""
        super().__init__("agent_node")
        self.settings = get_settings()
        self.memory = memory

        if not self.settings.action_enable_control:
            self.get_logger().warning(
                "Control disabled — set ACTION_ENABLE_CONTROL=True to enable flight commands"
            )

        # ── Execution state ──────────────────────────────────────────────────
        self._lock = threading.RLock()
        self._executing = False

        # ── Worker pool for planner + executor) ──────────────────────────────
        self._worker_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self._inference_running = False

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
            min_altitude=self.settings.action_min_altitude,
            max_altitude=self.settings.action_max_altitude,
            horizontal_limit=self.settings.action_horizontal_limit,
        )
        self.mission_logger = MissionLoggerService(
            output_dir=self.settings.log_output_dir,
            enabled=self.settings.log_enable,
        )

        # ── QoS profiles ─────────────────────────────────────────────────────
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ── Callback groups ──────────────────────────────────────────────────
        reentrant_cb = ReentrantCallbackGroup()

        # ── Subscriber ────────────────────────────────────────────────────────
        self.create_subscription(
            String, "/agent/query", self._query_cb, reliable_qos, callback_group=reentrant_cb
        )

        # ── Publisher ─────────────────────────────────────────────────────────
        self._status_pub = self.create_publisher(String, "/agent/execution_status", reliable_qos)

        # ── UAVTools (owns MAVROS publisher + service clients) ──────────────
        self.tools = UAVTools(self, self.memory, self.constraint_svc, self.settings)

        self.get_logger().info(
            f"Agent Node ready | model={self.settings.language_model} | "
            f"control={'enabled' if self.settings.action_enable_control else 'disabled'} | "
            f"alt=[{self.settings.action_min_altitude}, {self.settings.action_max_altitude}]m"
        )

    def destroy_node(self) -> None:
        """Stop the tools, flush the data logger, and destroy the ROS node."""
        self.tools.stop_safely()
        self.mission_logger.close()
        super().destroy_node()

    # ── Query handling ────────────────────────────────────────────────────────

    def _query_cb(self, msg: String) -> None:
        """Accept an incoming query and dispatch it to the worker pool if idle.

        The query payload may be either a plain string (free-form CLI prompt) or
        a JSON object ``{"query": str, "metadata": {...}}``. The ``metadata``
        dict is passed opaquely through to the mission logger; the agent core
        never inspects its contents.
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
            if self._inference_running or self._executing:
                self.get_logger().warning("Query dropped — inference or execution already in progress")
                return
            if not self.llm.is_ready:
                self.get_logger().error("LLM not available — check Ollama connection")
                return
            self._inference_running = True

        self.get_logger().info(f"Query: {query}")
        self._worker_pool.submit(self._process_query, query, metadata)

    # ── Planner-executor pattern ────────────────────────────────────────────────

    def _process_query(
        self, user_query: str, metadata: Optional[dict[str, str]] = None
    ) -> None:
        """Call the LLM to produce a MissionPlan, then hand off to _execute_plan."""
        metadata = metadata or {}
        mission_id = ""
        robot_state = None
        world_model = None
        started_at = time.time()
        model_name = self.settings.language_model
        try:
            robot_state = self.memory.get_robot_state()
            world_model = self.memory.get_world_model()
            context = self._build_context(robot_state, world_model)
            messages = [
                {"role": "system", "content": LANGUAGE_SYSTEM_PROMPT},
                {"role": "user", "content": f"{user_query}\n\n{context}"},
            ]
            mission_id = str(uuid.uuid4())
            self._publish_execution_status(mission_id, "executing", "Planning mission")
            raw = self.llm.chat(messages=messages, format=MissionPlan.model_json_schema())
            plan = MissionPlan.model_validate_json(raw)
            plan.user_query = user_query
            plan.mission_id = mission_id
            if not plan.steps:
                self._publish_execution_status(mission_id, "failed", "LLM returned empty plan")
                self.mission_logger.log_mission(
                    mission_id, user_query, "", [], "failed", robot_state, world_model,
                    metadata=metadata,
                    final_robot_state=self.memory.get_robot_state(),
                    started_at=started_at, duration_s=time.time() - started_at,
                    replan_count=0, model=model_name,
                )
                with self._lock:
                    self._inference_running = False
                return
            step_summaries = [
                f"{s.tool}({', '.join(f'{k}={v}' for k, v in s.args.items())})"
                if s.args else s.tool
                for s in plan.steps
            ]
            self._publish_execution_status(
                mission_id, "executing", "Executing plan",
                reasoning=plan.reasoning, steps=step_summaries,
                current_index=0, total=len(plan.steps),
            )
            with self._lock:
                self._executing = True
                self._inference_running = False
            self._worker_pool.submit(
                self._execute_plan, plan, robot_state, world_model,
                0, metadata, started_at, model_name,
            )
        except InferenceError as e:
            self.get_logger().error(f"LLM inference failed: {e}")
            self._publish_execution_status("", "failed", str(e))
            self.mission_logger.log_mission(
                mission_id, user_query, "", [], "failed", robot_state, world_model,
                metadata=metadata,
                final_robot_state=self.memory.get_robot_state(),
                started_at=started_at, duration_s=time.time() - started_at,
                replan_count=0, model=model_name,
            )
            with self._lock:
                self._inference_running = False
        except Exception as e:
            self.get_logger().error(f"Query processing error: {type(e).__name__}: {e}")
            self._publish_execution_status("", "failed", str(e))
            self.mission_logger.log_mission(
                mission_id, user_query, "", [], "failed", robot_state, world_model,
                metadata=metadata,
                final_robot_state=self.memory.get_robot_state(),
                started_at=started_at, duration_s=time.time() - started_at,
                replan_count=0, model=model_name,
            )
            with self._lock:
                self._inference_running = False

    # ── Plan execution ────────────────────────────────────────────────────────

    def _execute_plan(
        self,
        plan: MissionPlan,
        robot_state: RobotState,
        world_model: WorldModel,
        replan_depth: int = 0,
        metadata: Optional[dict[str, str]] = None,
        started_at: float = 0.0,
        model_name: str = "",
    ) -> None:
        """Execute plan steps sequentially, triggering a replan on step failure if allowed."""
        metadata = metadata or {}
        mission_id = plan.mission_id
        steps = list(plan.steps)
        completed: list[ToolCall] = []
        executed_steps: list[dict] = []
        final_state = "failed"
        try:
            for i, step in enumerate(steps):
                self._publish_execution_status(
                    mission_id, "executing",
                    f"Step {i + 1}/{len(steps)}: {step.tool}",
                    current_index=i + 1, total=len(steps),
                )
                result = self.tools.execute(step.tool, step.args)
                self.get_logger().info(f"[STEP {i + 1}/{len(steps)}] {step.tool} -> {result}")
                executed_steps.append(
                    {"tool": step.tool, "args": step.args, "result": result, "reasoning": step.reasoning}
                )
                if "failed" in result.lower() or result.startswith("ERROR"):
                    if replan_depth < self.settings.agent_max_replan_depth:
                        new_plan = self._replan_remaining(plan, completed, result)
                        if new_plan:
                            final_state = "replanning"
                            self._execute_plan(
                                new_plan, robot_state, world_model, replan_depth + 1,
                                metadata, started_at, model_name,
                            )
                            return
                    self._publish_execution_status(mission_id, "failed", result)
                    return
                completed.append(step)
            self._publish_execution_status(mission_id, "completed", "Mission complete")
            final_state = "completed"
        except Exception as e:
            self.get_logger().error(f"Plan execution error: {e}")
            self._publish_execution_status(mission_id, "failed", str(e))
        finally:
            # Only the terminal call in the replan recursion writes the row, so each
            # mission produces exactly one log entry. replan_depth doubles as the
            # replan_count for that mission.
            if final_state != "replanning":
                final_robot_state = self.memory.get_robot_state()
                self.mission_logger.log_mission(
                    mission_id, plan.user_query or "", plan.reasoning,
                    executed_steps, final_state, robot_state, world_model,
                    metadata=metadata,
                    final_robot_state=final_robot_state,
                    started_at=started_at,
                    duration_s=(time.time() - started_at) if started_at else 0.0,
                    replan_count=replan_depth, model=model_name,
                )
                with self._lock:
                    self._executing = False
                self.tools.stop_safely()

    def _replan_remaining(
        self,
        plan: MissionPlan,
        completed: list[ToolCall],
        failure_reason: str,
    ) -> Optional[MissionPlan]:
        """
        Issue a replanning LLM call describing the mission state and failure reason.

        Returns a new MissionPlan for the remaining objectives, or None on error.
        """
        context = self._build_context(self.memory.get_robot_state(), self.memory.get_world_model())

        completed_summary = (
            "\n".join(f"  - {s.tool}({s.args}): {s.reasoning}" for s in completed)
            if completed
            else "  None"
        )
        remaining_summary = (
            "\n".join(
                f"  - {s.tool}({s.args}): {s.reasoning}"
                for s in plan.steps
                if s not in completed
            )
            if plan.steps
            else "  None"
        )

        replan_user = (
            f"Original query: {plan.user_query or ''}\n\n"
            f"Completed steps:\n{completed_summary}\n\n"
            f"Remaining steps (not yet executed):\n{remaining_summary}\n\n"
            f"Failure reason: {failure_reason}\n\n"
            f"Current world context:\n{context}\n\n"
            "Produce a revised MissionPlan for the remaining objectives only. "
            "Return ONLY the JSON mission plan, no additional text."
        )
        try:
            raw = self.llm.chat(
                messages=[
                    {"role": "system", "content": LANGUAGE_SYSTEM_PROMPT},
                    {"role": "user", "content": replan_user},
                ],
                format=MissionPlan.model_json_schema(),
            )
            new_plan = MissionPlan.model_validate_json(raw)
            new_plan.mission_id = new_plan.mission_id or str(uuid.uuid4())
            new_plan.user_query = new_plan.user_query or plan.user_query
            self.get_logger().info(
                f"[REPLAN REASONING] {new_plan.reasoning}"
            )
            self.get_logger().info(
                f"Replanned mission: {len(new_plan.steps)} step(s)"
            )
            return new_plan
        except Exception as e:
            self.get_logger().error(f"Replanning failed: {type(e).__name__}: {e}")
            return None

    def _build_context(self, robot_state: RobotState, world_model: WorldModel) -> str:
        """Format the given snapshots, plus both memory histories when memory is enabled."""
        robot_state_history: list[RobotState] = []
        world_model_history: list[WorldModel] = []
        if self.settings.agent_enable_memory:
            window = self.settings.agent_memory_window
            robot_state_history = self.memory.get_robot_state_history(window)
            world_model_history = self.memory.get_world_model_history(window)
        return build_context(
            robot_state, world_model, robot_state_history, world_model_history, time.time()
        )

    # ── Status publishing ─────────────────────────────────────────────────────

    def _publish_execution_status(
        self,
        mission_id: str,
        state: str,
        message: str,
        reasoning: str = "",
        steps: list[str] | None = None,
        current_index: int = 0,
        total: int = 0,
    ) -> None:
        """Publish an execution status update."""
        status = ExecutionStatus(
            mission_id=mission_id,
            current_waypoint_index=current_index,
            total_waypoints=total,
            state=state,
            position_error=0.0,
            message=message,
            timestamp=time.time(),
            reasoning=reasoning,
            steps=steps or [],
        )
        msg = String()
        msg.data = status.model_dump_json()
        self._status_pub.publish(msg)


def main(args=None) -> None:
    """Initialise ROS2, spin the AgentNode and MemoryNode in one executor, and shut down on exit."""
    rclpy.init(args=args)
    memory = MemoryNode()
    node = AgentNode(memory)
    executor = SingleThreadedExecutor()
    executor.add_node(memory)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        memory.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
