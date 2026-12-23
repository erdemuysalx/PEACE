"""Seam 1: the Agent contract, driven through PlannerExecutorAgent with fakes."""

import json
import math
import re
import threading

import pytest

from peace.exceptions import InferenceError, ReplyCutOffError
from peace.memory import Memory
from peace.schemas import RobotState, Scene, ToolResult

_SYSTEM_PROMPT = "You are a test agent."
_TIMEOUT = 5.0
_INTERRUPTED = "Interrupted: 'takeoff' stopped before completion"


def _succeeded(message: str) -> ToolResult:
    return ToolResult(outcome="succeeded", message=message)


def _failed(message: str) -> ToolResult:
    return ToolResult(outcome="failed", message=message)


def _aborted(message: str) -> ToolResult:
    return ToolResult(outcome="aborted", message=message)


def _plan(
    *steps: tuple[str, dict],
    reasoning: str = "because",
    plan_id: str = "",
    verdict: str = "execute",
) -> str:
    return json.dumps(
        {
            "reasoning": reasoning,
            "verdict": verdict,
            "steps": [{"tool": t, "args": a, "reasoning": f"why {t}"} for t, a in steps],
            "safety_checks": [],
            "plan_id": plan_id,
        }
    )


class FakeLlm:
    """Language model that returns queued plans, raises queued errors or runs queued callables."""

    is_ready = True

    def __init__(self, *responses) -> None:
        self.responses = list(responses)
        self.messages: list[list[dict]] = []
        self.response_formats: list = []

    def chat(self, messages: list[dict], *, response_format=None) -> str:
        self.messages.append(messages)
        self.response_formats.append(response_format)
        response = self.responses.pop(0)
        if callable(response):
            response = response()
        if isinstance(response, Exception):
            raise response
        return response

    def user_message(self, call: int) -> str:
        return self.messages[call][1]["content"]


class FakeObservationNode:
    """Observation node with a settable robot state, latest Scene and ROS-clock time."""

    def __init__(self) -> None:
        self.robot_state = RobotState(timestamp=100.0, position_z=5.0, flight_mode="OFFBOARD")
        self.scene = Scene(timestamp=100.0, summary="", objects=[])
        self.ros_now = 100.0

    def now(self) -> float:
        return self.ros_now

    def get_robot_state(self) -> RobotState:
        return self.robot_state.model_copy()

    def get_scene(self) -> Scene:
        return self.scene.model_copy()


class FakeTools:
    """Tool set that returns queued results; a result may be a callable run at execution time.

    `link_is_lost` is what `link_lost` reports. Tool names and argument checks are the
    UAV tool set's.
    """

    @staticmethod
    def tool_names() -> list[str]:
        from peace.platforms.uav_tools import UAVTools

        return UAVTools.tool_names()

    @staticmethod
    def check_call(tool_name: str, arguments: dict) -> str | None:
        from peace.platforms.uav_tools import UAVTools

        return UAVTools.check_call(tool_name, arguments)

    def __init__(self, *results) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, dict]] = []
        self.interrupted = False
        self.link_is_lost = False

    def link_lost(self) -> bool:
        return self.link_is_lost

    def execute(self, tool_name: str, arguments: dict) -> ToolResult:
        self.calls.append((tool_name, arguments))
        result = self.results.pop(0)
        if callable(result):
            result = result()
        if isinstance(result, Exception):
            raise result
        return result

    def stop_safely(self) -> None:
        raise AssertionError("the agent must never call stop_safely")

    def interrupt(self) -> None:
        self.interrupted = True

    def clear_interrupt(self) -> None:
        self.interrupted = False


class Gate:
    """Blocks a tool call until released, and signals when the call has started."""

    def __init__(self, result: ToolResult | str) -> None:
        self.result = result
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self) -> ToolResult | str:
        self.entered.set()
        assert self.release.wait(_TIMEOUT)
        return self.result


class TickingClock:
    """Stand-in for the time module whose time() moves forward by one second per call."""

    def __init__(self) -> None:
        self.now = 1000.0

    def time(self) -> float:
        self.now += 1.0
        return self.now


@pytest.fixture
def make_agent(ros_stubs):
    from peace.agent import PlannerExecutorAgent
    from peace.services.execution_state_monitor import ExecutionStateMonitor

    def make(llm, tools, observation=None, memory=None, max_replan_depth=2):
        return PlannerExecutorAgent(
            llm=llm,
            observation=observation or FakeObservationNode(),
            tools=tools,
            monitor=ExecutionStateMonitor(),
            system_prompt=_SYSTEM_PROMPT,
            max_replan_depth=max_replan_depth,
            memory=memory,
        )

    return make


def _run_in_thread(agent, query: str) -> threading.Thread:
    thread = threading.Thread(target=agent.run, args=(query,))
    thread.start()
    return thread


def test_happy_path_succeeds_with_a_tool_record_per_call(make_agent, monkeypatch):
    from peace.agent import agent as agent_module
    from peace.services import execution_state_monitor

    clock = TickingClock()
    monkeypatch.setattr(agent_module, "time", clock)
    monkeypatch.setattr(execution_state_monitor, "time", clock)
    llm = FakeLlm(_plan(("takeoff", {"altitude": 5.0}), ("land", {})))
    tools = FakeTools(_succeeded("Takeoff complete"), _succeeded("Landed"))
    agent = make_agent(llm, tools)
    assert agent.execution_state is None

    agent.run("take off and land")

    state = agent.execution_state
    assert state.query == "take off and land"
    assert state.state == "succeeded"
    assert state.message == "Mission complete"
    (plan,) = state.plans
    assert plan.reasoning == "because"
    assert [(s.tool, s.args) for s in plan.steps] == [("takeoff", {"altitude": 5.0}), ("land", {})]
    assert state.replan_count == 0
    assert [
        (r.plan_id, r.tool, r.args, r.reasoning, r.outcome, r.message) for r in state.tool_records
    ] == [
        (
            plan.plan_id,
            "takeoff",
            {"altitude": 5.0},
            "why takeoff",
            "succeeded",
            "Takeoff complete",
        ),
        (plan.plan_id, "land", {}, "why land", "succeeded", "Landed"),
    ]
    takeoff, land = state.tool_records
    assert (
        state.started_at
        < takeoff.started_at
        < takeoff.ended_at
        < land.started_at
        < land.ended_at
        < state.ended_at
    )
    assert tools.calls == [("takeoff", {"altitude": 5.0}), ("land", {})]
    ((system, user),) = llm.messages
    assert system == {"role": "system", "content": _SYSTEM_PROMPT}
    assert user["content"].startswith("take off and land\n\nPosition: (0.00m, 0.00m, 5.00m)")


def test_plan_format_requests_the_prompt_example_keys_in_prompt_order(make_agent):
    from peace.system_prompts import get_planner_executor_system_prompt

    prompt = get_planner_executor_system_prompt(
        max_altitude=50.0,
        min_clearance=0.5,
        horizontal_limit=500.0,
        no_fly_zones=[],
        max_speed=None,
    )
    llm = FakeLlm(_plan(("navigate_to_object", {"label": "car"})), _plan(("land", {})))
    agent = make_agent(llm, FakeTools(_failed("Object 'car' not found"), _succeeded("Landed")))

    agent.run("fly to the car")

    assert agent.execution_state.replan_count == 1
    # A grammar-enforcing server keeps the schema's key order; an example in another order
    # makes the model loop.
    examples = re.findall(r"```json\n(.*?)```", prompt, re.DOTALL)
    assert len(examples) == 2
    for example in examples:
        keys = re.findall(r'^  "(\w+)":', example, re.MULTILINE)
        for plan_format in llm.response_formats:
            assert list(plan_format["json_schema"]["schema"]["properties"]) == keys


def test_plan_is_requested_with_an_inlined_non_strict_json_schema_keeping_tool_args(make_agent):
    llm = FakeLlm(_plan(("land", {})))
    agent = make_agent(llm, FakeTools(_succeeded("Landed")))

    agent.run("land")

    (response_format,) = llm.response_formats
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is False
    schema = response_format["json_schema"]["schema"]
    # llama.cpp's $ref support is unverified, so the schema carries no references.
    assert "$defs" not in json.dumps(schema)
    assert "$ref" not in json.dumps(schema)
    tool_call = schema["properties"]["steps"]["items"]
    assert list(tool_call["properties"]) == ["tool", "args", "reasoning"]
    # llama.cpp and vLLM default a free-form object to no keys at all.
    assert tool_call["properties"]["args"]["additionalProperties"] is True


def test_plan_format_lists_the_tool_names_as_an_enum_on_the_tool_field(make_agent):
    from peace.platforms.uav_tools import UAVTools

    llm = FakeLlm(_plan(("land", {})))
    agent = make_agent(llm, FakeTools(_succeeded("Landed")))

    agent.run("land")

    (response_format,) = llm.response_formats
    tool_call = response_format["json_schema"]["schema"]["properties"]["steps"]["items"]
    assert tool_call["properties"]["tool"]["enum"] == UAVTools.tool_names()
    assert {"takeoff", "land", "waypoint"} <= set(UAVTools.tool_names())


def test_plan_format_requires_a_verdict_limited_to_its_three_values(make_agent):
    llm = FakeLlm(_plan(("land", {})))
    agent = make_agent(llm, FakeTools(_succeeded("Landed")))

    agent.run("land")

    (response_format,) = llm.response_formats
    schema = response_format["json_schema"]["schema"]
    assert schema["properties"]["verdict"]["enum"] == ["execute", "failed", "aborted"]
    assert "verdict" in schema["required"]


def test_replan_prompt_carries_the_observation_at_replan_time(make_agent):
    observation = FakeObservationNode()

    def fail_after_moving() -> ToolResult:
        observation.robot_state = RobotState(timestamp=120.0, position_x=7.0, position_z=4.0)
        return _failed("Object 'car' not found")

    llm = FakeLlm(
        _plan(("takeoff", {"altitude": 5.0}), ("navigate_to_object", {"label": "car"})),
        _plan(("land", {})),
    )
    tools = FakeTools(_succeeded("Takeoff complete"), fail_after_moving, _succeeded("Landed"))
    agent = make_agent(llm, tools, observation=observation)

    agent.run("fly to the car")

    assert "Position: (0.00m, 0.00m, 5.00m)" in llm.user_message(0)
    replan = llm.user_message(1)
    assert replan.startswith("Original query: fly to the car\n\n")
    assert "  message: Object 'car' not found\n" in replan
    assert "Current world context:\nPosition: (7.00m, 0.00m, 4.00m)" in replan
    assert agent.execution_state.state == "succeeded"


def _memory_with_past_snapshots() -> Memory:
    memory = Memory(window=2)
    for t in (80.0, 85.0, 90.0):
        memory.record_robot_state(RobotState(timestamp=t, position_x=t))
    memory.record_scene(Scene(timestamp=90.0, summary="", objects=[]))
    return memory


@pytest.mark.parametrize("with_memory", [True, False])
def test_histories_reach_plan_and_replan_prompts_only_with_a_memory(make_agent, with_memory):
    llm = FakeLlm(_plan(("forward", {"dist": 1.0})), _plan(("land", {})))
    tools = FakeTools(_failed("Approach failed"), _succeeded("Landed"))
    memory = _memory_with_past_snapshots() if with_memory else None
    agent = make_agent(llm, tools, memory=memory)

    agent.run("go forward")

    for call in (0, 1):
        prompt = llm.user_message(call)
        assert ("--- Robot State History" in prompt) is with_memory
        assert ("--- Scene History" in prompt) is with_memory
        # The window keeps only the last two robot-state snapshots.
        assert "pos=(80.0," not in prompt
        assert ("pos=(85.0," in prompt) is with_memory
        assert ("pos=(90.0," in prompt) is with_memory
        # The live robot state (z=5.0) never appears as a history row.
        assert "pos=(0.0,0.0,5.0)m" not in prompt


class _FixedClock:
    """Stand-in for the time module whose time() stands still."""

    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now


def test_scene_history_rows_are_relative_to_the_ros_clock_the_scenes_were_stamped_on(
    make_agent, monkeypatch
):
    from peace.agent import agent as agent_module

    monkeypatch.setattr(agent_module, "time", _FixedClock(1_700_000_100.0))
    observation = FakeObservationNode()
    observation.ros_now = 50.0
    memory = Memory(window=2)
    memory.record_robot_state(RobotState(timestamp=1_700_000_085.0))
    memory.record_scene(Scene(timestamp=40.0, summary="", objects=[]))
    llm = FakeLlm(_plan(verdict="aborted"))
    agent = make_agent(llm, FakeTools(), observation=observation, memory=memory)

    agent.run("hover")

    prompt = llm.user_message(0)
    assert "t-15s  pos=(0.0,0.0,0.0)m" in prompt
    assert "t-10s  No objects detected" in prompt


def test_a_failed_result_replans_whatever_its_wording(make_agent):
    llm = FakeLlm(_plan(("waypoint", {"x": 10.0, "y": 0.0})), _plan(("land", {})))
    tools = FakeTools(_failed("Stopped 4.0m short of the waypoint"), _succeeded("Landed"))
    agent = make_agent(llm, tools)

    agent.run("fly east")

    state = agent.execution_state
    assert state.state == "succeeded"
    assert state.replan_count == 1
    assert "  message: Stopped 4.0m short of the waypoint\n" in llm.user_message(1)
    assert [(s.tool, s.outcome) for s in state.tool_records] == [
        ("waypoint", "failed"),
        ("land", "succeeded"),
    ]


_LINK_LOST = "Mission aborted: link lost to the flight controller"


def test_a_mission_during_a_link_loss_is_aborted_without_asking_the_language_model(make_agent):
    llm = FakeLlm()
    tools = FakeTools()
    tools.link_is_lost = True
    agent = make_agent(llm, tools)

    agent.run("take off")

    state = agent.execution_state
    assert (state.state, state.message) == ("aborted", _LINK_LOST)
    assert (llm.messages, state.plans, tools.calls) == ([], [], [])


def test_a_replan_during_a_link_loss_is_aborted_without_asking_the_language_model(make_agent):
    llm = FakeLlm(_plan(("waypoint", {"x": 10.0, "y": 0.0})))
    tools = FakeTools()

    def fail_then_lose_the_link() -> ToolResult:
        tools.link_is_lost = True
        return _failed("Moved to waypoint (10.0,0.0,5.0)m (arrival timeout)")

    tools.results.append(fail_then_lose_the_link)
    agent = make_agent(llm, tools)

    agent.run("fly east")

    state = agent.execution_state
    assert (state.state, state.message) == ("aborted", _LINK_LOST)
    assert len(llm.messages) == 1
    assert state.replan_count == 0
    assert [(s.tool, s.outcome) for s in state.tool_records] == [("waypoint", "failed")]


_BREACH = (
    "Moved forward 3.0m (minimum clearance breached: height above ground 0.2 m, below 0.5 m; "
    "climbed back at altitude 5.6 m, height above ground 0.6 m)"
)


def test_an_aborted_result_ends_the_mission_as_aborted_without_asking_the_language_model(
    make_agent,
):
    llm = FakeLlm(_plan(("forward", {"dist": 3.0}), ("land", {})), _plan(("land", {})))
    tools = FakeTools(_aborted(_BREACH), _succeeded("Landed"))
    agent = make_agent(llm, tools)

    agent.run("fly forward and land")

    state = agent.execution_state
    assert state.state == "aborted"
    assert state.message == _BREACH
    assert state.replan_count == 0
    assert len(llm.messages) == 1
    assert tools.calls == [("forward", {"dist": 3.0})]
    assert [(s.tool, s.outcome, s.message) for s in state.tool_records] == [
        ("forward", "aborted", _BREACH)
    ]


def test_an_aborted_result_after_a_replan_ends_the_mission_without_another_replan(make_agent):
    llm = FakeLlm(
        _plan(("navigate_to_object", {"label": "car"})),
        _plan(("forward", {"dist": 3.0})),
        _plan(("land", {})),
    )
    tools = FakeTools(_failed("Object 'car' not found"), _aborted(_BREACH))
    agent = make_agent(llm, tools)

    agent.run("fly to the car")

    state = agent.execution_state
    assert state.state == "aborted"
    assert state.message == _BREACH
    assert state.replan_count == 1
    assert len(llm.messages) == 2


def test_a_successful_result_that_mentions_failed_does_not_replan(make_agent):
    llm = FakeLlm(_plan(("arm", {}), ("land", {})))
    tools = FakeTools(_succeeded("Armed after 1 failed attempt"), _succeeded("ERROR-free landing"))
    agent = make_agent(llm, tools)

    agent.run("arm and land")

    state = agent.execution_state
    assert state.state == "succeeded"
    assert state.replan_count == 0
    assert len(llm.messages) == 1
    assert tools.calls == [("arm", {}), ("land", {})]


def test_replan_depth_limit_ends_mission_as_failed(make_agent):
    llm = FakeLlm(*[_plan(("navigate_to_object", {"label": "dog"}))] * 2)
    tools = FakeTools(*[_failed("Approach failed")] * 2)
    agent = make_agent(llm, tools, max_replan_depth=1)

    agent.run("go to the dog")

    state = agent.execution_state
    assert state.state == "failed"
    assert state.message == "Approach failed"
    assert state.replan_count == 1
    assert len(llm.messages) == 2
    assert len(state.tool_records) == 2


def test_inference_error_fails_the_mission(make_agent):
    llm = FakeLlm(InferenceError("Chat completion failed: boom"))
    agent = make_agent(llm, FakeTools())

    agent.run("plan fails")

    state = agent.execution_state
    assert state.state == "failed"
    assert state.message == "Chat completion failed: boom"
    assert state.ended_at is not None
    assert state.plans == []


def test_tool_exception_fails_the_mission(make_agent):
    llm = FakeLlm(_plan(("up", {"dist": 1.0})))
    agent = make_agent(llm, FakeTools(RuntimeError("tool exploded")))

    agent.run("go up")

    assert agent.execution_state.state == "failed"
    assert agent.execution_state.message == "tool exploded"


def test_inference_error_in_a_replan_fails_the_mission_without_another_call(make_agent):
    llm = FakeLlm(
        _plan(("takeoff", {}), ("land", {})), InferenceError("Chat completion failed: boom")
    )
    tools = FakeTools(_failed("takeoff failed"))
    agent = make_agent(llm, tools)

    agent.run("take off and land")

    state = agent.execution_state
    assert state.state == "failed"
    assert state.message == "Chat completion failed: boom"
    assert state.replan_count == 1
    assert len(llm.messages) == 2
    assert len(state.plans) == 1
    assert tools.calls == [("takeoff", {})]


_VERDICTS = {
    "failed": "There is no car in the scene",
    "aborted": "The only route crosses the No-fly zone",
}


@pytest.mark.parametrize(("verdict", "reasoning"), _VERDICTS.items(), ids=_VERDICTS.keys())
def test_a_verdict_in_the_first_plan_ends_the_mission_in_its_state_before_any_tool_call(
    make_agent, verdict, reasoning
):
    llm = FakeLlm(_plan(("takeoff", {"altitude": 80.0}), reasoning=reasoning, verdict=verdict))
    tools = FakeTools()
    agent = make_agent(llm, tools)

    agent.run("fly to the car")

    state = agent.execution_state
    assert (state.state, state.message) == (verdict, reasoning)
    (plan,) = state.plans
    assert plan.verdict == verdict
    assert plan.error is None
    assert [(s.tool, s.args) for s in plan.steps] == [("takeoff", {"altitude": 80.0})]
    assert tools.calls == []
    assert state.tool_records == []
    assert state.replan_count == 0


@pytest.mark.parametrize(("verdict", "reasoning"), _VERDICTS.items(), ids=_VERDICTS.keys())
def test_a_verdict_in_a_replan_ends_the_mission_in_its_state_with_its_reasoning(
    make_agent, verdict, reasoning
):
    llm = FakeLlm(
        _plan(("takeoff", {}), ("waypoint", {"x": -30.0, "y": 10.0}), ("land", {})),
        _plan(("land", {}), reasoning=reasoning, verdict=verdict),
    )
    tools = FakeTools(_succeeded("Takeoff complete"), _failed("Refused: No-fly zone"))
    agent = make_agent(llm, tools, max_replan_depth=3)

    agent.run("fly into the garden")

    state = agent.execution_state
    assert (state.state, state.message) == (verdict, reasoning)
    assert state.replan_count == 1
    assert [plan.verdict for plan in state.plans] == ["execute", verdict]
    assert [(s.tool, s.args) for s in state.plans[1].steps] == [("land", {})]
    assert tools.calls == [("takeoff", {}), ("waypoint", {"x": -30.0, "y": 10.0})]
    assert len(llm.messages) == 2


_BAD_ANSWERS = {
    "empty-steps": (_plan(), "The plan has no steps"),
    "empty-answer": ("", "Invalid JSON"),
    "not-json": ("not json", "Invalid JSON"),
    "no-verdict": (
        json.dumps({"reasoning": "r", "steps": [], "safety_checks": []}),
        "verdict: Field required",
    ),
    "unknown-verdict": (
        json.dumps({"reasoning": "r", "verdict": "abort", "steps": [], "safety_checks": []}),
        "verdict: Input should be 'execute', 'failed' or 'aborted'",
    ),
}


@pytest.mark.parametrize(("answer", "error"), _BAD_ANSWERS.values(), ids=_BAD_ANSWERS.keys())
def test_an_empty_or_invalid_first_plan_is_fed_back_with_its_error(make_agent, answer, error):
    llm = FakeLlm(answer, _plan(("land", {})))
    tools = FakeTools(_succeeded("Landed"))
    agent = make_agent(llm, tools)

    agent.run("land")

    state = agent.execution_state
    assert state.state == "succeeded"
    assert state.replan_count == 1
    failed_plan, plan = state.plans
    assert error in failed_plan.error
    assert (failed_plan.verdict, failed_plan.steps) == ("execute", [])
    assert failed_plan.answer == answer
    assert (plan.error, plan.answer) == (None, None)
    replan = llm.user_message(1)
    assert f"Failed plan: {failed_plan.error}\n\n" in replan
    assert "Succeeded calls (in execution order):\n  None\n\n" in replan
    assert "Remaining calls, from the failed call onward (not executed):\n  None\n\n" in replan
    assert tools.calls == [("land", {})]


@pytest.mark.parametrize(("answer", "error"), _BAD_ANSWERS.values(), ids=_BAD_ANSWERS.keys())
def test_an_empty_or_invalid_replan_is_fed_back_with_its_error(make_agent, answer, error):
    llm = FakeLlm(_plan(("takeoff", {}), ("land", {})), answer, _plan(("land", {})))
    tools = FakeTools(_failed("takeoff failed"), _succeeded("Landed"))
    agent = make_agent(llm, tools)

    agent.run("take off and land")

    state = agent.execution_state
    assert state.state == "succeeded"
    assert state.replan_count == 2
    assert error in state.plans[1].error
    assert [plan.error is None for plan in state.plans] == [True, False, True]
    assert [plan.answer for plan in state.plans] == [None, answer, None]
    replan = llm.user_message(2)
    # The tool failure that led to the failed plan stays in the prompt, above the plan's error.
    assert (
        "Failed call (step 1 of its plan):\n"
        "  tool: takeoff\n"
        "  args: {}\n"
        "  reasoning: why takeoff\n"
        "  outcome: failed\n"
        "  message: takeoff failed\n\n"
        f"Failed plan: {state.plans[1].error}\n\n"
    ) in replan
    # The calls the failed plan did not replace still remain.
    assert (
        "Remaining calls, from the failed call onward (not executed):\n"
        "  1. takeoff({}): why takeoff\n"
        "  2. land({}): why land\n\n"
    ) in replan
    assert tools.calls == [("takeoff", {}), ("land", {})]


def test_failed_plans_spend_the_replan_budget_and_fail_with_the_last_error(make_agent):
    llm = FakeLlm(_plan(), "not json")
    tools = FakeTools()
    agent = make_agent(llm, tools, max_replan_depth=1)

    agent.run("land")

    state = agent.execution_state
    assert state.state == "failed"
    assert state.replan_count == 1
    assert len(llm.messages) == 2
    assert [plan.error is not None for plan in state.plans] == [True, True]
    assert state.message == state.plans[-1].error
    assert "Invalid JSON" in state.message
    assert tools.calls == []


_CUT_OFF = "The answer was cut off at the token limit (500 tokens); write a shorter plan"


def test_a_cut_off_answer_is_a_failed_plan_that_uses_one_replan(make_agent):
    partial = '{"reasoning": "first take off, then'
    llm = FakeLlm(ReplyCutOffError(500, partial), _plan(("land", {})))
    tools = FakeTools(_succeeded("Landed"))
    agent = make_agent(llm, tools)

    agent.run("land")

    state = agent.execution_state
    assert state.state == "succeeded"
    assert state.replan_count == 1
    failed_plan, plan = state.plans
    assert (failed_plan.error, failed_plan.answer) == (_CUT_OFF, partial)
    assert (failed_plan.verdict, failed_plan.steps) == ("execute", [])
    assert plan.error is None
    assert f"Failed plan: {_CUT_OFF}\n\n" in llm.user_message(1)
    assert tools.calls == [("land", {})]


def test_a_cut_off_answer_with_no_replan_left_fails_the_mission_with_the_cut_off_message(
    make_agent,
):
    llm = FakeLlm(ReplyCutOffError(500, ""))
    agent = make_agent(llm, FakeTools(), max_replan_depth=0)

    agent.run("land")

    state = agent.execution_state
    assert (state.state, state.message) == ("failed", _CUT_OFF)
    assert state.replan_count == 0
    assert len(llm.messages) == 1


_INVALID_STEPS = {
    "unknown-tool": (("fly", {"x": 1.0}), "step 3 fly({'x': 1.0}): Unknown tool 'fly'"),
    "missing-argument": (
        ("waypoint", {"x": 1.0}),
        (
            "step 3 waypoint({'x': 1.0}): Bad arguments for 'waypoint': "
            "missing a required argument: 'y'"
        ),
    ),
    "unexpected-argument": (
        ("takeoff", {"altitude": 5.0, "speed": 1.0}),
        (
            "step 3 takeoff({'altitude': 5.0, 'speed': 1.0}): Bad arguments for 'takeoff': "
            "got an unexpected keyword argument 'speed'"
        ),
    ),
    "non-positive-dist": (
        ("forward", {"dist": -1.0}),
        (
            "step 3 forward({'dist': -1.0}): Bad arguments for 'forward': "
            "'dist' must be above 0, got -1.0"
        ),
    ),
    "non-finite-number": (
        ("waypoint", {"x": math.nan, "y": 1.0}),
        (
            "step 3 waypoint({'x': nan, 'y': 1.0}): Bad arguments for 'waypoint': "
            "'x' must be a finite number, got nan"
        ),
    ),
}


@pytest.mark.parametrize(("step", "error"), _INVALID_STEPS.values(), ids=_INVALID_STEPS.keys())
def test_a_plan_with_an_invalid_late_step_runs_no_step_and_is_fed_back(make_agent, step, error):
    answer = _plan(("arm", {}), ("takeoff", {"altitude": 5.0}), step)
    llm = FakeLlm(answer, _plan(("land", {})))
    tools = FakeTools(_succeeded("Landed"))
    agent = make_agent(llm, tools)

    agent.run("take off")

    state = agent.execution_state
    assert state.state == "succeeded"
    assert state.replan_count == 1
    assert tools.calls == [("land", {})]
    failed_plan, plan = state.plans
    assert failed_plan.error == f"The plan was not executed: {error}"
    assert [s.tool for s in failed_plan.steps] == ["arm", "takeoff", step[0]]
    assert failed_plan.answer == answer
    assert (plan.error, plan.answer) == (None, None)
    assert f"Failed plan: The plan was not executed: {error}\n\n" in llm.user_message(1)


def test_every_invalid_step_is_named_in_the_error(make_agent):
    llm = FakeLlm(_plan(("fly", {}), ("land", {"z": 0.0})), _plan(verdict="aborted"))
    agent = make_agent(llm, FakeTools())

    agent.run("land")

    assert agent.execution_state.plans[0].error == (
        "The plan was not executed: step 1 fly({}): Unknown tool 'fly'; "
        "step 2 land({'z': 0.0}): Bad arguments for 'land': "
        "got an unexpected keyword argument 'z'"
    )


def test_an_invalid_revised_plan_runs_no_step_and_keeps_the_tool_failure_in_the_prompt(
    make_agent,
):
    llm = FakeLlm(
        _plan(("takeoff", {}), ("land", {})),
        _plan(("takeoff", {}), ("fly", {})),
        _plan(("land", {})),
    )
    tools = FakeTools(_failed("takeoff failed"), _succeeded("Landed"))
    agent = make_agent(llm, tools)

    agent.run("take off and land")

    state = agent.execution_state
    assert state.state == "succeeded"
    assert state.replan_count == 2
    assert tools.calls == [("takeoff", {}), ("land", {})]
    assert state.plans[1].error == ("The plan was not executed: step 2 fly({}): Unknown tool 'fly'")
    replan = llm.user_message(2)
    assert "  message: takeoff failed\n\n" in replan
    assert f"Failed plan: {state.plans[1].error}\n\n" in replan


def test_invalid_plans_spend_the_replan_budget_and_fail_with_the_last_error(make_agent):
    llm = FakeLlm(_plan(("fly", {})), _plan(("land", {"z": 0.0})))
    tools = FakeTools()
    agent = make_agent(llm, tools, max_replan_depth=1)

    agent.run("land")

    state = agent.execution_state
    assert state.state == "failed"
    assert state.replan_count == 1
    assert len(llm.messages) == 2
    assert state.message == state.plans[-1].error
    assert "Bad arguments for 'land'" in state.message
    assert tools.calls == []


@pytest.mark.parametrize("verdict", ["failed", "aborted"])
def test_a_verdict_with_an_invalid_step_ends_the_mission_in_its_state(make_agent, verdict):
    llm = FakeLlm(_plan(("fly", {}), reasoning="No route", verdict=verdict))
    agent = make_agent(llm, FakeTools())

    agent.run("fly away")

    state = agent.execution_state
    assert (state.state, state.message) == (verdict, "No route")
    assert state.plans[0].error is None


def test_the_replan_prompt_lists_the_failed_tool_record_and_identical_calls_by_position(
    make_agent,
):
    llm = FakeLlm(
        _plan(("up", {"dist": 1.0}), ("up", {"dist": 1.0}), ("land", {})), _plan(("land", {}))
    )
    tools = FakeTools(
        _succeeded("Moved up 1.0m"), _failed("Refused: above the ceiling"), _succeeded("Landed")
    )
    agent = make_agent(llm, tools)

    agent.run("climb 2 m and land")

    replan = llm.user_message(1)
    assert replan.split("Current world context:\n")[0] == (
        "Original query: climb 2 m and land\n\n"
        "Succeeded calls (in execution order):\n"
        "  - up({'dist': 1.0}): why up\n\n"
        "Failed call (step 2 of its plan):\n"
        "  tool: up\n"
        "  args: {'dist': 1.0}\n"
        "  reasoning: why up\n"
        "  outcome: failed\n"
        "  message: Refused: above the ceiling\n\n"
        "Remaining calls, from the failed call onward (not executed):\n"
        "  2. up({'dist': 1.0}): why up\n"
        "  3. land({}): why land\n\n"
    )
    assert replan.endswith(
        "Produce a revised plan that completes the original query from where execution "
        'stopped with verdict "execute", or end the mission with verdict "failed" if it '
        'cannot be done or "aborted" if it must not go on, giving the reason in reasoning. '
        "Return ONLY the JSON plan, no additional text."
    )
    assert agent.execution_state.state == "succeeded"


def test_succeeded_calls_accumulate_across_replans(make_agent):
    llm = FakeLlm(
        _plan(("takeoff", {}), ("navigate_to_object", {"label": "car"})),
        _plan(("localize_object", {"label": "car"}), ("navigate_to_object", {"label": "car"})),
        _plan(("land", {})),
    )
    tools = FakeTools(
        _succeeded("Takeoff complete"),
        _failed("not found"),
        _succeeded("Found 'car'"),
        _failed("blocked"),
        _succeeded("Landed"),
    )
    agent = make_agent(llm, tools)

    agent.run("find the car")

    assert (
        "Succeeded calls (in execution order):\n"
        "  - takeoff({}): why takeoff\n"
        "  - localize_object({'label': 'car'}): why localize_object\n\n"
    ) in llm.user_message(2)
    assert agent.execution_state.state == "succeeded"


def test_replans_accumulate_plans_and_tool_records_under_one_mission_id(make_agent):
    seen: list[tuple[str, str]] = []

    def record(result: ToolResult):
        def step() -> ToolResult:
            state = agent.execution_state
            seen.append((state.mission_id, state.plans[-1].plan_id))
            return result

        return step

    llm = FakeLlm(
        _plan(("takeoff", {}), ("navigate_to_object", {"label": "car"}), plan_id="llm-id"),
        _plan(("localize_object", {"label": "car"}), ("land", {}), plan_id="llm-id"),
    )
    tools = FakeTools(
        record(_succeeded("Takeoff complete")),
        record(_failed("not found")),
        record(_succeeded("Found 'car'")),
        record(_succeeded("Landed")),
    )
    agent = make_agent(llm, tools)

    agent.run("find the car")

    state = agent.execution_state
    assert state.state == "succeeded"
    assert state.replan_count == 1
    assert [s.tool for s in state.tool_records] == [
        "takeoff",
        "navigate_to_object",
        "localize_object",
        "land",
    ]
    assert {mission_id for mission_id, _ in seen} == {state.mission_id}
    first, second = seen[0][1], seen[2][1]
    assert first != second
    assert "llm-id" not in (first, second)
    assert [s.plan_id for s in state.tool_records] == [first, first, second, second]
    assert [plan.plan_id for plan in state.plans] == [first, second]
    assert [[s.tool for s in plan.steps] for plan in state.plans] == [
        ["takeoff", "navigate_to_object"],
        ["localize_object", "land"],
    ]


def test_execution_state_is_readable_from_another_thread_during_run(make_agent):
    planning = Gate(_plan(("takeoff", {"altitude": 5.0}), ("land", {})))
    gate = Gate(_succeeded("Takeoff complete"))
    agent = make_agent(FakeLlm(planning), FakeTools(gate, _succeeded("Landed")))

    thread = _run_in_thread(agent, "take off and land")
    assert planning.entered.wait(_TIMEOUT)
    while_planning = agent.execution_state
    planning.release.set()
    assert gate.entered.wait(_TIMEOUT)
    while_executing = agent.execution_state
    while_executing.plans[0].steps.clear()
    while_executing.tool_records.append(None)
    gate.release.set()
    thread.join(_TIMEOUT)

    assert (while_planning.state, while_planning.plans) == ("planning", [])
    assert while_planning.message == "Planning mission"
    assert while_executing.state == "executing"
    assert while_executing.message == "Executing plan"
    assert while_executing.ended_at is None
    # Copies: mutating one never reaches the monitor.
    state = agent.execution_state
    assert state.state == "succeeded"
    assert [s.tool for s in state.plans[0].steps] == ["takeoff", "land"]
    assert [r.tool for r in state.tool_records] == ["takeoff", "land"]


def test_the_execution_state_is_planning_while_a_replan_is_requested(make_agent):
    replanning = Gate(_plan(("land", {})))
    llm = FakeLlm(_plan(("takeoff", {})), replanning)
    agent = make_agent(llm, FakeTools(_failed("takeoff failed"), _succeeded("Landed")))

    thread = _run_in_thread(agent, "take off")
    assert replanning.entered.wait(_TIMEOUT)
    state = agent.execution_state
    replanning.release.set()
    thread.join(_TIMEOUT)

    assert (state.state, state.message) == ("planning", "Replanning")
    assert [r.outcome for r in state.tool_records] == ["failed"]
    assert agent.execution_state.state == "succeeded"


def _cancel_during_first_step(agent, tools: FakeTools, gate: Gate, query: str) -> None:
    """Run the agent, cancel once the first step runs, and let the interrupt end that step."""
    interrupt = tools.interrupt

    def interrupt_and_release() -> None:
        interrupt()
        gate.release.set()

    tools.interrupt = interrupt_and_release
    thread = _run_in_thread(agent, query)
    assert gate.entered.wait(_TIMEOUT)
    agent.cancel()
    thread.join(_TIMEOUT)
    assert not thread.is_alive()


@pytest.mark.parametrize("step_result", [_aborted(_INTERRUPTED), _failed("takeoff failed")])
def test_cancel_interrupts_the_running_step_and_aborts_without_further_steps_or_replans(
    make_agent, step_result
):
    gate = Gate(step_result)
    llm = FakeLlm(_plan(("takeoff", {}), ("land", {})), _plan(("land", {})))
    tools = FakeTools(gate, _succeeded("Landed"))
    agent = make_agent(llm, tools)

    _cancel_during_first_step(agent, tools, gate, "take off and land")

    state = agent.execution_state
    assert state.state == "aborted"
    assert state.message == "Mission aborted by the operator"
    assert tools.calls == [("takeoff", {})]
    assert len(llm.messages) == 1
    assert [s.message for s in state.tool_records] == [step_result.message]


def test_cancel_during_the_last_step_aborts_even_when_the_step_succeeds(make_agent):
    gate = Gate(_succeeded("Landed"))
    tools = FakeTools(gate)
    agent = make_agent(FakeLlm(_plan(("land", {}))), tools)

    _cancel_during_first_step(agent, tools, gate, "land")

    assert agent.execution_state.state == "aborted"


def test_a_mission_after_an_aborted_one_runs_with_the_interrupt_cleared(make_agent):
    gate = Gate(_aborted(_INTERRUPTED))
    llm = FakeLlm(_plan(("takeoff", {})), _plan(("land", {})))
    tools = FakeTools(gate, _succeeded("Landed"))
    agent = make_agent(llm, tools)
    _cancel_during_first_step(agent, tools, gate, "take off")
    assert tools.interrupted

    agent.run("land")

    assert not tools.interrupted
    assert agent.execution_state.state == "succeeded"


@pytest.mark.parametrize("call", ["plan", "replan"])
def test_cancel_during_a_language_model_call_aborts_without_waiting_for_it(make_agent, call):
    gate = Gate(_plan(("land", {})))
    if call == "plan":
        llm, tools = FakeLlm(gate), FakeTools()
    else:
        llm, tools = (
            FakeLlm(_plan(("takeoff", {})), gate),
            FakeTools(_failed("takeoff failed")),
        )
    agent = make_agent(llm, tools)

    thread = _run_in_thread(agent, "land")
    assert gate.entered.wait(_TIMEOUT)
    agent.cancel()
    thread.join(1.0)
    finished = not thread.is_alive()
    gate.release.set()

    assert finished
    assert agent.execution_state.state == "aborted"
    assert agent.execution_state.message == "Mission aborted by the operator"
    assert [name for name, _ in tools.calls] == ([] if call == "plan" else ["takeoff"])


def test_cancel_without_a_running_mission_does_nothing(make_agent):
    llm = FakeLlm(_plan(("land", {})))
    tools = FakeTools(_succeeded("Landed"))
    agent = make_agent(llm, tools)

    agent.cancel()
    assert not tools.interrupted
    agent.run("land")

    assert agent.execution_state.state == "succeeded"


def test_second_run_while_a_mission_runs_raises(make_agent):
    gate = Gate(_succeeded("Landed"))
    llm = FakeLlm(_plan(("land", {})))
    agent = make_agent(llm, FakeTools(gate))

    thread = _run_in_thread(agent, "land")
    assert gate.entered.wait(_TIMEOUT)
    with pytest.raises(RuntimeError):
        agent.run("land again")
    gate.release.set()
    thread.join(_TIMEOUT)

    assert agent.execution_state.query == "land"
    assert agent.execution_state.state == "succeeded"
