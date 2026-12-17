"""Seam 1: the Agent contract, driven through PlannerExecutorAgent with fakes."""

import json
import re
import threading

import pytest

from peace.exceptions import InferenceError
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


def _plan(*steps: tuple[str, dict], reasoning: str = "because", plan_id: str = "") -> str:
    return json.dumps(
        {
            "steps": [{"tool": t, "args": a, "reasoning": f"why {t}"} for t, a in steps],
            "reasoning": reasoning,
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
        self.formats: list = []

    def chat(self, messages: list[dict], *, format=None, num_predict_override=None) -> str:
        self.messages.append(messages)
        self.formats.append(format)
        response = self.responses.pop(0)
        if callable(response):
            response = response()
        if isinstance(response, Exception):
            raise response
        return response

    def user_message(self, call: int) -> str:
        return self.messages[call][1]["content"]


class FakeObservationNode:
    """Observation node with a settable robot state and latest Scene."""

    def __init__(self) -> None:
        self.robot_state = RobotState(timestamp=100.0, position_z=5.0, flight_mode="OFFBOARD")
        self.scene = Scene(timestamp=100.0, summary="", objects=[])

    def get_robot_state(self) -> RobotState:
        return self.robot_state.model_copy()

    def get_scene(self) -> Scene:
        return self.scene.model_copy()


class FakeTools:
    """Tool set that returns queued results; a result may be a callable run at execution time."""

    def __init__(self, *results) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, dict]] = []
        self.interrupted = False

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
    llm = FakeLlm(_plan(("takeoff", {"height": 5.0}), ("land", {})))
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
    assert [(s.tool, s.args) for s in plan.steps] == [("takeoff", {"height": 5.0}), ("land", {})]
    assert state.replan_count == 0
    assert [
        (r.plan_id, r.tool, r.args, r.reasoning, r.outcome, r.message) for r in state.tool_records
    ] == [
        (plan.plan_id, "takeoff", {"height": 5.0}, "why takeoff", "succeeded", "Takeoff complete"),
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
    assert tools.calls == [("takeoff", {"height": 5.0}), ("land", {})]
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
    agent = make_agent(
        llm, FakeTools(_failed("ERROR: Object 'car' not found"), _succeeded("Landed"))
    )

    agent.run("fly to the car")

    assert agent.execution_state.replan_count == 1
    # Ollama's grammar enforces schema key order; an example in another order makes the model loop.
    examples = re.findall(r"```json\n(.*?)```", prompt, re.DOTALL)
    assert len(examples) == 2
    for example in examples:
        keys = re.findall(r'^  "(\w+)":', example, re.MULTILINE)
        for plan_format in llm.formats:
            assert list(plan_format["properties"]) == keys


def test_replan_prompt_carries_the_observation_at_replan_time(make_agent):
    observation = FakeObservationNode()

    def fail_after_moving() -> ToolResult:
        observation.robot_state = RobotState(timestamp=120.0, position_x=7.0, position_z=4.0)
        return _failed("ERROR: Object 'car' not found")

    llm = FakeLlm(
        _plan(("takeoff", {"height": 5.0}), ("navigate_to_object", {"label": "car"})),
        _plan(("land", {})),
    )
    tools = FakeTools(_succeeded("Takeoff complete"), fail_after_moving, _succeeded("Landed"))
    agent = make_agent(llm, tools, observation=observation)

    agent.run("fly to the car")

    assert "Position: (0.00m, 0.00m, 5.00m)" in llm.user_message(0)
    replan = llm.user_message(1)
    assert replan.startswith("Original query: fly to the car\n\n")
    assert "Failure reason: ERROR: Object 'car' not found" in replan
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


def test_a_failed_result_replans_whatever_its_wording(make_agent):
    llm = FakeLlm(_plan(("waypoint", {"x": 10.0, "y": 0.0})), _plan(("land", {})))
    tools = FakeTools(_failed("Stopped 4.0m short of the waypoint"), _succeeded("Landed"))
    agent = make_agent(llm, tools)

    agent.run("fly east")

    state = agent.execution_state
    assert state.state == "succeeded"
    assert state.replan_count == 1
    assert "Failure reason: Stopped 4.0m short of the waypoint\n" in llm.user_message(1)
    assert [(s.tool, s.outcome) for s in state.tool_records] == [
        ("waypoint", "failed"),
        ("land", "succeeded"),
    ]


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
    tools = FakeTools(_failed("ERROR: Object 'car' not found"), _aborted(_BREACH))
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


def test_empty_plan_fails_without_running_tools(make_agent):
    llm = FakeLlm(_plan())
    tools = FakeTools()
    agent = make_agent(llm, tools)

    agent.run("do nothing")

    state = agent.execution_state
    assert state.state == "failed"
    assert state.message == "LLM returned empty plan"
    assert [plan.steps for plan in state.plans] == [[]]
    assert tools.calls == []


def test_inference_error_fails_the_mission(make_agent):
    llm = FakeLlm(InferenceError("Ollama chat failed: boom"))
    agent = make_agent(llm, FakeTools())

    agent.run("plan fails")

    state = agent.execution_state
    assert state.state == "failed"
    assert state.message == "Ollama chat failed: boom"
    assert state.ended_at is not None
    assert state.plans == []


def test_tool_exception_fails_the_mission(make_agent):
    llm = FakeLlm(_plan(("up", {"dist": 1.0})))
    agent = make_agent(llm, FakeTools(RuntimeError("tool exploded")))

    agent.run("go up")

    assert agent.execution_state.state == "failed"
    assert agent.execution_state.message == "tool exploded"


@pytest.mark.parametrize(
    "replan_response", [InferenceError("Ollama chat failed: boom"), "not json"]
)
def test_failed_replan_call_fails_the_mission_with_the_failing_steps_message(
    make_agent, replan_response
):
    llm = FakeLlm(_plan(("takeoff", {}), ("land", {})), replan_response)
    tools = FakeTools(_failed("ERROR: takeoff failed"))
    agent = make_agent(llm, tools)

    agent.run("take off and land")

    state = agent.execution_state
    assert state.state == "failed"
    assert state.message == "ERROR: takeoff failed"
    assert state.replan_count == 0
    assert len(llm.messages) == 2
    assert tools.calls == [("takeoff", {})]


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
        record(_failed("ERROR: not found")),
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
    planning = Gate(_plan(("takeoff", {"height": 5.0}), ("land", {})))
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
    agent = make_agent(llm, FakeTools(_failed("ERROR: takeoff failed"), _succeeded("Landed")))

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


@pytest.mark.parametrize("step_result", [_aborted(_INTERRUPTED), _failed("ERROR: takeoff failed")])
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
    assert state.message == "Mission aborted"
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
            FakeTools(_failed("ERROR: takeoff failed")),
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
    assert agent.execution_state.message == "Mission aborted"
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
