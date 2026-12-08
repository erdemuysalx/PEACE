"""The Agent node only takes queries; the Memory node it is wired to owns the data subscriptions."""

from unittest.mock import MagicMock

from peace.core.config import PeaceSettings


def _patch_settings_and_llm(monkeypatch):
    from peace.nodes import memory, planner_executor

    settings = PeaceSettings(_env_file=None, log_enable=False)
    monkeypatch.setattr(memory, "get_settings", lambda: settings)
    monkeypatch.setattr(planner_executor, "get_settings", lambda: settings)
    monkeypatch.setattr(planner_executor, "OllamaClient", MagicMock(name="OllamaClient"))
    return memory, planner_executor


def test_agent_node_subscribes_only_to_queries_and_hands_memory_to_tools(ros_stubs, monkeypatch):
    memory, planner_executor = _patch_settings_and_llm(monkeypatch)
    memory_node = memory.MemoryNode()

    node = planner_executor.AgentNode(memory_node)

    assert set(node.subscriptions) == {"/agent/query"}
    assert node.timers == []
    assert node.tools._memory is memory_node


def test_main_spins_agent_and_memory_nodes_in_one_single_threaded_executor(ros_stubs, monkeypatch):
    _, planner_executor = _patch_settings_and_llm(monkeypatch)
    executor_cls = ros_stubs["rclpy.executors"].SingleThreadedExecutor

    planner_executor.main()

    executor_cls.assert_called_once_with()
    executor = executor_cls.return_value
    added = [c.args[0] for c in executor.add_node.call_args_list]
    assert sorted(type(n).__name__ for n in added) == ["AgentNode", "MemoryNode"]
    executor.spin.assert_called_once_with()
