"""Platform-specific tool sets for the planner-executor.

Each platform exposes a concrete subclass of :class:`RobotTools` whose ``@tool``
decorated methods are dispatchable by the language model via :meth:`RobotTools.execute`.
"""

from peace.platforms.robot_tools import RobotTools, tool
from peace.platforms.uav_tools import UAVTools

__all__ = ["RobotTools", "UAVTools", "tool"]
