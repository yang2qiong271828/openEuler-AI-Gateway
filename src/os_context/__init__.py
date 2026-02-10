"""
操作系统上下文模块

提供进程取证和控制功能，将"网络工具"升级为"操作系统工具"。

模块：
- ProcessInspector: 从 /proc 获取进程详细信息
- ProcessController: 调用 OS 接口控制进程
- AdaptiveController: 根据 AI 判断自动响应

竞赛价值：
- 展示对 Linux /proc 虚拟文件系统的理解
- 展示对进程管理（Nice/信号）的理解
- 展示对容器（Cgroups）的理解
"""

from .process_inspector import (
    ProcessContext,
    ProcessInspector,
    inspect_process,
    get_process_display,
)

from .process_control import (
    ControlAction,
    ControlResult,
    ProcessController,
    AdaptiveController,
    renice_process,
    freeze_process,
    resume_process,
)

__all__ = [
    # 进程检查
    'ProcessContext',
    'ProcessInspector',
    'inspect_process',
    'get_process_display',
    # 进程控制
    'ControlAction',
    'ControlResult',
    'ProcessController',
    'AdaptiveController',
    'renice_process',
    'freeze_process',
    'resume_process',
]

