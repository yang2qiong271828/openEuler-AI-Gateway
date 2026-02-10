"""
进程控制器 - 调用 OS 接口干预进程资源

基于 AI 流量识别结果，通过 OS 系统调用控制进程：
- Renice: 调整 CPU 优先级 (Nice 值)
- CPU Affinity: 绑定进程到特定 CPU 核心
- Freeze: 冻结进程 (SIGSTOP)
- Resume: 恢复进程 (SIGCONT)

适用于 OpenEuler/Linux 系统。
"""

import os
import signal
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Set
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class ControlAction(Enum):
    RENICE = "renice"
    CPU_AFFINITY = "cpu_affinity"
    FREEZE = "freeze"
    RESUME = "resume"
    TERMINATE = "terminate"
    KILL = "kill"


@dataclass
class ControlResult:
    success: bool
    action: ControlAction
    pid: int
    message: str
    timestamp: datetime
    details: Dict[str, Any] = field(default_factory=dict)
    
    def format_display(self) -> str:
        status = "✅" if self.success else "❌"
        return f"{status} [{self.action.value}] PID {self.pid}: {self.message}"


class ProcessController:
    """
    进程控制器
    
    提供进程级别的 OS 资源控制能力：
    - Nice 优先级调整
    - CPU 亲和性设置（绑核）
    - 进程冻结/恢复
    """
    
    NICE_MAX = 19
    NICE_MIN = -20
    
    def __init__(self, dry_run: bool = False):
        """
        初始化进程控制器
        
        Args:
            dry_run: 模拟模式，不实际执行操作
        """
        self.dry_run = dry_run
        self.action_history: List[ControlResult] = []
        
        # 检测系统能力
        self._has_sched_affinity = hasattr(os, 'sched_setaffinity')
        self._cpu_count = os.cpu_count() or 4
        
        if not self._has_sched_affinity:
            logger.warning("当前系统不支持 CPU 亲和性设置 (非 Linux 环境)")
    
    def set_cpu_affinity(self, pid: int, cpu_list: List[int]) -> ControlResult:
        """
        设置进程 CPU 亲和性 (核心 OS 调度功能)
        
        将进程绑定到特定 CPU 核心，避免上下文切换干扰。
        
        Args:
            pid: 进程 ID
            cpu_list: CPU 核心列表，如 [0, 1] 表示绑定到 CPU 0 和 1
            
        Returns:
            ControlResult
        """
        # 验证 CPU 列表
        valid_cpus = [c for c in cpu_list if 0 <= c < self._cpu_count]
        if not valid_cpus:
            return ControlResult(
                success=False,
                action=ControlAction.CPU_AFFINITY,
                pid=pid,
                message=f"无效的 CPU 列表: {cpu_list} (系统有 {self._cpu_count} 个 CPU)",
                timestamp=datetime.now(),
            )
        
        if self.dry_run:
            result = ControlResult(
                success=True,
                action=ControlAction.CPU_AFFINITY,
                pid=pid,
                message=f"[模拟] 进程将绑定到 CPU {valid_cpus}",
                timestamp=datetime.now(),
                details={'cpu_list': valid_cpus},
            )
            self.action_history.append(result)
            return result
        
        # 检查系统支持
        if not self._has_sched_affinity:
            return ControlResult(
                success=False,
                action=ControlAction.CPU_AFFINITY,
                pid=pid,
                message="当前系统不支持 CPU 亲和性设置 (非 Linux 环境)",
                timestamp=datetime.now(),
            )
        
        try:
            # 获取旧的亲和性
            try:
                old_affinity = list(os.sched_getaffinity(pid))
            except:
                old_affinity = list(range(self._cpu_count))
            
            # 设置新的亲和性
            os.sched_setaffinity(pid, set(valid_cpus))
            
            # 验证设置
            new_affinity = list(os.sched_getaffinity(pid))
            
            result = ControlResult(
                success=True,
                action=ControlAction.CPU_AFFINITY,
                pid=pid,
                message=f"CPU 亲和性: {old_affinity} → {new_affinity}",
                timestamp=datetime.now(),
                details={
                    'old_affinity': old_affinity,
                    'new_affinity': new_affinity,
                },
            )
            logger.info(f"🔧 PID {pid} 绑定到 CPU {new_affinity}")
            
        except PermissionError:
            result = ControlResult(
                success=False,
                action=ControlAction.CPU_AFFINITY,
                pid=pid,
                message="权限不足 (需要 root 或 CAP_SYS_NICE)",
                timestamp=datetime.now(),
            )
        except ProcessLookupError:
            result = ControlResult(
                success=False,
                action=ControlAction.CPU_AFFINITY,
                pid=pid,
                message="进程不存在",
                timestamp=datetime.now(),
            )
        except OSError as e:
            result = ControlResult(
                success=False,
                action=ControlAction.CPU_AFFINITY,
                pid=pid,
                message=str(e),
                timestamp=datetime.now(),
            )
        
        self.action_history.append(result)
        return result
    
    def get_cpu_affinity(self, pid: int) -> Optional[List[int]]:
        """
        获取进程的 CPU 亲和性
        
        Returns:
            CPU 核心列表，失败返回 None
        """
        if not self._has_sched_affinity:
            return None
        
        try:
            return list(os.sched_getaffinity(pid))
        except:
            return None
    
    def renice(self, pid: int, nice_value: int = 19) -> ControlResult:
        """
        调整进程 Nice 优先级
        
        Nice 值范围: -20 (最高优先级) 到 19 (最低优先级)
        普通用户只能增加 Nice 值（降低优先级），root 可以设置任意值。
        
        Args:
            pid: 进程 ID
            nice_value: 目标 Nice 值
            
        Returns:
            ControlResult
        """
        nice_value = max(self.NICE_MIN, min(self.NICE_MAX, nice_value))
        
        try:
            old_nice = os.getpriority(os.PRIO_PROCESS, pid)
        except:
            old_nice = 0
        
        if self.dry_run:
            result = ControlResult(
                success=True,
                action=ControlAction.RENICE,
                pid=pid,
                message=f"[模拟] Nice 值将从 {old_nice} 调整为 {nice_value}",
                timestamp=datetime.now(),
                details={'old_nice': old_nice, 'new_nice': nice_value},
            )
        else:
            try:
                os.setpriority(os.PRIO_PROCESS, pid, nice_value)
                new_nice = os.getpriority(os.PRIO_PROCESS, pid)
                result = ControlResult(
                    success=True,
                    action=ControlAction.RENICE,
                    pid=pid,
                    message=f"Nice: {old_nice} → {new_nice}",
                    timestamp=datetime.now(),
                    details={'old_nice': old_nice, 'new_nice': new_nice},
                )
                logger.info(f"⚡ PID {pid} Nice: {old_nice} → {new_nice}")
                
            except PermissionError:
                result = ControlResult(
                    success=False,
                    action=ControlAction.RENICE,
                    pid=pid,
                    message="权限不足 (降低 Nice 需要 root)",
                    timestamp=datetime.now(),
                )
            except ProcessLookupError:
                result = ControlResult(
                    success=False,
                    action=ControlAction.RENICE,
                    pid=pid,
                    message="进程不存在",
                    timestamp=datetime.now(),
                )
            except OSError as e:
                result = ControlResult(
                    success=False,
                    action=ControlAction.RENICE,
                    pid=pid,
                    message=str(e),
                    timestamp=datetime.now(),
                )
        
        self.action_history.append(result)
        return result
    
    def freeze(self, pid: int) -> ControlResult:
        if self.dry_run:
            result = ControlResult(
                success=True, action=ControlAction.FREEZE, pid=pid,
                message="[模拟] 进程将被冻结", timestamp=datetime.now(),
            )
        else:
            try:
                os.kill(pid, signal.SIGSTOP)
                result = ControlResult(
                    success=True, action=ControlAction.FREEZE, pid=pid,
                    message="进程已冻结", timestamp=datetime.now(),
                )
            except Exception as e:
                result = ControlResult(
                    success=False, action=ControlAction.FREEZE, pid=pid,
                    message=str(e), timestamp=datetime.now(),
                )
        
        self.action_history.append(result)
        return result
    
    def resume(self, pid: int) -> ControlResult:
        if self.dry_run:
            result = ControlResult(
                success=True, action=ControlAction.RESUME, pid=pid,
                message="[模拟] 进程将被恢复", timestamp=datetime.now(),
            )
        else:
            try:
                os.kill(pid, signal.SIGCONT)
                result = ControlResult(
                    success=True, action=ControlAction.RESUME, pid=pid,
                    message="进程已恢复", timestamp=datetime.now(),
                )
            except Exception as e:
                result = ControlResult(
                    success=False, action=ControlAction.RESUME, pid=pid,
                    message=str(e), timestamp=datetime.now(),
                )
        
        self.action_history.append(result)
        return result
    
    def get_process_state(self, pid: int) -> Dict[str, Any]:
        result = {'pid': pid, 'exists': False, 'nice': None, 'state': None}
        try:
            os.kill(pid, 0)
            result['exists'] = True
            result['nice'] = os.getpriority(os.PRIO_PROCESS, pid)
            with open(f"/proc/{pid}/status", 'r') as f:
                for line in f:
                    if line.startswith('State:'):
                        state_char = line.split()[1]
                        state_map = {'R': 'running', 'S': 'sleeping', 'T': 'stopped', 'Z': 'zombie'}
                        result['state'] = state_map.get(state_char, state_char)
                        break
        except:
            pass
        return result


class AdaptiveController:
    """自适应控制器"""
    
    def __init__(self, controller: Optional[ProcessController] = None):
        self.controller = controller or ProcessController()
    
    def auto_respond(self, pid: int, threat_level: str, threat_type: str) -> ControlResult:
        if threat_level == "critical":
            return self.controller.freeze(pid)
        elif threat_level == "high":
            return self.controller.renice(pid, nice_value=19)
        elif threat_level == "medium":
            return self.controller.renice(pid, nice_value=10)
        else:
            return ControlResult(
                success=True, action=ControlAction.RENICE, pid=pid,
                message="低风险，仅记录", timestamp=datetime.now(),
            )


def renice_process(pid: int, nice_value: int = 19) -> ControlResult:
    return ProcessController().renice(pid, nice_value)


def freeze_process(pid: int) -> ControlResult:
    return ProcessController().freeze(pid)


def resume_process(pid: int) -> ControlResult:
    return ProcessController().resume(pid)

