"""
进程检查器 - 从 /proc 文件系统获取进程上下文

这是将"网络工具"变成"操作系统工具"的关键模块。
通过读取 /proc 文件系统，获取：
- 进程详细信息（命令行、可执行文件路径）
- 进程树关系（父进程链）
- 二进制文件校验（检测篡改）
- 容器识别（Docker/K8s）
- 用户归属
- CPU/IO 状态（v2 新增）
"""

import os
import hashlib
import pwd
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path


@dataclass
class ProcessResourceStats:
    """进程资源使用统计"""
    # CPU 统计
    cpu_user: float = 0.0  # 用户态 CPU 时间 (秒)
    cpu_system: float = 0.0  # 内核态 CPU 时间 (秒)
    cpu_percent: float = 0.0  # CPU 使用率 (%)
    cpu_affinity: List[int] = field(default_factory=list)  # CPU 亲和性
    
    # 内存统计
    mem_rss: int = 0  # 常驻内存 (KB)
    mem_vms: int = 0  # 虚拟内存 (KB)
    mem_shared: int = 0  # 共享内存 (KB)
    mem_percent: float = 0.0  # 内存使用率 (%)
    
    # IO 统计
    io_read_bytes: int = 0  # 读取字节数
    io_write_bytes: int = 0  # 写入字节数
    io_read_ops: int = 0  # 读操作次数
    io_write_ops: int = 0  # 写操作次数
    io_read_rate: float = 0.0  # 读取速率 (B/s)
    io_write_rate: float = 0.0  # 写入速率 (B/s)
    
    # 调度统计
    voluntary_ctxt_switches: int = 0  # 主动上下文切换
    nonvoluntary_ctxt_switches: int = 0  # 被动上下文切换
    
    # 状态
    state: str = "?"  # 进程状态 (R/S/D/Z/T/W/X)
    state_desc: str = "未知"  # 状态描述
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'cpu_user': self.cpu_user,
            'cpu_system': self.cpu_system,
            'cpu_percent': self.cpu_percent,
            'cpu_affinity': self.cpu_affinity,
            'mem_rss_kb': self.mem_rss,
            'mem_vms_kb': self.mem_vms,
            'mem_percent': self.mem_percent,
            'io_read_bytes': self.io_read_bytes,
            'io_write_bytes': self.io_write_bytes,
            'io_read_rate': self.io_read_rate,
            'io_write_rate': self.io_write_rate,
            'voluntary_ctxt_switches': self.voluntary_ctxt_switches,
            'nonvoluntary_ctxt_switches': self.nonvoluntary_ctxt_switches,
            'state': self.state,
            'state_desc': self.state_desc,
        }


@dataclass
class ProcessContext:
    """进程上下文信息"""
    # 必需字段
    pid: int
    comm: str
    cmdline: str
    exe_path: str
    exe_hash: str
    exe_exists: bool
    ppid: int
    parent_comm: str
    uid: int
    gid: int
    username: str
    # 可选字段
    process_chain: List[str] = field(default_factory=list)
    nice: int = 0
    threads: int = 1
    cgroup: str = ""
    is_container: bool = False
    container_type: str = ""
    container_id: Optional[str] = None
    open_ports: List[int] = field(default_factory=list)
    risk_indicators: List[str] = field(default_factory=list)
    # v2 新增：资源统计
    resource_stats: Optional[ProcessResourceStats] = None
    
    def to_dict(self) -> Dict[str, Any]:
        result = {
            'pid': self.pid,
            'comm': self.comm,
            'cmdline': self.cmdline,
            'exe_path': self.exe_path,
            'ppid': self.ppid,
            'parent_comm': self.parent_comm,
            'username': self.username,
            'is_container': self.is_container,
            'risk_indicators': self.risk_indicators,
            'nice': self.nice,
            'threads': self.threads,
        }
        if self.resource_stats:
            result['resource_stats'] = self.resource_stats.to_dict()
        return result
    
    def get_risk_level(self) -> str:
        if len(self.risk_indicators) >= 3:
            return "high"
        elif len(self.risk_indicators) >= 1:
            return "medium"
        return "low"
    
    def format_display(self) -> str:
        lines = [
            f"┌─────────────────────────────────────────────────────────┐",
            f"│ 🕵️ 进程上下文 (PID: {self.pid}){' ' * (35 - len(str(self.pid)))}│",
            f"├─────────────────────────────────────────────────────────┤",
            f"│ 进程名:     {self.comm:<44}│",
            f"│ 命令行:     {self.cmdline[:44]:<44}│",
            f"│ 可执行文件: {self.exe_path[:44]:<44}│",
            f"│ 文件哈希:   {self.exe_hash:<44}│",
            f"│ 父进程:     {self.parent_comm} (PID: {self.ppid}){' ' * (30 - len(self.parent_comm) - len(str(self.ppid)))}│",
            f"│ 运行用户:   {self.username} (UID: {self.uid}){' ' * (32 - len(self.username) - len(str(self.uid)))}│",
            f"│ Nice 值:    {self.nice:<44}│",
            f"└─────────────────────────────────────────────────────────┘",
        ]
        return "\n".join(lines)


class ProcessInspector:
    """进程检查器"""
    
    SUSPICIOUS_PATHS = ['/tmp/', '/dev/shm/', '/var/tmp/', '/.hidden', '/root/.']
    SUSPICIOUS_NAMES = ['miner', 'xmrig', 'nc', 'ncat', 'netcat', 'socat']
    
    # 进程状态映射
    STATE_MAP = {
        'R': ('运行中', 'running'),
        'S': ('睡眠', 'sleeping'),
        'D': ('不可中断睡眠', 'disk_sleep'),
        'Z': ('僵尸', 'zombie'),
        'T': ('已停止', 'stopped'),
        't': ('跟踪中', 'tracing'),
        'W': ('换页中', 'paging'),
        'X': ('已死亡', 'dead'),
        'x': ('已死亡', 'dead'),
        'K': ('唤醒中', 'wakekill'),
        'P': ('已停放', 'parked'),
        'I': ('空闲', 'idle'),
    }
    
    def __init__(self, max_chain_depth: int = 5, collect_resources: bool = True):
        self.max_chain_depth = max_chain_depth
        self.collect_resources = collect_resources
        self._prev_cpu_times: Dict[int, Tuple[float, float, float]] = {}  # pid -> (user, system, timestamp)
        self._prev_io_stats: Dict[int, Tuple[int, int, float]] = {}  # pid -> (read_bytes, write_bytes, timestamp)
    
    def inspect(self, pid: int) -> Optional[ProcessContext]:
        proc_path = Path(f"/proc/{pid}")
        if not proc_path.exists():
            return None
        
        try:
            comm = self._read_file(proc_path / "comm").strip()
            cmdline = self._read_file(proc_path / "cmdline").replace('\x00', ' ').strip() or f"[{comm}]"
            exe_path, exe_exists = self._get_exe_path(pid)
            exe_hash = self._compute_hash(exe_path) if exe_exists else "N/A"
            status = self._parse_status(proc_path / "status")
            ppid = status.get('PPid', 0)
            uid = status.get('Uid', 0)
            gid = status.get('Gid', 0)
            threads = status.get('Threads', 1)
            parent_comm = self._get_comm(ppid)
            process_chain = self._get_process_chain(ppid)
            username = self._get_username(uid)
            nice = self._get_nice(pid)
            cgroup = self._read_file(proc_path / "cgroup").strip()
            is_container, container_type, container_id = self._detect_container(cgroup)
            risk_indicators = self._assess_risk(comm, cmdline, exe_path, exe_exists, uid, process_chain, is_container)
            
            # v2 新增：收集资源统计
            resource_stats = None
            if self.collect_resources:
                resource_stats = self._collect_resource_stats(pid, proc_path, status)
            
            return ProcessContext(
                pid=pid, comm=comm, cmdline=cmdline, exe_path=exe_path,
                exe_hash=exe_hash, exe_exists=exe_exists, ppid=ppid,
                parent_comm=parent_comm, uid=uid, gid=gid, username=username,
                process_chain=process_chain, nice=nice, threads=threads,
                cgroup=cgroup, is_container=is_container,
                container_type=container_type, container_id=container_id,
                risk_indicators=risk_indicators,
                resource_stats=resource_stats,
            )
        except Exception:
            return None
    
    def _collect_resource_stats(self, pid: int, proc_path: Path, status: Dict) -> ProcessResourceStats:
        """收集进程资源使用统计"""
        stats = ProcessResourceStats()
        
        try:
            # 1. 解析 /proc/[pid]/stat 获取 CPU 时间和状态
            stat_content = self._read_file(proc_path / "stat")
            if stat_content:
                stat_parts = stat_content.split()
                if len(stat_parts) > 20:
                    # 状态
                    stats.state = stat_parts[2]
                    state_info = self.STATE_MAP.get(stats.state, ('未知', 'unknown'))
                    stats.state_desc = state_info[0]
                    
                    # CPU 时间 (以 clock ticks 为单位，通常 100 ticks/秒)
                    try:
                        clk_tck = os.sysconf(os.sysconf_names['SC_CLK_TCK'])
                    except (ValueError, KeyError):
                        clk_tck = 100
                    
                    utime = int(stat_parts[13]) / clk_tck  # 用户态时间
                    stime = int(stat_parts[14]) / clk_tck  # 内核态时间
                    stats.cpu_user = utime
                    stats.cpu_system = stime
                    
                    # 计算 CPU 使用率
                    current_time = time.time()
                    if pid in self._prev_cpu_times:
                        prev_utime, prev_stime, prev_time = self._prev_cpu_times[pid]
                        time_delta = current_time - prev_time
                        if time_delta > 0:
                            cpu_delta = (utime - prev_utime) + (stime - prev_stime)
                            stats.cpu_percent = (cpu_delta / time_delta) * 100
                    
                    self._prev_cpu_times[pid] = (utime, stime, current_time)
            
            # 2. 解析 /proc/[pid]/statm 获取内存信息
            statm_content = self._read_file(proc_path / "statm")
            if statm_content:
                statm_parts = statm_content.split()
                if len(statm_parts) >= 3:
                    page_size = os.sysconf(os.sysconf_names.get('SC_PAGE_SIZE', 'SC_PAGESIZE'))
                    stats.mem_vms = int(statm_parts[0]) * page_size // 1024  # KB
                    stats.mem_rss = int(statm_parts[1]) * page_size // 1024  # KB
                    stats.mem_shared = int(statm_parts[2]) * page_size // 1024  # KB
                    
                    # 计算内存使用率
                    try:
                        with open('/proc/meminfo', 'r') as f:
                            for line in f:
                                if line.startswith('MemTotal:'):
                                    total_mem = int(line.split()[1])  # KB
                                    stats.mem_percent = (stats.mem_rss / total_mem) * 100
                                    break
                    except:
                        pass
            
            # 3. 解析 /proc/[pid]/io 获取 IO 统计
            io_content = self._read_file(proc_path / "io")
            if io_content:
                for line in io_content.split('\n'):
                    if ':' in line:
                        key, value = line.split(':', 1)
                        key = key.strip()
                        try:
                            value = int(value.strip())
                            if key == 'read_bytes':
                                stats.io_read_bytes = value
                            elif key == 'write_bytes':
                                stats.io_write_bytes = value
                            elif key == 'syscr':
                                stats.io_read_ops = value
                            elif key == 'syscw':
                                stats.io_write_ops = value
                        except ValueError:
                            pass
                
                # 计算 IO 速率
                current_time = time.time()
                if pid in self._prev_io_stats:
                    prev_read, prev_write, prev_time = self._prev_io_stats[pid]
                    time_delta = current_time - prev_time
                    if time_delta > 0:
                        stats.io_read_rate = (stats.io_read_bytes - prev_read) / time_delta
                        stats.io_write_rate = (stats.io_write_bytes - prev_write) / time_delta
                
                self._prev_io_stats[pid] = (stats.io_read_bytes, stats.io_write_bytes, current_time)
            
            # 4. 从 status 获取上下文切换
            stats.voluntary_ctxt_switches = status.get('voluntary_ctxt_switches', 0)
            stats.nonvoluntary_ctxt_switches = status.get('nonvoluntary_ctxt_switches', 0)
            
            # 5. 获取 CPU 亲和性
            try:
                affinity = os.sched_getaffinity(pid)
                stats.cpu_affinity = list(affinity)
            except (OSError, AttributeError):
                pass
        
        except Exception:
            pass
        
        return stats
    
    def _read_file(self, path: Path) -> str:
        try:
            with open(path, 'r', errors='replace') as f:
                return f.read()
        except:
            return ""
    
    def _get_exe_path(self, pid: int) -> tuple:
        try:
            exe_path = os.readlink(f"/proc/{pid}/exe")
            return exe_path, os.path.exists(exe_path)
        except:
            return "N/A", False
    
    def _compute_hash(self, path: str) -> str:
        try:
            with open(path, 'rb') as f:
                return hashlib.sha256(f.read(1024*1024)).hexdigest()[:16]
        except:
            return "N/A"
    
    def _parse_status(self, path: Path) -> Dict[str, int]:
        result = {}
        try:
            for line in self._read_file(path).split('\n'):
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip().split()[0] if value.strip() else '0'
                    # 扩展解析字段
                    if key in ('PPid', 'Uid', 'Gid', 'Threads', 
                               'voluntary_ctxt_switches', 'nonvoluntary_ctxt_switches'):
                        try:
                            result[key] = int(value)
                        except:
                            pass
        except:
            pass
        return result
    
    def _get_comm(self, pid: int) -> str:
        try:
            with open(f"/proc/{pid}/comm", 'r') as f:
                return f.read().strip()
        except:
            return "unknown"
    
    def _get_process_chain(self, start_ppid: int) -> List[str]:
        chain = []
        current_pid = start_ppid
        for _ in range(self.max_chain_depth):
            if current_pid <= 1:
                break
            comm = self._get_comm(current_pid)
            chain.append(f"{comm}({current_pid})")
            try:
                status = self._parse_status(Path(f"/proc/{current_pid}/status"))
                current_pid = status.get('PPid', 0)
            except:
                break
        return chain
    
    def _get_username(self, uid: int) -> str:
        try:
            return pwd.getpwuid(uid).pw_name
        except:
            return str(uid)
    
    def _get_nice(self, pid: int) -> int:
        try:
            return os.getpriority(os.PRIO_PROCESS, pid)
        except:
            return 0
    
    def _detect_container(self, cgroup: str) -> tuple:
        if not cgroup:
            return False, "", None
        cgroup_lower = cgroup.lower()
        if 'docker' in cgroup_lower:
            return True, "docker", self._extract_container_id(cgroup, 'docker')
        if 'kubepods' in cgroup_lower:
            return True, "kubernetes", None
        if 'lxc' in cgroup_lower:
            return True, "lxc", None
        return False, "", None
    
    def _extract_container_id(self, cgroup: str, container_type: str) -> Optional[str]:
        for line in cgroup.split('\n'):
            if container_type in line.lower():
                for part in line.split('/'):
                    if len(part) == 64 and part.isalnum():
                        return part[:12]
        return None
    
    def _assess_risk(self, comm, cmdline, exe_path, exe_exists, uid, process_chain, is_container) -> List[str]:
        indicators = []
        if not exe_exists and exe_path != "N/A":
            indicators.append("可执行文件已被删除")
        for path in self.SUSPICIOUS_PATHS:
            if path in exe_path.lower() or path in cmdline.lower():
                indicators.append(f"可疑路径: {path}")
                break
        for name in self.SUSPICIOUS_NAMES:
            if name in comm.lower():
                indicators.append(f"可疑进程名: {name}")
                break
        if uid == 0 and not exe_path.startswith(('/usr/', '/bin/', '/sbin/')):
            indicators.append("非系统程序以 root 运行")
        return indicators


def inspect_process(pid: int, collect_resources: bool = True) -> Optional[ProcessContext]:
    """
    检查进程上下文
    
    Args:
        pid: 进程 ID
        collect_resources: 是否收集 CPU/IO 资源统计
    
    Returns:
        ProcessContext 对象或 None
    """
    return ProcessInspector(collect_resources=collect_resources).inspect(pid)


def get_process_display(pid: int) -> str:
    ctx = inspect_process(pid)
    return ctx.format_display() if ctx else f"进程 {pid} 不存在"


def format_resource_stats_html(stats: ProcessResourceStats) -> str:
    """
    生成资源统计的 HTML 展示
    
    Args:
        stats: ProcessResourceStats 对象
    
    Returns:
        HTML 字符串
    """
    if stats is None:
        return '<div style="color: #94a3b8;">无资源数据</div>'
    
    # 状态颜色映射
    state_colors = {
        'R': '#10b981',  # 运行中 - 绿色
        'S': '#3b82f6',  # 睡眠 - 蓝色
        'D': '#f59e0b',  # 不可中断 - 橙色
        'Z': '#ef4444',  # 僵尸 - 红色
        'T': '#64748b',  # 停止 - 灰色
    }
    state_color = state_colors.get(stats.state, '#64748b')
    
    # CPU 使用率颜色
    cpu_color = '#10b981' if stats.cpu_percent < 50 else ('#f59e0b' if stats.cpu_percent < 80 else '#ef4444')
    
    # 内存使用率颜色
    mem_color = '#10b981' if stats.mem_percent < 50 else ('#f59e0b' if stats.mem_percent < 80 else '#ef4444')
    
    # IO 速率格式化
    def format_bytes_rate(rate: float) -> str:
        if rate < 1024:
            return f"{rate:.0f} B/s"
        elif rate < 1024 * 1024:
            return f"{rate/1024:.1f} KB/s"
        else:
            return f"{rate/1024/1024:.1f} MB/s"
    
    # CPU 亲和性显示
    cpu_affinity_str = ','.join(str(c) for c in stats.cpu_affinity[:4])
    if len(stats.cpu_affinity) > 4:
        cpu_affinity_str += f"...({len(stats.cpu_affinity)})"
    
    html = f'''
    <div style="background: linear-gradient(145deg, #fefce8, #fef9c3); border: 1px solid #facc15; border-radius: 12px; padding: 1rem; margin-top: 1rem;">
        <div style="font-size: 0.9rem; font-weight: 700; color: #854d0e; margin-bottom: 0.8rem; display: flex; align-items: center; gap: 0.5rem;">
            <span style="font-size: 1.2rem;">⚙️</span> OS 进程资源监控
            <span style="background: {state_color}; color: white; padding: 2px 8px; border-radius: 10px; font-size: 0.7rem; font-weight: 500;">
                {stats.state} {stats.state_desc}
            </span>
        </div>
        
        <!-- 资源指标网格 -->
        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem; margin-bottom: 0.8rem;">
            <!-- CPU 使用率 -->
            <div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #fef08a;">
                <div style="font-size: 0.65rem; color: #64748b;">CPU 使用率</div>
                <div style="font-size: 1rem; font-weight: 700; color: {cpu_color};">{stats.cpu_percent:.1f}%</div>
                <div style="height: 4px; background: #e2e8f0; border-radius: 2px; margin-top: 0.3rem; overflow: hidden;">
                    <div style="width: {min(100, stats.cpu_percent):.0f}%; height: 100%; background: {cpu_color};"></div>
                </div>
            </div>
            
            <!-- 内存使用 -->
            <div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #fef08a;">
                <div style="font-size: 0.65rem; color: #64748b;">内存 (RSS)</div>
                <div style="font-size: 1rem; font-weight: 700; color: {mem_color};">{stats.mem_rss/1024:.1f}MB</div>
                <div style="font-size: 0.6rem; color: #94a3b8;">{stats.mem_percent:.1f}%</div>
            </div>
            
            <!-- IO 读取 -->
            <div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #fef08a;">
                <div style="font-size: 0.65rem; color: #64748b;">IO 读取</div>
                <div style="font-size: 0.9rem; font-weight: 700; color: #3b82f6;">{format_bytes_rate(stats.io_read_rate)}</div>
                <div style="font-size: 0.6rem; color: #94a3b8;">{stats.io_read_bytes/1024/1024:.1f}MB total</div>
            </div>
            
            <!-- IO 写入 -->
            <div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #fef08a;">
                <div style="font-size: 0.65rem; color: #64748b;">IO 写入</div>
                <div style="font-size: 0.9rem; font-weight: 700; color: #ec4899;">{format_bytes_rate(stats.io_write_rate)}</div>
                <div style="font-size: 0.6rem; color: #94a3b8;">{stats.io_write_bytes/1024/1024:.1f}MB total</div>
            </div>
        </div>
        
        <!-- 详细信息 -->
        <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.5rem;">
            <div style="background: white; border-radius: 8px; padding: 0.5rem; border: 1px solid #fef08a;">
                <div style="font-size: 0.7rem; color: #64748b; margin-bottom: 0.2rem;">⏱️ CPU 时间</div>
                <div style="font-size: 0.8rem; color: #334155;">
                    用户态: <b>{stats.cpu_user:.2f}s</b> | 内核态: <b>{stats.cpu_system:.2f}s</b>
                </div>
            </div>
            <div style="background: white; border-radius: 8px; padding: 0.5rem; border: 1px solid #fef08a;">
                <div style="font-size: 0.7rem; color: #64748b; margin-bottom: 0.2rem;">🔄 上下文切换</div>
                <div style="font-size: 0.8rem; color: #334155;">
                    主动: <b>{stats.voluntary_ctxt_switches}</b> | 被动: <b>{stats.nonvoluntary_ctxt_switches}</b>
                </div>
            </div>
        </div>
        
        <!-- CPU 亲和性 -->
        <div style="margin-top: 0.5rem; font-size: 0.7rem; color: #64748b;">
            CPU 亲和性: <span style="color: #334155; font-weight: 500;">[{cpu_affinity_str if cpu_affinity_str else 'N/A'}]</span>
        </div>
    </div>
    '''
    
    return html


def generate_process_context_html(ctx: ProcessContext) -> str:
    """
    生成完整的进程上下文 HTML 展示
    
    Args:
        ctx: ProcessContext 对象
    
    Returns:
        HTML 字符串
    """
    if ctx is None:
        return '<div style="color: #94a3b8; text-align: center; padding: 1rem;">进程不存在或无法访问</div>'
    
    # 风险等级颜色
    risk_level = ctx.get_risk_level()
    risk_colors = {
        'low': ('#10b981', '低风险'),
        'medium': ('#f59e0b', '中风险'),
        'high': ('#ef4444', '高风险'),
    }
    risk_color, risk_text = risk_colors.get(risk_level, ('#64748b', '未知'))
    
    # 容器标识
    container_badge = ''
    if ctx.is_container:
        container_badge = f'''
        <span style="background: #8b5cf6; color: white; padding: 2px 8px; border-radius: 10px; font-size: 0.7rem; font-weight: 500; margin-left: 0.5rem;">
            🐳 {ctx.container_type.upper()} {ctx.container_id or ''}
        </span>
        '''
    
    # 进程链
    process_chain_html = ''
    if ctx.process_chain:
        chain_items = ' → '.join(ctx.process_chain[:5])
        process_chain_html = f'''
        <div style="font-size: 0.75rem; color: #64748b; margin-top: 0.3rem;">
            进程链: init → {chain_items} → <b>{ctx.comm}</b>
        </div>
        '''
    
    # 风险指标
    risk_indicators_html = ''
    if ctx.risk_indicators:
        indicators = ''.join(f'<span style="background: #fef2f2; color: #dc2626; padding: 2px 6px; border-radius: 4px; font-size: 0.7rem; margin-right: 4px;">⚠️ {ind}</span>' for ind in ctx.risk_indicators)
        risk_indicators_html = f'''
        <div style="margin-top: 0.5rem;">
            {indicators}
        </div>
        '''
    
    html = f'''
    <div style="background: linear-gradient(145deg, #f0fdf4, #dcfce7); border: 1px solid #4ade80; border-radius: 12px; padding: 1rem; margin-top: 1rem;">
        <div style="font-size: 0.9rem; font-weight: 700; color: #166534; margin-bottom: 0.8rem; display: flex; align-items: center; gap: 0.5rem;">
            <span style="font-size: 1.2rem;">🖥️</span> OS 进程上下文
            <span style="background: {risk_color}; color: white; padding: 2px 8px; border-radius: 10px; font-size: 0.7rem; font-weight: 500;">
                {risk_text}
            </span>
            {container_badge}
        </div>
        
        <!-- 基本信息网格 -->
        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem; margin-bottom: 0.8rem;">
            <div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #bbf7d0;">
                <div style="font-size: 0.65rem; color: #64748b;">PID</div>
                <div style="font-size: 1rem; font-weight: 700; color: #166534;">{ctx.pid}</div>
            </div>
            <div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #bbf7d0;">
                <div style="font-size: 0.65rem; color: #64748b;">进程名</div>
                <div style="font-size: 0.9rem; font-weight: 700; color: #334155;">{ctx.comm[:12]}</div>
            </div>
            <div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #bbf7d0;">
                <div style="font-size: 0.65rem; color: #64748b;">用户</div>
                <div style="font-size: 0.9rem; font-weight: 700; color: #3b82f6;">{ctx.username}</div>
            </div>
            <div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #bbf7d0;">
                <div style="font-size: 0.65rem; color: #64748b;">线程数</div>
                <div style="font-size: 1rem; font-weight: 700; color: #8b5cf6;">{ctx.threads}</div>
            </div>
        </div>
        
        <!-- 详细信息 -->
        <div style="background: white; border-radius: 8px; padding: 0.6rem; border: 1px solid #bbf7d0; margin-bottom: 0.5rem;">
            <div style="font-size: 0.7rem; color: #64748b;">命令行</div>
            <div style="font-size: 0.8rem; color: #334155; font-family: monospace; word-break: break-all;">{ctx.cmdline[:100]}{'...' if len(ctx.cmdline) > 100 else ''}</div>
        </div>
        
        <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.5rem;">
            <div style="background: white; border-radius: 8px; padding: 0.5rem; border: 1px solid #bbf7d0;">
                <div style="font-size: 0.7rem; color: #64748b;">可执行文件</div>
                <div style="font-size: 0.75rem; color: #334155; font-family: monospace;">{ctx.exe_path[:40]}{'...' if len(ctx.exe_path) > 40 else ''}</div>
                <div style="font-size: 0.65rem; color: #94a3b8;">SHA256: {ctx.exe_hash}</div>
            </div>
            <div style="background: white; border-radius: 8px; padding: 0.5rem; border: 1px solid #bbf7d0;">
                <div style="font-size: 0.7rem; color: #64748b;">父进程</div>
                <div style="font-size: 0.8rem; color: #334155;"><b>{ctx.parent_comm}</b> (PID: {ctx.ppid})</div>
                <div style="font-size: 0.65rem; color: #94a3b8;">Nice: {ctx.nice}</div>
            </div>
        </div>
        
        {process_chain_html}
        {risk_indicators_html}
    </div>
    '''
    
    return html

