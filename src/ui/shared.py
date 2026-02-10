"""
共享模块 - 跨页面的状态、样式和工具函数

注意：此文件作为兼容层，实际代码已分离到 components/ 目录下。
新代码请直接使用 from ui.components import ... 导入。

目录结构：
    src/ui/
    ├── components/
    │   ├── __init__.py      # 统一导出
    │   ├── styles.py        # CSS 样式
    │   ├── config.py        # 类别和 DSCP 配置
    │   ├── inference.py     # AI 推理引擎
    │   ├── state.py         # Session State 管理
    │   └── sidebar.py       # 侧边栏组件
    ├── pages/               # 各页面
    └── shared.py            # 兼容层（此文件）
"""

# ============================================================
# 兼容层：从 components 重新导出所有内容
# ============================================================

from .components.styles import DARK_THEME_CSS
from .components.config import CATEGORY_CONFIG, DSCP_CONFIG, get_dscp_info
from .components.inference import (
    get_inference_engine,
    real_ai_predict,
    is_using_real_ai,
)
from .components.state import (
    init_shared_state,
    clear_all,
    generate_flow,
    import_demo_flows,
    read_real_xdp_stats,
    sync_real_data_to_session,
    FLOW_QUEUE_FILE,
    XDP_STATS_FILE,
)
from .components.sidebar import render_sidebar

# ============================================================
# 导出列表
# ============================================================

__all__ = [
    # Styles
    'DARK_THEME_CSS',
    # Config
    'CATEGORY_CONFIG',
    'DSCP_CONFIG',
    'get_dscp_info',
    # Inference
    'get_inference_engine',
    'real_ai_predict',
    'is_using_real_ai',
    # State
    'init_shared_state',
    'clear_all',
    'generate_flow',
    'import_demo_flows',
    'read_real_xdp_stats',
    'sync_real_data_to_session',
    'FLOW_QUEUE_FILE',
    'XDP_STATS_FILE',
    # Sidebar
    'render_sidebar',
]
