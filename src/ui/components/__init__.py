"""
UI 组件模块

将 shared.py 中的代码分离到更小的模块中，提高可维护性。
"""

from .styles import DARK_THEME_CSS
from .config import CATEGORY_CONFIG, DSCP_CONFIG, get_dscp_info
from .inference import (
    get_inference_engine, 
    real_ai_predict, 
    is_using_real_ai
)
from .state import (
    init_shared_state,
    clear_all,
    generate_flow,
    import_demo_flows,
    read_real_xdp_stats,
    sync_real_data_to_session,
    FLOW_QUEUE_FILE,
    XDP_STATS_FILE,
)
from .sidebar import render_sidebar
from .feature_visualizer import (
    FlowFeatures,
    extract_features_from_flow,
    generate_feature_visualization_html,
    generate_attention_visualization_html,
)
from .flow_detail import (
    render_flow_detail,
    render_flow_query_with_detail,
    render_flow_basic_info,
    render_feature_visualization,
    render_flow_source_info,
)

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
    # Feature Visualizer
    'FlowFeatures',
    'extract_features_from_flow',
    'generate_feature_visualization_html',
    'generate_attention_visualization_html',
    # Flow Detail
    'render_flow_detail',
    'render_flow_query_with_detail',
    'render_flow_basic_info',
    'render_feature_visualization',
    'render_flow_source_info',
]
