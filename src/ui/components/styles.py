"""
UI 样式定义

包含全局 CSS 样式，采用白色主题现代风格。
"""

DARK_THEME_CSS = """
<style>
    /* 导入 Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    /* 全局白色主题 */
    .stApp {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 50%, #e2e8f0 100%);
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* 隐藏默认元素 */
    #MainMenu, footer {visibility: hidden;}
    
    /* 全局文字颜色 */
    .stApp, .stApp p, .stApp span, .stApp div {
        color: #1e293b;
    }
    
    /* 标题样式 */
    .main-title {
        font-size: 3.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #0ea5e9 0%, #8b5cf6 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        padding: 1.2rem 0 0.8rem 0;
        letter-spacing: -0.02em;
        margin-bottom: 0.5rem;
    }
    
    /* 指标卡片 */
    .metric-card {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05), 0 1px 3px rgba(0, 0, 0, 0.08);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.1), 0 4px 12px rgba(0, 0, 0, 0.08);
        border-color: rgba(14, 165, 233, 0.4);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0ea5e9;
        letter-spacing: -0.02em;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #64748b;
        margin-top: 0.5rem;
        font-weight: 500;
    }
    
    /* CPU 核心卡片 */
    .cpu-card {
        background: rgba(255, 255, 255, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        min-height: 100px;
        transition: all 0.3s ease;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
    }
    .cpu-card:hover {
        border-color: #0ea5e9;
        box-shadow: 0 8px 25px rgba(14, 165, 233, 0.15);
    }
    
    /* 状态徽章 */
    .badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    .badge-gaming { background: linear-gradient(135deg, #f43f5e, #e11d48); color: white; }
    .badge-ad { background: linear-gradient(135deg, #f59e0b, #d97706); color: white; }
    .badge-malicious { background: linear-gradient(135deg, #ef4444, #dc2626); color: white; }
    .badge-video { background: linear-gradient(135deg, #10b981, #059669); color: white; }
    .badge-messaging { background: linear-gradient(135deg, #06b6d4, #0891b2); color: white; }
    
    /* 日志面板 */
    .log-panel {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem;
        font-family: 'JetBrains Mono', 'Fira Code', monospace;
        font-size: 0.8rem;
        max-height: 300px;
        overflow-y: auto;
    }
    
    /* 分隔线 */
    .divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(148, 163, 184, 0.3), transparent);
        margin: 1.5rem 0;
    }
    
    /* 实时指示器 */
    .live-indicator {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid rgba(148, 163, 184, 0.2);
        padding: 0.4rem 1rem;
        border-radius: 25px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #334155;
    }
    .live-dot {
        width: 10px;
        height: 10px;
        background: linear-gradient(135deg, #ef4444, #dc2626);
        border-radius: 50%;
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.6); }
        50% { opacity: 0.9; box-shadow: 0 0 0 8px rgba(239, 68, 68, 0); }
    }
    
    /* 侧边栏 */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff, #f8fafc);
        border-right: 1px solid rgba(148, 163, 184, 0.2);
    }
    
    /* 按钮样式 */
    .stButton > button {
        background: linear-gradient(135deg, #0ea5e9, #0284c7);
        border: none;
        color: white;
        font-weight: 600;
        padding: 0.5rem 1.5rem;
        border-radius: 10px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 2px 10px rgba(14, 165, 233, 0.3);
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #0284c7, #0369a1);
        box-shadow: 0 6px 20px rgba(14, 165, 233, 0.4);
        transform: translateY(-2px);
    }
    
    /* DataFrame 样式 */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 2px 15px rgba(0, 0, 0, 0.05);
    }
    
    /* Metric 组件样式 */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.9);
        padding: 1rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    [data-testid="stMetricValue"] {
        color: #0ea5e9 !important;
        font-weight: 700;
    }
</style>
"""

