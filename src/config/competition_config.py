"""
竞赛配置文件

定义了 10 类粗化方案，将 CESNET-QUIC22 的 105 个细分类别
映射到更直观的 10 个大类，适用于竞赛演示。

类别设计原则：
1. 符合实际网络管理场景
2. 每个类别有明确的业务含义
3. 便于评委理解和演示讲解
"""

from typing import Dict, List, Optional
from dataclasses import dataclass, field


# ============================================================
# 10 类粗化方案
# ============================================================

# 粗化类别定义
COARSE_CATEGORIES = [
    "Video & Music",       # 0: 视频/音频流媒体
    "Messaging",           # 1: 即时通讯
    "Social Media",        # 2: 社交媒体浏览
    "Web & Search",        # 3: 搜索和通用 Web
    "Productivity",        # 4: 办公生产力
    "Gaming",              # 5: 游戏
    "Advertising",         # 6: 广告追踪
    "Security & DNS",      # 7: 安全服务/DNS
    "E-commerce",          # 8: 电商/支付
    "Other",               # 9: 其他/背景流量
]

# 类别 emoji 映射（用于 UI 显示）
CATEGORY_EMOJI = {
    "Video & Music": "🎬",
    "Messaging": "💬",
    "Social Media": "📱",
    "Web & Search": "🔍",
    "Productivity": "📧",
    "Gaming": "🎮",
    "Advertising": "📢",
    "Security & DNS": "🔒",
    "E-commerce": "🛒",
    "Other": "🌐",
}

# 类别描述（用于 AI 解释）
CATEGORY_DESCRIPTION = {
    "Video & Music": "视频流媒体和音乐服务，如 YouTube、Spotify 等，特点是大流量、突发性传输",
    "Messaging": "即时通讯应用，如 WhatsApp、Discord 等，特点是小包、低延迟、双向通信",
    "Social Media": "社交媒体浏览，如 Facebook、Instagram 等，特点是图片/视频混合流量",
    "Web & Search": "搜索引擎和通用网页浏览，特点是请求-响应模式，HTML/JS 资源加载",
    "Productivity": "办公和生产力工具，如 Google Docs、Outlook 等，特点是文档同步和协作",
    "Gaming": "在线游戏，特点是低延迟、周期性小包通信",
    "Advertising": "广告和用户追踪服务，特点是频繁的短连接、小数据量",
    "Security & DNS": "DNS 查询和安全服务，特点是加密 DNS (DoH) 和安全检查",
    "E-commerce": "电商和支付服务，特点是 HTTPS 事务性通信",
    "Other": "其他服务和背景流量，包括 CDN、未知服务等",
}

# 原始类别到粗化类别的映射
FINE_TO_COARSE_MAPPING: Dict[str, str] = {
    # ========== Video & Music ==========
    "youtube": "Video & Music",
    "spotify": "Video & Music",
    "playradio": "Video & Music",
    "shazam": "Video & Music",
    
    # ========== Messaging ==========
    "discord": "Messaging",
    "whatsapp": "Messaging",
    "facebook-messenger": "Messaging",
    "signal-cdn": "Messaging",
    "google-hangouts": "Messaging",
    "tawkto": "Messaging",
    
    # ========== Social Media ==========
    "facebook-web": "Social Media",
    "facebook-graph": "Social Media",
    "facebook-media": "Social Media",
    "facebook-connect": "Social Media",
    "facebook-gamesgraph": "Social Media",
    "facebook-rupload": "Social Media",
    "instagram": "Social Media",
    "snapchat": "Social Media",
    "tiktok": "Social Media",
    "4chan": "Social Media",
    "dcard": "Social Media",
    "blogger": "Social Media",
    "medium": "Social Media",
    "forum24": "Social Media",
    
    # ========== Web & Search ==========
    "google-www": "Web & Search",
    "google-services": "Web & Search",
    "google-gstatic": "Web & Search",
    "google-fonts": "Web & Search",
    "google-authentication": "Web & Search",
    "google-autofill": "Web & Search",
    "google-usercontent": "Web & Search",
    "google-recaptcha": "Web & Search",
    "hcaptcha": "Web & Search",
    "google-conncheck": "Web & Search",
    "sme-sk": "Web & Search",
    
    # ========== Productivity ==========
    "google-docs": "Productivity",
    "google-drive": "Productivity",
    "google-calendar": "Productivity",
    "google-photos": "Productivity",
    "google-colab": "Productivity",
    "google-scholar": "Productivity",
    "google-translate": "Productivity",
    "gmail": "Productivity",
    "microsoft-outlook": "Productivity",
    "microsoft-substrate": "Productivity",
    "overleaf-cdn": "Productivity",
    "overleaf-compile": "Productivity",
    "mentimeter": "Productivity",
    "toggl": "Productivity",
    "kaggle": "Productivity",
    
    # ========== Gaming ==========
    "chess-com": "Gaming",
    "csgo-market": "Gaming",
    "unitygames": "Gaming",
    "gamedock": "Gaming",
    "blitz-gg": "Gaming",
    "easybrain": "Gaming",
    
    # ========== Advertising ==========
    "google-ads": "Advertising",
    "google-imasdk": "Advertising",
    "connectad": "Advertising",
    "openx": "Advertising",
    "onesignal": "Advertising",
    "cedexis": "Advertising",
    "hubspot": "Advertising",
    "joinhoney": "Advertising",
    "usercentrics": "Advertising",
    "tinypass": "Advertising",
    "adavoid": "Advertising",
    
    # ========== Security & DNS ==========
    "dns-doh": "Security & DNS",
    "google-safebrowsing": "Security & DNS",
    "apple-privaterelay": "Security & DNS",
    "bitdefender-nimbus": "Security & DNS",
    "chrome-remotedesktop": "Security & DNS",
    
    # ========== E-commerce ==========
    "alza-identity": "E-commerce",
    "alza-webapi": "E-commerce",
    "alza-www": "E-commerce",
    "rohlik": "E-commerce",
    "etoro": "E-commerce",
    "revolut": "E-commerce",
    "uber": "E-commerce",
    "kiwi-com": "E-commerce",
    "google-pay": "E-commerce",
    "drmax": "E-commerce",
    "dm-de": "E-commerce",
    "goout": "E-commerce",
    "ebay-kleinanzeigen": "E-commerce",
    
    # ========== Other ==========
    "google-play": "Other",  # 应用商店，归类到其他
    "cloudflare-cdnjs": "Other",
    "jsdelivr": "Other",
    "fontawesome": "Other",
    "firebase-crashlytics": "Other",
    "fitbit": "Other",
    "garmin": "Other",
    "flightradar24": "Other",
    "livescore": "Other",
    "doi-org": "Other",
    "ncbi-gov": "Other",
    "mdpi": "Other",
    "endnote-click": "Other",
    "bitly": "Other",
    "pocasidata-cz": "Other",
    "spanbang": "Other",
    "xhamster": "Other",
    
    # 背景流量
    "default-background": "Other",
    "facebook-background": "Other",
    "google-background": "Other",
}


def get_coarse_label(fine_label: str) -> str:
    """
    将细分类别转换为粗化类别
    
    Args:
        fine_label: 原始细分类别名称
        
    Returns:
        粗化类别名称
    """
    return FINE_TO_COARSE_MAPPING.get(fine_label, "Other")


def get_coarse_label_id(fine_label: str) -> int:
    """
    将细分类别转换为粗化类别 ID
    
    Args:
        fine_label: 原始细分类别名称
        
    Returns:
        粗化类别 ID (0-9)
    """
    coarse = get_coarse_label(fine_label)
    return COARSE_CATEGORIES.index(coarse)


def get_category_display(category: str) -> str:
    """
    获取带 emoji 的类别显示名称
    
    Args:
        category: 类别名称
        
    Returns:
        带 emoji 的显示名称
    """
    emoji = CATEGORY_EMOJI.get(category, "🌐")
    return f"{emoji} {category}"


def get_all_fine_labels_for_coarse(coarse_category: str) -> List[str]:
    """
    获取某个粗化类别包含的所有细分类别
    
    Args:
        coarse_category: 粗化类别名称
        
    Returns:
        细分类别列表
    """
    return [
        fine for fine, coarse in FINE_TO_COARSE_MAPPING.items()
        if coarse == coarse_category
    ]


# ============================================================
# 竞赛模型配置
# ============================================================

@dataclass
class CompetitionModelConfig:
    """竞赛用轻量模型配置"""
    
    # 模型架构（轻量化）
    d_model: int = 128          # 隐藏维度（从 256 降到 128）
    n_layers: int = 4           # Mamba 层数（从 6 降到 4）
    seq_len: int = 30           # 序列长度（CESNET PPI 最多 30 包）
    
    # 类别数
    n_classes: int = 10         # 粗化后的 10 类
    
    # LoRA 配置
    lora_r: int = 8             # LoRA 秩
    lora_alpha: float = 16.0    # LoRA 缩放
    
    # 推理配置
    batch_size: int = 32
    device: str = "cpu"         # OpenEuler 上默认 CPU
    
    # 漂移检测阈值
    drift_threshold: float = 0.05    # 5% 异常触发告警
    confidence_threshold: float = 0.7  # 70% 以下置信度视为可疑


@dataclass  
class CompetitionDemoConfig:
    """竞赛演示配置"""
    
    # UI 配置
    refresh_interval: float = 2.0     # UI 刷新间隔（秒）
    max_flows_display: int = 50       # 最大显示流数量
    
    # 告警配置
    anomaly_threshold: float = 0.6    # 异常分数阈值
    alert_cooldown: float = 5.0       # 告警冷却时间（秒）
    
    # AI 助手
    use_local_llm: bool = False       # 默认使用模拟模式
    llm_model_path: str = ""          # 本地 LLM 路径
    
    # 演示场景
    demo_scenarios: List[str] = field(default_factory=lambda: [
        "normal_browsing",      # 正常网页浏览
        "video_streaming",      # 视频流媒体
        "suspicious_transfer",  # 可疑数据传输
        "gaming_session",       # 游戏会话
    ])


# ============================================================
# 统计信息
# ============================================================

def print_category_statistics():
    """打印类别统计信息"""
    print("\n" + "=" * 60)
    print("CESNET-QUIC22 粗化类别统计")
    print("=" * 60)
    
    for category in COARSE_CATEGORIES:
        fine_labels = get_all_fine_labels_for_coarse(category)
        emoji = CATEGORY_EMOJI.get(category, "🌐")
        print(f"\n{emoji} {category} ({len(fine_labels)} 个细分类别)")
        print(f"   包含: {', '.join(fine_labels[:5])}", end="")
        if len(fine_labels) > 5:
            print(f" ... 等 {len(fine_labels)} 个")
        else:
            print()
    
    print("\n" + "=" * 60)
    print(f"总计: {len(COARSE_CATEGORIES)} 个粗化类别")
    print(f"覆盖: {len(FINE_TO_COARSE_MAPPING)} 个细分类别")
    print("=" * 60)


if __name__ == "__main__":
    print_category_statistics()

