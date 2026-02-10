"""
公共工具函数

包含项目中多处使用的通用工具类和函数。
"""

import logging
import time
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any


class AverageMeter:
    """计算并存储平均值和当前值"""
    
    def __init__(self, name: str = '', fmt: str = ':f'):
        self.name = name
        self.fmt = fmt
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0
    
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class Timer:
    """简单计时器"""
    
    def __init__(self, name: str = ''):
        self.name = name
        self.elapsed = 0
    
    def __enter__(self):
        self.start = time.time()
        return self
    
    def __exit__(self, *args):
        self.elapsed = time.time() - self.start
        if self.name:
            print(f"{self.name}: {self.elapsed:.2f}s")


def setup_logger(
    output_dir: Path,
    name: str = "adapt_quic",
    log_filename: Optional[str] = None,
) -> logging.Logger:
    """设置日志记录器"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if log_filename is None:
        log_filename = f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    fh = logging.FileHandler(output_dir / log_filename)
    ch = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def get_device(device: Optional[str] = None):
    """获取计算设备"""
    import torch
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def count_parameters(model) -> Dict[str, int]:
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable, 'frozen': total - trainable}


def format_number(n: int) -> str:
    """格式化大数字"""
    if n >= 1e9:
        return f"{n/1e9:.1f}B"
    elif n >= 1e6:
        return f"{n/1e6:.1f}M"
    elif n >= 1e3:
        return f"{n/1e3:.1f}K"
    return str(n)


def ensure_dir(path: Path) -> Path:
    """确保目录存在"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Dict[str, Any], path: Path):
    """保存 JSON"""
    import json
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Dict[str, Any]:
    """加载 JSON"""
    import json
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

