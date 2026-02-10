"""
ADAPT-QUIC 日志工具

提供统一的日志记录功能。
"""

import logging
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


# 全局 logger 实例
_logger: Optional[logging.Logger] = None


def setup_logger(
    output_dir: str,
    log_filename: str = "experiment.log",
    level: int = logging.INFO,
    name: str = "adapt_quic"
) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        output_dir: 日志输出目录
        log_filename: 日志文件名
        level: 日志级别
        name: logger 名称
    
    Returns:
        配置好的 Logger 实例
    """
    global _logger
    
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 创建 logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 清除已有的 handlers
    logger.handlers.clear()
    
    # 格式化器
    formatter = logging.Formatter(
        fmt='[%(asctime)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 文件 handler
    log_path = Path(output_dir) / log_filename
    file_handler = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 设置全局 logger
    _logger = logger
    
    logger.info(f"Logger initialized. Log file: {log_path}")
    
    return logger


def get_logger(name: str = "adapt_quic") -> logging.Logger:
    """
    获取 logger 实例
    
    如果还未初始化，返回一个基础的控制台 logger。
    """
    global _logger
    
    if _logger is not None:
        return _logger
    
    # 创建默认 logger
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            '[%(asctime)s] [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        ))
        logger.addHandler(handler)
    
    return logger


class ExperimentLogger:
    """
    实验日志记录器
    
    封装了文件日志、SwanLab 日志等功能。
    """
    
    def __init__(
        self,
        output_dir: str,
        experiment_name: str,
        use_swanlab: bool = True,
        config: dict = None,
    ):
        self.output_dir = Path(output_dir)
        self.experiment_name = experiment_name
        self.use_swanlab = use_swanlab
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置文件 logger
        self.logger = setup_logger(
            str(self.output_dir),
            log_filename=f"{experiment_name}.log"
        )
        
        # 初始化 SwanLab
        self._swanlab_run = None
        if use_swanlab:
            self._init_swanlab(config)
    
    def _init_swanlab(self, config: dict = None):
        """初始化 SwanLab"""
        try:
            import swanlab
            swanlab.init(
                project="Adapt-QUIC",
                experiment_name=self.experiment_name,
                config=config or {},
            )
            self._swanlab_run = swanlab
            self.logger.info("SwanLab initialized successfully")
        except ImportError:
            self.logger.warning("SwanLab not installed. Logging disabled.")
            self.use_swanlab = False
        except Exception as e:
            self.logger.warning(f"SwanLab initialization failed: {e}")
            self.use_swanlab = False
    
    def info(self, msg: str):
        """记录信息"""
        self.logger.info(msg)
    
    def warning(self, msg: str):
        """记录警告"""
        self.logger.warning(msg)
    
    def error(self, msg: str):
        """记录错误"""
        self.logger.error(msg)
    
    def log_metrics(self, metrics: dict, step: int = None):
        """
        记录指标
        
        Args:
            metrics: 指标字典
            step: 步数 (用于 SwanLab)
        """
        # 文件日志
        metrics_str = ", ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
        self.logger.info(f"Step {step}: {metrics_str}")
        
        # SwanLab
        if self.use_swanlab and self._swanlab_run:
            self._swanlab_run.log(metrics, step=step)
    
    def finish(self):
        """结束实验"""
        if self.use_swanlab and self._swanlab_run:
            self._swanlab_run.finish()
        self.logger.info("Experiment finished.")


def create_experiment_dir(base_dir: str, name: str) -> str:
    """
    创建带时间戳的实验目录
    
    Args:
        base_dir: 基础目录
        name: 实验名称
    
    Returns:
        完整的实验目录路径
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = Path(base_dir) / f"{name}_{timestamp}"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    return str(experiment_dir)

