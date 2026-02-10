"""
AI 推理引擎

支持两种模式：
1. 真实 AI 推理（SimpleMamba 模型）
2. 模拟推理（规则匹配）

延迟测量说明：
- real_ai_predict() 返回的 latency_ms 是完整的 AI 分类延迟
- 包含：预处理 + 纯推理 + 后处理
- 与 benchmark_policy.py --inference_only 测量的口径一致

性能优化（针对 CPU 推理）：
- torch.compile：PyTorch 2.0+ 编译优化
- 单线程模式：对于 batch=1 的小模型更高效
- JIT 预热：模型加载时预热编译
- 张量复用：预分配输入缓冲区避免重复内存分配
- inference_mode：比 no_grad 更快的推理模式
"""

import os
import time
import warnings
import logging
import numpy as np

# 启用 Mamba 的 torch.compile 友好模式 + 禁用警告（必须在 import torch 之前设置）
os.environ['MAMBA_USE_COMPILE'] = '1'
os.environ['TORCH_LOGS'] = '-dynamo'  # 禁用 dynamo 日志
warnings.filterwarnings('ignore', message='.*cudagraph.*')
warnings.filterwarnings('ignore', category=UserWarning, module='torch._dynamo')
logging.getLogger('torch._dynamo').setLevel(logging.ERROR)
logging.getLogger('torch._inductor').setLevel(logging.ERROR)

# 【优化】模块级导入 torch，避免每次推理重复导入
try:
    import torch
    HAS_TORCH = True
    # 【优化】单线程模式 - 对于 batch=1 的小模型，单线程更快
    # 避免多线程同步开销
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except ImportError:
    HAS_TORCH = False
    torch = None

# 全局单例
_inference_engine = None
_input_buffer = None  # 【优化】预分配的输入张量缓存
_compiled_model = None  # 【优化】torch.compile 编译后的模型
_use_real_ai = os.environ.get('OPENNET_USE_AI', '0') == '1'
_model_path = os.environ.get('OPENNET_MODEL_PATH', 'weights/final_mamba.pth')


def get_inference_engine():
    """
    获取推理引擎（懒加载单例 + 多重优化）
    
    优化点：
    1. torch.compile - PyTorch 2.0+ 编译优化，加速约 1.7x
    2. JIT 预热 - 首次加载时执行预热推理
    3. 预分配输入缓冲区 - 避免每次推理分配新内存
    4. 单线程模式 - 对于 batch=1 更高效
    """
    global _inference_engine, _use_real_ai, _input_buffer, _compiled_model
    
    if not _use_real_ai or not HAS_TORCH:
        return None
    
    if _inference_engine is None:
        try:
            from pathlib import Path
            
            model_path = Path(_model_path)
            if not model_path.exists():
                print(f"⚠️ 模型文件不存在: {model_path}")
                return None
            
            # 加载模型
            from src.model.qmala_v2 import create_qmala_v2
            
            device = 'cpu'
            checkpoint = torch.load(str(model_path), map_location=device, weights_only=False)
            
            config = checkpoint.get('config', {})
            categories = checkpoint.get('label_encoder_classes', [
                "Advertising", "E-commerce", "Gaming", "Messaging", "Other",
                "Productivity", "Security & DNS", "Social Media", "Video & Music", "Web & Search"
            ])
            
            seq_len = config.get('seq_len', 30)
            d_model = config.get('d_model', 64)  # 与训练配置一致
            n_layers = config.get('n_layers', 2)  # 与训练配置一致
            
            print(f"   模型配置: d_model={d_model}, n_layers={n_layers}, seq_len={seq_len}")
            
            model = create_qmala_v2(
                d_model=d_model,
                n_layers=n_layers,
                n_classes=len(categories),
                seq_len=seq_len,
            ).to(device)
            
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            model.load_state_dict(state_dict, strict=False)
            model.eval()
            
            # 【优化1】torch.compile - 与基准测试脚本一致使用 reduce-overhead 模式
            print("🔥 编译模型 (torch.compile)...")
            try:
                _compiled_model = torch.compile(model, mode='reduce-overhead')
                use_compiled = True
                print("   ✅ torch.compile 成功 (mode=reduce-overhead)")
            except Exception as compile_err:
                print(f"   ⚠️ torch.compile 失败，使用原始模型: {compile_err}")
                _compiled_model = model
                use_compiled = False
            
            # 【优化2】预分配输入缓冲区
            _input_buffer = torch.zeros(1, seq_len, 3, device=device)
            
            # 【优化3】预热（与基准测试一致，20 次预热）
            print("🔥 预热推理...")
            with torch.inference_mode():
                for _ in range(20 if use_compiled else 5):
                    _ = _compiled_model(_input_buffer, return_reconstruction=False)
            
            _inference_engine = {
                'model': _compiled_model,  # 使用编译后的模型
                'original_model': model,   # 保留原始模型备用
                'categories': list(categories),
                'device': device,
                'seq_len': seq_len,
                'compiled': use_compiled,
            }
            
            print(f"✅ 模型加载完成 (seq_len={seq_len}, classes={len(categories)}, compiled={use_compiled})")
            
        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    return _inference_engine


def real_ai_predict(sequence: np.ndarray) -> tuple:
    """
    使用真实 AI 模型进行推理
    
    测量的是完整的 AI 分类延迟（与基准测试脚本一致）：
    - 预处理: numpy → tensor 转换
    - 纯推理: model(input) 前向传播
    - 后处理: argmax + softmax + 标签映射
    
    Args:
        sequence: (L, 3) 的流量序列 [PL, IAT, DIR]
        
    Returns:
        (label, confidence, latency_ms) - latency_ms 是 AI 分类总耗时
    """
    global _input_buffer
    
    engine = get_inference_engine()
    if engine is None:
        return None, 0.0, 0.0
    
    # ========== AI 分类计时开始 ==========
    t_start = time.perf_counter()
    
    with torch.inference_mode():
        # --- 预处理: numpy → tensor ---
        seq_len = engine['seq_len']
        input_len = min(sequence.shape[0], seq_len)
        
        # 清零填充部分
        if input_len < seq_len:
            _input_buffer[:, input_len:, :].zero_()
        
        # 复制数据到预分配缓冲区
        _input_buffer[0, :input_len, :].copy_(
            torch.from_numpy(sequence[:input_len].astype(np.float32))
        )
        
        # --- 纯推理: model forward (与基准测试一致) ---
        outputs = engine['model'](_input_buffer, return_reconstruction=False)
        
        # --- 后处理: 结果解析 ---
        # 提取 logits
        logits = outputs['logits'] if isinstance(outputs, dict) else outputs
        
        # argmax 获取预测索引
        pred_idx = logits.argmax(dim=-1).item()
        
        # softmax 计算置信度
        confidence = torch.softmax(logits[0], dim=-1)[pred_idx].item()
        
        # 标签映射
        label = engine['categories'][pred_idx]
    
    # ========== AI 分类计时结束 ==========
    latency_ms = (time.perf_counter() - t_start) * 1000
    
    return label, confidence, latency_ms


def is_using_real_ai() -> bool:
    """检查是否使用真实 AI"""
    return _use_real_ai and HAS_TORCH and get_inference_engine() is not None


def get_inference_stats() -> dict:
    """获取推理引擎状态信息（用于调试）"""
    engine = get_inference_engine()
    if engine is None:
        return {'status': 'disabled', 'reason': 'AI not enabled or model not loaded'}
    
    return {
        'status': 'ready',
        'device': engine['device'],
        'seq_len': engine['seq_len'],
        'n_classes': len(engine['categories']),
        'categories': engine['categories'],
        'buffer_allocated': _input_buffer is not None,
    }

