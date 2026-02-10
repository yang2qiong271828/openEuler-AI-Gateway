"""
特征提取器

从流数据中提取 LGBM 模型所需的统计特征和序列特征。
"""

import numpy as np
from .logging import get_logger

# --- 全局设置 ---
NUM_STATS_FEATURES = 18  # 统计特征（LGBM）的数量


class FeatureExtractor:
    """
    从流数据中提取 LGBM 模型所需的统计特征。
    一个"流"被定义为 (timestamp, packet_size, direction) 元组的列表。
    """
    def __init__(self, n_stats=NUM_STATS_FEATURES):
        self.n_stats = n_stats

    def _get_stats_features(self, flow):
        """为 LGBM 提取统计特征"""
        
        # 1. 初始化一个 18 维的零向量
        features = np.zeros(self.n_stats)
        
        # 2. 如果流为空，直接返回零向量
        if not flow:
            return features
        
        try:
            # 3. 提取基础数据列
            times = np.array([float(p[0]) for p in flow])
            sizes = np.array([float(p[1]) for p in flow])
            dirs = np.array([int(p[2]) for p in flow])
            
            # 4. 提取 IAT (包间到达时间)
            iats = np.diff(times)
            if iats.size == 0:
                iats = np.array([0.0])
            
            # 5. 分离双向数据
            c2s_sizes = sizes[dirs == 1]
            s2c_sizes = sizes[(dirs == 0) | (dirs == -1)]
            
            # 6. 填充所有 18 个特征
            
            # --- 总体特征 (6个) ---
            features[0] = len(flow)                           # 总包数
            features[1] = np.sum(sizes)                       # 总大小
            features[2] = np.mean(sizes) if sizes.size > 0 else 0   # 平均包大小
            features[3] = np.std(sizes) if sizes.size > 0 else 0    # 包大小标准差
            features[4] = np.max(sizes) if sizes.size > 0 else 0    # 最大包大小
            features[5] = np.min(sizes) if sizes.size > 0 else 0    # 最小包大小
            
            # --- IAT 特征 (3个) ---
            features[6] = np.mean(iats) if iats.size > 0 else 0     # 平均 IAT
            features[7] = np.std(iats) if iats.size > 0 else 0      # IAT 标准差
            features[8] = np.max(iats) if iats.size > 0 else 0      # 最大 IAT
            
            # --- 客户端 -> 服务器 (C->S) 特征 (3个) ---
            features[9] = c2s_sizes.size                      # C->S 包数
            features[10] = np.sum(c2s_sizes)                  # C->S 总大小
            features[11] = np.mean(c2s_sizes) if c2s_sizes.size > 0 else 0
            
            # --- 服务器 -> 客户端 (S->C) 特征 (3个) ---
            features[12] = s2c_sizes.size                     # S->C 包数
            features[13] = np.sum(s2c_sizes)                  # S->C 总大小
            features[14] = np.mean(s2c_sizes) if s2c_sizes.size > 0 else 0
            
            # --- 时间与速率特征 (3个) ---
            duration = times[-1] - times[0] if times.size > 0 else 0
            features[15] = duration                                         # 流持续时间
            features[16] = np.sum(sizes) / duration if duration > 0 else 0  # Bytes per second
            features[17] = len(flow) / duration if duration > 0 else 0      # Packets per second

            # 7. 清理 NaN 和 Inf
            return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            
        except (IndexError, TypeError, ValueError, ZeroDivisionError) as e:
            return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    def extract_all(self, flow):
        """
        提取 LGBM 模型所需的统计特征
        
        Args:
            flow: [(timestamp, packet_size, direction), ...] 格式的流数据
            
        Returns:
            字典，格式为 {"stats": features, "packet_series": sequence}
        """
        # --- 数据清洗 ---
        sanitized_flow = []
        if isinstance(flow, list):
            for packet in flow:
                try:
                    if len(packet) == 3:
                        sanitized_packet = (float(packet[0]), float(packet[1]), int(packet[2]))
                        sanitized_flow.append(sanitized_packet)
                except (ValueError, TypeError, IndexError):
                    continue

        stats_features = self._get_stats_features(sanitized_flow)
        
        return {
            "stats": stats_features,
            "packet_series": np.array(sanitized_flow) if sanitized_flow else np.array([]),
        }

