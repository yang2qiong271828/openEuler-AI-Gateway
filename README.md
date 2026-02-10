# 🛡️ OpenNet-Pilot：基于 OpenEuler 与 eBPF 的应用感知型智能网关核心

- 详细实验文档说明：[`docs/文档.md`](docs/文档.md)

<p align="center">
  <img src="docs/images/structure.png" alt="系统架构" width="700"/>
</p>

<p align="center">
  <b>2025 年全国大学生计算机系统能力大赛 · 操作系统设计赛 · 华东区域赛</b><br/>
  <b>参赛赛道：OS 应用开发赛道（系统工具方向）</b>
</p>

---

## 📖 项目概述

**OpenNet-Pilot** 是一个运行在 **OpenEuler** 操作系统上的智能流量协处理器，利用前沿的 **AI (Mamba SSM)** 和 **内核技术 (eBPF XDP)**，赋予操作系统"看懂"加密流量业务意图的能力，并实现毫秒级的全链路网络流量自动化调度。

### 🎯 解决的核心问题

| 问题             | 传统方案                   | OpenNet-Pilot 方案                          |
| ---------------- | -------------------------- | ------------------------------------------- |
| **加密流量识别** | DPI 无法解密，仅能识别端口 | Mamba AI 基于时序特征识别（不解密 Payload） |
| **QoS 调度**     | 五元组静态规则，粗粒度     | 业务感知的智能 DSCP 标记 + TC 队列调度      |
| **高性能处理**   | iptables 协议栈开销大      | XDP 网卡驱动层零拷贝，微秒级延迟            |
| **恶意流量防御** | 规则库滞后，误报率高       | AI 异常检测 + XDP 内核层直接丢弃            |

---

## ✨ 核心创新点

1. **🧠 AI 赋能内核**：首次将轻量级 **Mamba (State Space Model)** 深度学习模型引入边缘侧流量分析，利用其线性时间复杂度特性，实现对加密流量的高效、实时识别。

2. **⚡ 快慢路径协同架构**：构建了"用户态 AI 决策 (慢路径) + 内核态 eBPF 执行 (快路径)"的分层架构，既保证了识别的准确性，又确保了网络处理的高性能。

3. **🚀 零拷贝极速调度**：利用 **XDP (eXpress Data Path)** 技术，在网卡驱动层直接对数据包进行丢弃、重定向或 DSCP 标记，绕过复杂的内核协议栈，实现微秒级延迟。

4. **🐧 OpenEuler 原生适配**：深度利用 OpenEuler 内核的 eBPF JIT 编译器和 TC 队列特性，并针对鲲鹏 (ARM64) 架构进行了兼容性验证。

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      用户态 (User Space)                     │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐      │
│  │ Mamba 推理  │───>│  策略生成器  │───>│  BPF Map    │      │
│  │   引擎      │    │             │    │   写入器    │      │
│  └─────────────┘    └─────────────┘    └──────┬──────┘      │
│         │                                      │             │
│  ┌─────────────┐    ┌─────────────────────────┴──────┐      │
│  │  Streamlit  │    │        Flow Monitor            │      │
│  │  Dashboard  │<───│      (特征采集/统计展示)        │      │
│  └─────────────┘    └────────────────────────────────┘      │
├─────────────────────────────────────────────────────────────┤
│                      内核态 (Kernel Space)                   │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐      │
│  │ flow_policy │<───│  XDP 程序   │<───│  网卡驱动   │      │
│  │  (HashMap)  │    │ 查表+动作   │    │ DMA 缓冲区  │      │
│  └─────────────┘    └──────┬──────┘    └─────────────┘      │
│                            │                                 │
│                     ┌──────▼──────┐                         │
│                     │  TC QoS     │                         │
│                     │ (prio队列)  │                         │
│                     └─────────────┘                         │
└─────────────────────────────────────────────────────────────┘
```

### 模块说明

| 模块                  | 运行空间 | 核心职责                             | 实现技术      |
| --------------------- | -------- | ------------------------------------ | ------------- |
| **XDP Scheduler**     | 内核态   | 网卡驱动层数据包拦截、解析、动作执行 | eBPF (C 语言) |
| **TC QoS Manager**    | 内核态   | 基于 DSCP 标记的优先级队列调度       | Linux TC      |
| **Flow Monitor**      | 用户态   | 从内核 BPF Map 读取流量统计信息      | Python (BCC)  |
| **Mamba Engine**      | 用户态   | 加密流量 AI 推理，识别 10 类业务     | PyTorch       |
| **Policy Controller** | 用户态   | 将 AI 结果映射为 XDP/TC 策略         | Python        |
| **Dashboard**         | 用户态   | 实时可视化展示                       | Streamlit     |

---

## 🎬 流量分类 (10 大类)

| ID  | 类别名称       | Emoji | 典型应用           | QoS 策略            |
| --- | -------------- | ----- | ------------------ | ------------------- |
| 0   | Gaming         | 🎮    | CS:GO, Discord     | P0 (实时) - DSCP 46 |
| 1   | Messaging      | 💬    | WhatsApp, Telegram | P0 (实时) - DSCP 46 |
| 2   | Video & Music  | 🎬    | YouTube, Spotify   | P1 (高优) - DSCP 26 |
| 3   | Security & DNS | 🔒    | DNS-over-HTTPS     | P1 (高优) - DSCP 34 |
| 4   | Social Media   | 📱    | TikTok, Instagram  | P2 (普通) - DSCP 18 |
| 5   | Web & Search   | 🔍    | Google, 通用网页   | P2 (普通) - DSCP 0  |
| 6   | Productivity   | 📧    | Gmail, Office      | P2 (普通) - DSCP 18 |
| 7   | E-commerce     | 🛒    | 电商, 支付         | P2 (普通) - DSCP 18 |
| 8   | Advertising    | 📢    | Google Ads         | P3 (低优) - DSCP 8  |
| 9   | Other          | 🌐    | CDN, 背景流量      | P3 (低优) - DSCP 0  |
| -   | Malicious      | ☠️    | DDoS, Miner        | **XDP_DROP**        |

---

## 🖥️ 可视化 Dashboard

<p align="center">
  <img src="docs/images/dashboard.png" alt="Dashboard 总览" width="800"/>
</p>

### 功能页面

| 页面         | 功能                        | 截图                                 |
| ------------ | --------------------------- | ------------------------------------ |
| 🔍 流量监控  | 实时流量统计、10 类业务分布 | [查看](docs/images/实时流量监控.png) |
| ⚡ QoS 队列  | TC Band 0/1/2 队列状态      | [查看](docs/images/队列调度.png)     |
| 🧠 AI 决策链 | 推理延迟、置信度追踪        | [查看](docs/images/ai决策.png)       |
| 📜 系统日志  | XDP 事件、策略下发记录      | [查看](docs/images/系统日志.png)     |
| 🚨 阻断流量  | 恶意流量查询与分析          | [查看](docs/images/恶意流量查询.png) |

---

## 🚀 快速开始

### 环境要求

- **操作系统**: OpenEuler 22.03/24.03 LTS (推荐) 或 Ubuntu 20.04+
- **内核版本**: 5.10+ (支持 eBPF/XDP)
- **Python**: 3.8+
- **硬件**: 支持 x86_64 和 ARM64 (鲲鹏)

### 安装依赖

```bash
# OpenEuler 环境
sudo dnf install bcc-tools python3-bcc kernel-devel clang llvm
pip install -r requirements.txt

# 或使用 OpenEuler 专用依赖
pip install -r requirements_openeuler.txt
```

### 运行演示

```bash
# 完整流程演示 (需要 root)
sudo python3 scripts/run_full_pipeline.py --mode full --duration 60

# 简单模式 (回环接口)
sudo python3 scripts/run_full_pipeline.py --mode simple

# 模拟模式 (无需 root，用于开发测试)
python3 scripts/run_full_pipeline.py --mode mock

# 使用真实 QUIC 数据回放
sudo python3 scripts/run_full_pipeline.py --mode full \
    --replay dataset/flows-20221031.csv \
    --model weights/0104simplemamba_model_v2.pth
```

### 启动 Dashboard

```bash
streamlit run src/ui/app_multipage.py --server.port 8501
```

访问 http://localhost:8501 查看实时监控界面。

---

## 📁 项目结构

```
ADAPT-QUIC/
├── src/
│   ├── model/              # Mamba 深度学习模型
│   │   ├── qmala_v2.py     # Q-MALA v2 主模型
│   │   ├── mamba_blocks.py # Mamba SSM 模块
│   │   └── lora.py         # LoRA 适配器
│   ├── ebpf/               # eBPF/XDP 内核程序
│   │   ├── xdp_scheduler.py
│   │   └── kern/xdp_scheduler.c
│   ├── engine/             # 推理引擎
│   ├── adaptive/           # 调度管道
│   ├── capture/            # 流量采集
│   ├── ui/                 # Streamlit Dashboard
│   ├── config/             # 配置管理
│   └── utils/              # 工具函数
├── scripts/
│   ├── run_full_pipeline.py    # 完整演示脚本
│   └── demo/                   # 场景演示脚本
├── docs/                   # 📚 文档目录
│   ├── 文档.md             # 系统设计文档
│   ├── Tutorial_Outline.md # 实验指导书
│   └── 竞赛类别设计.md      # 类别设计说明
├── weights/                # 模型权重
├── dataset/                # 数据集
├── configs/                # 模型配置
└── requirements.txt        # Python 依赖
```

---

## 📚 文档地址

| 文档             | 描述                                           | 路径                                                   |
| ---------------- | ---------------------------------------------- | ------------------------------------------------------ |
| **系统设计文档** | 完整技术方案、架构设计、关键技术实现           | [`docs/文档.md`](docs/文档.md)                         |
| **实验指导书**   | OpenEuler eBPF 开发环境搭建、XDP 实战、AI 分析 | [`docs/Tutorial_Outline.md`](docs/Tutorial_Outline.md) |
| **类别设计说明** | 流量分类方案、CESNET-QUIC22 数据集映射         | [`docs/竞赛类别设计.md`](docs/竞赛类别设计.md)         |

---

## 🎥 演示视频

**项目演示视频**：[demo](https://meeting.tencent.com/crm/Km7w5pGb38)

---

## 🧪 测试与性能

### 功能测试

| 测试用例     | 预期结果                              | 结论    |
| ------------ | ------------------------------------- | ------- |
| 游戏流量识别 | Dashboard 显示 "Gaming"，置信度 > 80% | ✅ 通过 |
| DSCP 标记    | 抓包验证 TOS 字段正确                 | ✅ 通过 |
| 恶意流量阻断 | XDP_DROP，流量归零                    | ✅ 通过 |

### 对比分析

| 特性     | iptables  | 企业级防火墙     | **OpenNet-Pilot** |
| -------- | --------- | ---------------- | ----------------- |
| 识别依据 | 静态规则  | 特征码 (Payload) | **AI 行为特征**   |
| 加密流量 | ❌        | ❌               | **✅**            |
| 处理位置 | Netfilter | 应用层           | **XDP**           |
| 性能     | 低        | 中               | **极高**          |

---

## 📄 开源协议

- **eBPF 代码 (Kernel Space)**: [GPL-2.0](https://www.gnu.org/licenses/old-licenses/gpl-2.0.html)
- **用户态代码 (User Space)**: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

### 引用库

- [BCC (BPF Compiler Collection)](https://github.com/iovisor/bcc) - Apache-2.0
- [PyTorch](https://pytorch.org/) - BSD-style
- [Streamlit](https://streamlit.io/) - Apache-2.0
- [Mamba](https://github.com/state-spaces/mamba) - Apache-2.0

---

## 📚 参考文献

1. OpenEuler Community. _OpenEuler Technical Whitepaper_.
2. Gu, A., & Dao, T. (2023). _Mamba: Linear-Time Sequence Modeling with Selective State Spaces_. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
3. Höland, M., et al. (2021). _The eXpress Data Path: Fast Programmable Packet Processing in the Operating System Kernel_.
4. CESNET. _CESNET-QUIC22 Dataset_. [Link](https://www.caida.org/)

---

<p align="center">
  <b>🏆 2025 年全国大学生计算机系统能力大赛 · 操作系统设计赛 · 华东区域赛 🏆</b>
</p>
