# OpenNet-Pilot 实验指导书 (OpenEuler 版)

**适用课程**: 操作系统原理、计算机网络、网络安全
**实验环境**: OpenEuler 22.03 LTS (ARM64/x86_64)

---

## 实验一：OpenEuler eBPF 开发环境搭建 (2课时)

### 实验目标
1. 熟悉 OpenEuler 操作系统的基础操作。
2. 掌握 eBPF 编译工具链 (clang, llvm, bpftool) 的安装与配置。
3. 编写并运行第一个 "Hello World" eBPF 程序。

### 核心内容
*   **1.1 环境准备**
    *   安装 OpenEuler 虚拟机或使用鲲鹏云服务器。
    *   配置 yum 源与安装 `kernel-devel`, `bcc-tools`。
*   **1.2 编写 Hello World**
    *   使用 BCC (BPF Compiler Collection) 编写 Python 脚本。
    *   挂载 `kprobe` 到 `sys_clone` 系统调用，观察进程创建事件。
*   **1.3 思考题**
    *   eBPF 程序是在用户态执行还是内核态执行？JIT 编译器的作用是什么？

---

## 实验二：基于 XDP 的高性能流量拦截 (4课时)

### 实验目标
1. 理解 Linux 网络协议栈与 XDP (eXpress Data Path) 的区别。
2. 编写 XDP 程序解析 Ethernet/IP/UDP 头部。
3. 实现特定端口的丢包 (Drop) 功能。

### 核心内容
*   **2.1 XDP 程序结构**
    *   `xdp_md` 上下文结构解析。
    *   指针运算与内存安全检查 (Verifier)。
*   **2.2 编写防火墙逻辑**
    *   拦截 UDP 端口 8080 的流量。
    *   返回 `XDP_DROP` 与 `XDP_PASS` 的区别。
*   **2.3 性能测试**
    *   使用 `iperf3` 打流，对比 XDP Drop 与 iptables Drop 的 CPU 占用率。

---

## 实验三：Mamba 流量特征提取与 AI 分析 (4课时)

### 实验目标
1. 掌握网络流 (Flow) 与数据包 (Packet) 的关系。
2. 学习如何从内核 BPF Map 高效读取统计数据。
3. 部署 Mamba 模型进行时序数据推理。

### 核心内容
*   **3.1 用户态与内核态交互**
    *   定义 `BPF_HASH` Map 存储五元组统计信息。
    *   Python 端轮询 Map 并计算包到达间隔 (IAT)。
*   **3.2 Mamba 模型部署**
    *   加载预训练的 `qmala_small` 模型。
    *   构建输入张量：`[Packet_Length_Seq, IAT_Seq]`。
*   **3.3 实时推理实战**
    *   编写脚本实时抓取网卡流量，输入模型，输出 "Video" 或 "Gaming" 标签。

---

## 实验四：构建综合智能网关系统 (4课时)

### 实验目标
1. 将 AI 决策结果反馈回内核网络子系统。
2. 使用 Linux TC (Traffic Control) 配置 QoS 队列。
3. 综合调试：实现“打游戏不卡”的智能调度效果。

### 核心内容
*   **4.1 闭环控制实现**
    *   AI 识别 -> 更新 Map -> XDP 读取 Map -> 修改 DSCP。
*   **4.2 TC 队列配置**
    *   配置 `prio` 队列与 `fq_codel` 算法。
    *   验证 DSCP 标记对队列进入的影响。
*   **4.3 综合验收**
    *   模拟背景下载流量，测试游戏延迟，撰写实验报告。

---

## 附录：参考代码与工具库
...

