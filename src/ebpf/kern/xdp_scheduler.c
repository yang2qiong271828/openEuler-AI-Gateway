/**
 * OpenNet-Pilot XDP Scheduler
 * 
 * 基于 eBPF/XDP 的高性能数据包调度程序
 * 
 * 功能:
 *   - DSCP 标记: 修改 IP TOS 字段实现 QoS
 *   - 流量丢弃: 对恶意流量直接 XDP_DROP
 *   - 流量统计: 内核态计数，用户态查询
 * 
 * 编译方式: 由 BCC 运行时 JIT 编译
 * 
 * Author: OpenNet-Pilot Team
 * License: GPL-2.0
 */

#include <uapi/linux/bpf.h>
#include <linux/if_ether.h>
#include <linux/ip.h>
#include <linux/udp.h>
#include <linux/in.h>

/* ============================================================
 * 数据结构定义
 * ============================================================ */

/**
 * 流的 Key (五元组简化版)
 * 用于在 BPF Map 中唯一标识一条流
 */
struct flow_key {
    __be32 saddr;   // 源 IP 地址 (网络字节序)
    __be32 daddr;   // 目的 IP 地址 (网络字节序)
    __be16 sport;   // 源端口 (网络字节序)
    __be16 dport;   // 目的端口 (网络字节序)
};

/**
 * 流的动作和统计信息
 * 由用户态 AI 下发，内核态执行
 */
struct flow_action {
    u32 mark_dscp;     // 要修改的 DSCP 值 (服务质量标记, 0-63)
    u32 drop;          // 是否丢弃 (1=丢弃, 0=通过)
    u64 packet_count;  // 匹配的包计数
    u64 byte_count;    // 匹配的字节计数
    u64 last_seen;     // 最后一次匹配时间 (ns)
};

/* ============================================================
 * BPF Maps 定义
 * ============================================================ */

/**
 * 流策略表
 * Key: flow_key (五元组)
 * Value: flow_action (调度动作)
 * 容量: 4096 条规则
 */
BPF_HASH(flow_policy, struct flow_key, struct flow_action, 4096);

/**
 * 全局统计数组
 * [0]: 总处理包数
 * [1]: 匹配规则包数
 * [2]: 丢弃包数
 * [3]: 标记包数
 */
BPF_ARRAY(global_stats, u64, 4);

/* ============================================================
 * XDP 主程序
 * ============================================================ */

/**
 * XDP 调度器入口函数
 * 
 * 挂载点: XDP (网卡驱动层)
 * 执行时机: 数据包刚进入网卡，尚未进入协议栈
 * 
 * @param ctx XDP 上下文，包含数据包指针
 * @return XDP 动作 (XDP_PASS, XDP_DROP, XDP_TX, XDP_REDIRECT)
 */
int xdp_scheduler(struct xdp_md *ctx) {
    void *data = (void *)(long)ctx->data;
    void *data_end = (void *)(long)ctx->data_end;

    /* ----------------------------------------
     * Step 1: 解析以太网头
     * ---------------------------------------- */
    struct ethhdr *eth = data;
    if ((void*)(eth + 1) > data_end) 
        return XDP_PASS;
    
    // 只处理 IPv4 数据包
    if (eth->h_proto != htons(ETH_P_IP)) 
        return XDP_PASS;

    /* ----------------------------------------
     * Step 2: 解析 IP 头
     * ---------------------------------------- */
    struct iphdr *ip = (void*)(eth + 1);
    if ((void*)(ip + 1) > data_end) 
        return XDP_PASS;
    
    // 更新全局统计: 总处理包数
    int idx = 0;
    u64 *total = global_stats.lookup(&idx);
    if (total) {
        lock_xadd(total, 1);
    }
    
    // 只处理 UDP 数据包 (QUIC 主要使用 UDP)
    if (ip->protocol != IPPROTO_UDP) 
        return XDP_PASS;

    /* ----------------------------------------
     * Step 3: 解析 UDP 头
     * ---------------------------------------- */
    struct udphdr *udp = (void*)ip + (ip->ihl * 4);
    if ((void*)(udp + 1) > data_end) 
        return XDP_PASS;

    /* ----------------------------------------
     * Step 4: 构建查询 Key
     * ---------------------------------------- */
    struct flow_key key = {};
    key.saddr = ip->saddr;
    key.daddr = ip->daddr;
    key.sport = udp->source;
    key.dport = udp->dest;

    /* ----------------------------------------
     * Step 5: 查表并执行策略
     * ---------------------------------------- */
    struct flow_action *act = flow_policy.lookup(&key);

    if (act) {
        // 更新流统计
        u64 pkt_len = data_end - data;
        lock_xadd(&act->packet_count, 1);
        lock_xadd(&act->byte_count, pkt_len);
        act->last_seen = bpf_ktime_get_ns();
        
        // 更新全局统计: 匹配规则包数
        idx = 1;
        u64 *matched = global_stats.lookup(&idx);
        if (matched) lock_xadd(matched, 1);

        /* ----------------------------------------
         * 策略 A: 恶意流量直接丢弃
         * ---------------------------------------- */
        if (act->drop) {
            idx = 2;
            u64 *dropped = global_stats.lookup(&idx);
            if (dropped) lock_xadd(dropped, 1);
            return XDP_DROP;
        }

        /* ----------------------------------------
         * 策略 B: QoS 标记 (修改 IP TOS 字段)
         * ---------------------------------------- */
        if (act->mark_dscp != 0) {
            // DSCP 占 TOS 字段的高 6 位
            // TOS = DSCP (6 bits) + ECN (2 bits)
            u8 old_tos = ip->tos;
            u8 new_tos = (old_tos & 0x03) | (act->mark_dscp << 2);
            
            if (old_tos != new_tos) {
                // 更新 TOS 字段
                ip->tos = new_tos;
                
                // 重新计算 IP 校验和
                // 简化处理: 清零让硬件/协议栈重算
                // 生产环境应使用增量校验和更新
                ip->check = 0;
                
                // 更新全局统计: 标记包数
                idx = 3;
                u64 *marked = global_stats.lookup(&idx);
                if (marked) lock_xadd(marked, 1);
            }
        }
    }

    return XDP_PASS;
}

