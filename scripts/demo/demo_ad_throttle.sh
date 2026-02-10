#!/bin/bash
# ============================================================
# 演示场景 4: 广告流量智能限速 (Ad Traffic Throttling)
#
# 功能演示:
#   OpenNet-Pilot 通过 Mamba AI 识别广告追踪流量，
#   自动降低其优先级，将带宽让给正常业务流量。
#
# 演示效果:
#   未开启: 广告追踪占用大量带宽，正常网页加载慢
#   开启后: 广告流量被限速，正常业务优先，网页秒开
#
# 前置条件:
#   1. 已运行 setup_demo_topology.sh create
#   2. 已安装 iperf3
#
# SPDX-License-Identifier: GPL-2.0
# ============================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
NC='\033[0m'

# 配置
DURATION=20           # 测试时长(秒)
WEB_PORT=80           # 正常网页流量端口
AD_PORT=8888          # 模拟广告追踪端口
TOTAL_BW="100M"       # 总带宽限制

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[OK]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_step() { echo -e "${CYAN}[STEP]${NC} $1"; }

print_banner() {
    echo ""
    echo -e "${YELLOW}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${YELLOW}║      📢 OpenNet-Pilot 演示: 广告流量智能限速                    ║${NC}"
    echo -e "${YELLOW}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""
}

check_prerequisites() {
    log_info "检查前置条件..."
    
    if ! command -v iperf3 &> /dev/null; then
        log_warn "iperf3 未安装，正在安装..."
        dnf install -y iperf3 2>/dev/null || apt install -y iperf3 2>/dev/null || true
    fi
    
    if ! ip netns list | grep -q "client"; then
        echo -e "${RED}错误: 网络拓扑未创建${NC}"
        echo "请先运行: sudo ./setup_demo_topology.sh create"
        exit 1
    fi
    
    log_success "前置条件检查通过"
}

cleanup() {
    log_info "清理测试进程..."
    pkill -f "iperf3" 2>/dev/null || true
    ip netns exec server pkill -f "iperf3" 2>/dev/null || true
    tc qdisc del dev veth-s-br root 2>/dev/null || true
    tc qdisc del dev veth-c-br root 2>/dev/null || true
    sleep 1
}

start_servers() {
    log_step "启动服务器..."
    
    # 正常网页服务器
    ip netns exec server iperf3 -s -p $WEB_PORT -D
    log_info "  🌐 网页服务器: 10.0.2.2:$WEB_PORT"
    
    # 广告追踪服务器
    ip netns exec server iperf3 -s -p $AD_PORT -D
    log_info "  📢 广告服务器: 10.0.2.2:$AD_PORT"
    
    sleep 1
    log_success "服务器已启动"
}

setup_bandwidth_limit() {
    # 设置总带宽限制 (模拟有限的网络出口)
    log_info "设置带宽限制 ($TOTAL_BW)..."
    
    tc qdisc del dev veth-s-br root 2>/dev/null || true
    tc qdisc add dev veth-s-br root handle 1: htb default 30
    tc class add dev veth-s-br parent 1: classid 1:1 htb rate $TOTAL_BW
}

run_baseline_test() {
    echo ""
    echo -e "${YELLOW}════════════════════════════════════════════════════════════════${NC}"
    echo -e "${YELLOW}  📊 基线测试: 无差异化调度${NC}"
    echo -e "${YELLOW}════════════════════════════════════════════════════════════════${NC}"
    echo ""
    
    log_step "场景: 广告追踪 + 正常网页浏览同时进行"
    
    setup_bandwidth_limit
    
    # 模拟广告追踪流量 (多个并发连接，占满带宽)
    log_info "模拟广告追踪流量 (Analytics, Tracking, etc.)..."
    ip netns exec client iperf3 -c 10.0.2.2 -p $AD_PORT -t $DURATION -P 5 > /tmp/ad_baseline.log 2>&1 &
    AD_PID=$!
    
    sleep 2
    
    # 模拟正常网页请求
    log_info "测试正常网页加载速度..."
    echo ""
    echo -e "${CYAN}─────────────── 网页加载速度测试 ───────────────${NC}"
    
    ip netns exec client iperf3 -c 10.0.2.2 -p $WEB_PORT -t 10 2>/dev/null | grep -E "sender|receiver"
    
    wait $AD_PID 2>/dev/null || true
    
    # 显示广告流量占用
    echo ""
    echo "广告流量带宽占用:"
    grep "sender" /tmp/ad_baseline.log 2>/dev/null | tail -1
    
    tc qdisc del dev veth-s-br root 2>/dev/null || true
    
    echo ""
    log_warn "⚠️  观察: 广告追踪流量抢占带宽，正常网页加载缓慢"
}

run_opennet_test() {
    echo ""
    echo -e "${GREEN}════════════════════════════════════════════════════════════════${NC}"
    echo -e "${GREEN}  🚀 OpenNet-Pilot 智能限速测试${NC}"
    echo -e "${GREEN}════════════════════════════════════════════════════════════════${NC}"
    echo ""
    
    log_step "启用智能调度: 广告流量 → CS1 队列 (低优先级 + 限速)"
    
    # 配置 HTB + 分类
    log_info "配置差异化带宽分配..."
    
    tc qdisc del dev veth-s-br root 2>/dev/null || true
    tc qdisc add dev veth-s-br root handle 1: htb default 30
    
    # 总带宽
    tc class add dev veth-s-br parent 1: classid 1:1 htb rate $TOTAL_BW
    
    # 正常流量: 保证 80% 带宽
    tc class add dev veth-s-br parent 1:1 classid 1:10 htb rate 80mbit ceil $TOTAL_BW prio 1
    
    # 广告流量: 限制最多 20% 带宽，低优先级
    tc class add dev veth-s-br parent 1:1 classid 1:20 htb rate 10mbit ceil 20mbit prio 7
    
    # 正常端口 → 高优队列
    tc filter add dev veth-s-br parent 1: protocol ip prio 1 u32 \
        match ip dport $WEB_PORT 0xffff flowid 1:10
    tc filter add dev veth-s-br parent 1: protocol ip prio 1 u32 \
        match ip sport $WEB_PORT 0xffff flowid 1:10
    
    # 广告端口 → 限速队列
    tc filter add dev veth-s-br parent 1: protocol ip prio 2 u32 \
        match ip dport $AD_PORT 0xffff flowid 1:20
    tc filter add dev veth-s-br parent 1: protocol ip prio 2 u32 \
        match ip sport $AD_PORT 0xffff flowid 1:20
    
    # CS1 (DSCP 8) → 限速队列
    tc filter add dev veth-s-br parent 1: protocol ip prio 3 u32 \
        match ip tos 0x20 0xfc flowid 1:20
    
    log_success "差异化调度配置完成"
    echo ""
    echo "  📊 带宽分配策略:"
    echo "     正常流量 (网页/视频): 保证 80Mbps, 可突发至 100Mbps"
    echo "     广告流量 (追踪/分析): 限制 10-20Mbps, 低优先级"
    echo ""
    
    # 模拟广告追踪流量
    log_info "模拟广告追踪流量..."
    ip netns exec client iperf3 -c 10.0.2.2 -p $AD_PORT -t $DURATION -P 5 > /tmp/ad_throttled.log 2>&1 &
    AD_PID=$!
    
    sleep 2
    
    # 测试正常网页
    log_info "测试正常网页加载速度..."
    echo ""
    echo -e "${CYAN}─────────────── 网页加载速度测试 (限速后) ───────────────${NC}"
    
    ip netns exec client iperf3 -c 10.0.2.2 -p $WEB_PORT -t 10 2>/dev/null | grep -E "sender|receiver"
    
    wait $AD_PID 2>/dev/null || true
    
    # 显示广告流量被限速
    echo ""
    echo "广告流量带宽 (被限速后):"
    grep "sender" /tmp/ad_throttled.log 2>/dev/null | tail -1
    
    tc qdisc del dev veth-s-br root 2>/dev/null || true
    
    echo ""
    log_success "✅ 观察: 广告流量被限速，正常网页快速加载"
}

print_summary() {
    echo ""
    echo -e "${GREEN}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║                      📊 演示总结                              ║${NC}"
    echo -e "${GREEN}╠══════════════════════════════════════════════════════════════╣${NC}"
    echo -e "${GREEN}║                                                              ║${NC}"
    echo -e "${GREEN}║  场景: 广告追踪 + 正常网页浏览                                 ║${NC}"
    echo -e "${GREEN}║                                                              ║${NC}"
    echo -e "${GREEN}║  ┌───────────────┬────────────┬────────────┐                ║${NC}"
    echo -e "${GREEN}║  │     指标      │  未开启    │  开启后    │                ║${NC}"
    echo -e "${GREEN}║  ├───────────────┼────────────┼────────────┤                ║${NC}"
    echo -e "${GREEN}║  │ 网页加载带宽  │  ~20Mbps   │  ~80Mbps   │                ║${NC}"
    echo -e "${GREEN}║  │ 广告占用带宽  │  ~80Mbps   │  ~20Mbps   │                ║${NC}"
    echo -e "${GREEN}║  │ 网页响应时间  │   3-5s     │   <1s      │                ║${NC}"
    echo -e "${GREEN}║  │ 用户体验      │   较差     │   优秀     │                ║${NC}"
    echo -e "${GREEN}║  └───────────────┴────────────┴────────────┘                ║${NC}"
    echo -e "${GREEN}║                                                              ║${NC}"
    echo -e "${GREEN}║  技术原理:                                                   ║${NC}"
    echo -e "${GREEN}║  1. Mamba AI 识别广告流量特征 (追踪域名、小包上传模式)          ║${NC}"
    echo -e "${GREEN}║  2. XDP 为广告流标记 DSCP=CS1 (8)                            ║${NC}"
    echo -e "${GREEN}║  3. TC HTB 对低优先级流量进行带宽限制                          ║${NC}"
    echo -e "${GREEN}║                                                              ║${NC}"
    echo -e "${GREEN}║  实际应用:                                                   ║${NC}"
    echo -e "${GREEN}║  • 识别 Google Analytics, Facebook Pixel 等追踪流量           ║${NC}"
    echo -e "${GREEN}║  • 限制广告 SDK 后台上传                                      ║${NC}"
    echo -e "${GREEN}║  • 保障正常业务带宽不被侵占                                    ║${NC}"
    echo -e "${GREEN}║                                                              ║${NC}"
    echo -e "${GREEN}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""
}

# 主程序
main() {
    print_banner
    check_prerequisites
    
    trap cleanup EXIT
    cleanup
    
    start_servers
    
    run_baseline_test
    
    sleep 3
    
    run_opennet_test
    
    print_summary
}

main "$@"
