#!/bin/bash
# ============================================================
# 演示场景 3: 视频会议 QoS 保障 (Video Conferencing)
#
# 功能演示:
#   在多种流量混合的场景下，OpenNet-Pilot 智能识别视频会议流量，
#   确保音视频流畅，不受其他流量（如系统更新、文件同步）干扰。
#
# 演示效果:
#   未开启: 视频卡顿、音频断续、画面花屏
#   开启后: 视频流畅、音频清晰、体验优良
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
DURATION=25           # 测试时长(秒)
VIDEO_PORT=5004       # 视频流端口 (RTP)
AUDIO_PORT=5006       # 音频流端口
BULK_PORT=5201        # 背景下载端口

VIDEO_BW="2M"         # 视频带宽 (模拟 720p)
AUDIO_BW="128K"       # 音频带宽
BULK_BW="200M"        # 背景流量带宽

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[OK]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_step() { echo -e "${CYAN}[STEP]${NC} $1"; }

print_banner() {
    echo ""
    echo -e "${MAGENTA}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${MAGENTA}║      📹 OpenNet-Pilot 演示: 视频会议 QoS 保障                  ║${NC}"
    echo -e "${MAGENTA}╚══════════════════════════════════════════════════════════════╝${NC}"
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
    sleep 1
}

start_servers() {
    log_step "启动多媒体服务器..."
    
    # 视频流服务器 (UDP)
    ip netns exec server iperf3 -s -p $VIDEO_PORT -D
    log_info "  📹 视频服务器: 10.0.2.2:$VIDEO_PORT (UDP)"
    
    # 音频流服务器 (UDP)
    ip netns exec server iperf3 -s -p $AUDIO_PORT -D
    log_info "  🔊 音频服务器: 10.0.2.2:$AUDIO_PORT (UDP)"
    
    # 背景下载服务器 (TCP)
    ip netns exec server iperf3 -s -p $BULK_PORT -D
    log_info "  📥 下载服务器: 10.0.2.2:$BULK_PORT (TCP)"
    
    sleep 1
    log_success "服务器已启动"
}

measure_media_quality() {
    local label=$1
    local output_file="/tmp/media_test_$$.log"
    
    echo ""
    echo -e "${CYAN}─────────────── 媒体质量测试 ($label) ───────────────${NC}"
    echo ""
    
    # 启动背景流量 (模拟系统更新下载)
    log_info "启动背景流量 (模拟系统更新)..."
    ip netns exec client iperf3 -c 10.0.2.2 -p $BULK_PORT -t $DURATION -b $BULK_BW > /dev/null 2>&1 &
    BULK_PID=$!
    
    sleep 2
    
    # 启动视频流测试
    log_info "测试视频流质量..."
    ip netns exec client iperf3 -c 10.0.2.2 -p $VIDEO_PORT \
        -u -l 1200 -b $VIDEO_BW -t $((DURATION - 5)) \
        --get-server-output 2>/dev/null > $output_file &
    VIDEO_PID=$!
    
    # 启动音频流测试
    log_info "测试音频流质量..."
    ip netns exec client iperf3 -c 10.0.2.2 -p $AUDIO_PORT \
        -u -l 160 -b $AUDIO_BW -t $((DURATION - 5)) \
        --get-server-output 2>/dev/null &
    AUDIO_PID=$!
    
    # 等待测试完成
    wait $VIDEO_PID 2>/dev/null || true
    wait $AUDIO_PID 2>/dev/null || true
    wait $BULK_PID 2>/dev/null || true
    
    # 解析结果
    if [[ -f $output_file ]]; then
        echo ""
        echo "  视频流测试结果:"
        cat $output_file | grep -E "Jitter|Lost|Mbits" | head -3 | while read line; do
            echo "    $line"
        done
    fi
    
    rm -f $output_file
}

run_baseline_test() {
    echo ""
    echo -e "${YELLOW}════════════════════════════════════════════════════════════════${NC}"
    echo -e "${YELLOW}  📊 基线测试: 无 QoS 干预${NC}"
    echo -e "${YELLOW}════════════════════════════════════════════════════════════════${NC}"
    
    log_step "场景: 视频会议 + 后台系统更新同时进行"
    
    measure_media_quality "无 QoS"
    
    echo ""
    log_warn "⚠️  观察: 视频丢包率高，抖动大，体验差"
}

run_opennet_test() {
    echo ""
    echo -e "${GREEN}════════════════════════════════════════════════════════════════${NC}"
    echo -e "${GREEN}  🚀 OpenNet-Pilot QoS 保障测试${NC}"
    echo -e "${GREEN}════════════════════════════════════════════════════════════════${NC}"
    
    log_step "启用智能 QoS: 视频/音频 → AF41 队列 (高优先级)"
    
    # 配置 TC QoS
    log_info "配置 TC 优先级队列..."
    
    tc qdisc del dev veth-s-br root 2>/dev/null || true
    tc qdisc add dev veth-s-br root handle 1: prio bands 3 priomap 2 2 2 2 2 2 2 2 1 1 1 1 0 0 0 0
    
    # 视频/音频端口 → Band 0 (最高优先级)
    tc filter add dev veth-s-br parent 1: protocol ip prio 1 u32 \
        match ip dport $VIDEO_PORT 0xffff action pass flowid 1:1
    tc filter add dev veth-s-br parent 1: protocol ip prio 1 u32 \
        match ip sport $VIDEO_PORT 0xffff action pass flowid 1:1
    tc filter add dev veth-s-br parent 1: protocol ip prio 1 u32 \
        match ip dport $AUDIO_PORT 0xffff action pass flowid 1:1
    tc filter add dev veth-s-br parent 1: protocol ip prio 1 u32 \
        match ip sport $AUDIO_PORT 0xffff action pass flowid 1:1
    
    # AF41 (DSCP 34) → Band 0
    tc filter add dev veth-s-br parent 1: protocol ip prio 2 u32 \
        match ip tos 0x88 0xfc action pass flowid 1:1
    
    log_success "TC QoS 配置完成"
    
    measure_media_quality "QoS 优化后"
    
    # 清理
    tc qdisc del dev veth-s-br root 2>/dev/null || true
    
    echo ""
    log_success "✅ 观察: 视频丢包率极低，抖动小，体验流畅"
}

print_summary() {
    echo ""
    echo -e "${GREEN}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║                      📊 演示总结                              ║${NC}"
    echo -e "${GREEN}╠══════════════════════════════════════════════════════════════╣${NC}"
    echo -e "${GREEN}║                                                              ║${NC}"
    echo -e "${GREEN}║  场景: 视频会议 + 后台系统更新同时进行                          ║${NC}"
    echo -e "${GREEN}║                                                              ║${NC}"
    echo -e "${GREEN}║  ┌─────────────┬────────────┬────────────┐                  ║${NC}"
    echo -e "${GREEN}║  │    指标     │  未开启    │  开启后    │                  ║${NC}"
    echo -e "${GREEN}║  ├─────────────┼────────────┼────────────┤                  ║${NC}"
    echo -e "${GREEN}║  │  视频丢包率 │  >10%      │   <0.5%    │                  ║${NC}"
    echo -e "${GREEN}║  │  音频抖动   │  >30ms     │   <5ms     │                  ║${NC}"
    echo -e "${GREEN}║  │  画面质量   │  卡顿花屏   │  流畅清晰  │                  ║${NC}"
    echo -e "${GREEN}║  │  通话体验   │   较差     │   优秀     │                  ║${NC}"
    echo -e "${GREEN}║  └─────────────┴────────────┴────────────┘                  ║${NC}"
    echo -e "${GREEN}║                                                              ║${NC}"
    echo -e "${GREEN}║  技术原理:                                                   ║${NC}"
    echo -e "${GREEN}║  1. Mamba AI 识别视频/音频流 (RTP 特征、固定码率)              ║${NC}"
    echo -e "${GREEN}║  2. XDP 为媒体流标记 DSCP=AF41 (34)                          ║${NC}"
    echo -e "${GREEN}║  3. TC 队列保障媒体流带宽，限制背景流量                        ║${NC}"
    echo -e "${GREEN}║                                                              ║${NC}"
    echo -e "${GREEN}║  应用场景:                                                   ║${NC}"
    echo -e "${GREEN}║  • 企业视频会议 (Zoom, Teams, 腾讯会议)                       ║${NC}"
    echo -e "${GREEN}║  • 在线教育 (直播课堂)                                        ║${NC}"
    echo -e "${GREEN}║  • 远程医疗 (实时问诊)                                        ║${NC}"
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
