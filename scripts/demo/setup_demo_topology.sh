#!/bin/bash
# ============================================================
# OpenNet-Pilot 演示网络拓扑创建脚本
# 
# 功能：在单台 OpenEuler 主机上创建虚拟网络拓扑，模拟真实网关场景
#
# 拓扑结构:
#   ┌─────────┐     ┌─────────────┐     ┌─────────────┐
#   │ client  │────▶│   Gateway   │────▶│   server    │
#   │ (netns) │     │ (主机/XDP)  │     │  (netns)    │
#   │10.0.1.2 │◀────│             │◀────│ 10.0.2.2    │
#   └─────────┘     └─────────────┘     └─────────────┘
#       veth-c           br0              veth-s
#
# 使用方法:
#   sudo ./setup_demo_topology.sh create   # 创建拓扑
#   sudo ./setup_demo_topology.sh destroy  # 销毁拓扑
#   sudo ./setup_demo_topology.sh status   # 查看状态
#
# SPDX-License-Identifier: GPL-2.0
# ============================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 网络配置
BRIDGE="br-opennet"
CLIENT_NS="client"
SERVER_NS="server"
ATTACKER_NS="attacker"

CLIENT_VETH="veth-c"
CLIENT_VETH_PEER="veth-c-br"
SERVER_VETH="veth-s"
SERVER_VETH_PEER="veth-s-br"
ATTACKER_VETH="veth-a"
ATTACKER_VETH_PEER="veth-a-br"

CLIENT_IP="10.0.1.2/24"
SERVER_IP="10.0.2.2/24"
ATTACKER_IP="10.0.3.2/24"
GATEWAY_IP_CLIENT="10.0.1.1/24"
GATEWAY_IP_SERVER="10.0.2.1/24"
GATEWAY_IP_ATTACKER="10.0.3.1/24"

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[OK]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

check_root() {
    if [[ $EUID -ne 0 ]]; then
        log_error "此脚本需要 root 权限运行"
        echo "请使用: sudo $0 $1"
        exit 1
    fi
}

create_topology() {
    log_info "=============================================="
    log_info "创建 OpenNet-Pilot 演示网络拓扑"
    log_info "=============================================="
    
    # 1. 创建网络命名空间
    log_info "创建网络命名空间..."
    ip netns add $CLIENT_NS 2>/dev/null || log_warn "$CLIENT_NS 已存在"
    ip netns add $SERVER_NS 2>/dev/null || log_warn "$SERVER_NS 已存在"
    ip netns add $ATTACKER_NS 2>/dev/null || log_warn "$ATTACKER_NS 已存在"
    log_success "网络命名空间创建完成"
    
    # 2. 创建 veth 对
    log_info "创建虚拟网卡对..."
    ip link add $CLIENT_VETH type veth peer name $CLIENT_VETH_PEER 2>/dev/null || true
    ip link add $SERVER_VETH type veth peer name $SERVER_VETH_PEER 2>/dev/null || true
    ip link add $ATTACKER_VETH type veth peer name $ATTACKER_VETH_PEER 2>/dev/null || true
    log_success "虚拟网卡对创建完成"
    
    # 3. 将 veth 一端移入命名空间
    log_info "配置网络命名空间..."
    ip link set $CLIENT_VETH netns $CLIENT_NS
    ip link set $SERVER_VETH netns $SERVER_NS
    ip link set $ATTACKER_VETH netns $ATTACKER_NS
    
    # 4. 配置命名空间内的网卡
    ip netns exec $CLIENT_NS ip addr add $CLIENT_IP dev $CLIENT_VETH
    ip netns exec $CLIENT_NS ip link set $CLIENT_VETH up
    ip netns exec $CLIENT_NS ip link set lo up
    ip netns exec $CLIENT_NS ip route add default via 10.0.1.1
    
    ip netns exec $SERVER_NS ip addr add $SERVER_IP dev $SERVER_VETH
    ip netns exec $SERVER_NS ip link set $SERVER_VETH up
    ip netns exec $SERVER_NS ip link set lo up
    ip netns exec $SERVER_NS ip route add default via 10.0.2.1
    
    ip netns exec $ATTACKER_NS ip addr add $ATTACKER_IP dev $ATTACKER_VETH
    ip netns exec $ATTACKER_NS ip link set $ATTACKER_VETH up
    ip netns exec $ATTACKER_NS ip link set lo up
    ip netns exec $ATTACKER_NS ip route add default via 10.0.3.1
    log_success "命名空间网络配置完成"
    
    # 5. 配置主机端（网关）
    log_info "配置网关..."
    ip addr add $GATEWAY_IP_CLIENT dev $CLIENT_VETH_PEER 2>/dev/null || true
    ip addr add $GATEWAY_IP_SERVER dev $SERVER_VETH_PEER 2>/dev/null || true
    ip addr add $GATEWAY_IP_ATTACKER dev $ATTACKER_VETH_PEER 2>/dev/null || true
    
    ip link set $CLIENT_VETH_PEER up
    ip link set $SERVER_VETH_PEER up
    ip link set $ATTACKER_VETH_PEER up
    
    # 6. 启用 IP 转发
    log_info "启用 IP 转发..."
    sysctl -w net.ipv4.ip_forward=1 > /dev/null
    log_success "IP 转发已启用"
    
    # 7. 添加路由
    log_info "配置路由..."
    ip route add 10.0.1.0/24 dev $CLIENT_VETH_PEER 2>/dev/null || true
    ip route add 10.0.2.0/24 dev $SERVER_VETH_PEER 2>/dev/null || true
    ip route add 10.0.3.0/24 dev $ATTACKER_VETH_PEER 2>/dev/null || true
    log_success "路由配置完成"
    
    echo ""
    log_info "=============================================="
    log_success "🎉 演示网络拓扑创建成功！"
    log_info "=============================================="
    echo ""
    echo "网络拓扑:"
    echo "  Client  (10.0.1.2) ◀──▶ Gateway ◀──▶ Server   (10.0.2.2)"
    echo "                           ▲"
    echo "                           │"
    echo "                     Attacker (10.0.3.2)"
    echo ""
    echo "测试连通性:"
    echo "  ip netns exec client ping -c 2 10.0.2.2"
    echo "  ip netns exec server ping -c 2 10.0.1.2"
    echo ""
    echo "进入命名空间:"
    echo "  ip netns exec client bash"
    echo "  ip netns exec server bash"
    echo "  ip netns exec attacker bash"
    echo ""
}

destroy_topology() {
    log_info "=============================================="
    log_info "销毁演示网络拓扑"
    log_info "=============================================="
    
    # 删除命名空间（会自动删除其中的 veth）
    log_info "删除网络命名空间..."
    ip netns del $CLIENT_NS 2>/dev/null || true
    ip netns del $SERVER_NS 2>/dev/null || true
    ip netns del $ATTACKER_NS 2>/dev/null || true
    
    # 删除剩余的 veth
    log_info "清理虚拟网卡..."
    ip link del $CLIENT_VETH_PEER 2>/dev/null || true
    ip link del $SERVER_VETH_PEER 2>/dev/null || true
    ip link del $ATTACKER_VETH_PEER 2>/dev/null || true
    
    log_success "🧹 演示网络拓扑已清理"
}

show_status() {
    log_info "=============================================="
    log_info "演示网络拓扑状态"
    log_info "=============================================="
    
    echo ""
    echo "网络命名空间:"
    ip netns list
    
    echo ""
    echo "网关接口:"
    ip -br addr show | grep -E "veth|br-"
    
    echo ""
    echo "连通性测试:"
    echo -n "  Client → Server: "
    if ip netns exec $CLIENT_NS ping -c 1 -W 1 10.0.2.2 &>/dev/null; then
        echo -e "${GREEN}OK${NC}"
    else
        echo -e "${RED}FAIL${NC}"
    fi
    
    echo -n "  Server → Client: "
    if ip netns exec $SERVER_NS ping -c 1 -W 1 10.0.1.2 &>/dev/null; then
        echo -e "${GREEN}OK${NC}"
    else
        echo -e "${RED}FAIL${NC}"
    fi
}

# 主程序
case "$1" in
    create)
        check_root "$1"
        create_topology
        ;;
    destroy)
        check_root "$1"
        destroy_topology
        ;;
    status)
        show_status
        ;;
    *)
        echo "OpenNet-Pilot 演示网络拓扑管理脚本"
        echo ""
        echo "用法: $0 {create|destroy|status}"
        echo ""
        echo "命令:"
        echo "  create   - 创建虚拟网络拓扑"
        echo "  destroy  - 销毁虚拟网络拓扑"
        echo "  status   - 查看拓扑状态"
        exit 1
        ;;
esac
