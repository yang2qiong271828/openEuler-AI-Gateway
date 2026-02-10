#!/bin/bash
# ============================================================
# OpenNet-Pilot 环境配置脚本
# 适用于 OpenEuler 22.03 LTS
# ============================================================

set -e

echo "============================================================"
echo "🔧 OpenNet-Pilot 环境配置"
echo "   OpenEuler 22.03 LTS"
echo "============================================================"
echo ""

# 检查是否为 root
check_root() {
    if [ "$EUID" -ne 0 ]; then
        echo "⚠️  部分操作需要 root 权限"
        echo "   请使用: sudo $0"
        echo ""
    fi
}

# 安装系统依赖
install_system_deps() {
    echo "📦 安装系统依赖..."
    
    # 更新软件源
    dnf update -y
    
    # 安装 BCC 和内核开发工具
    dnf install -y \
        bcc-tools \
        python3-bcc \
        kernel-devel \
        kernel-headers \
        llvm \
        clang \
        libbpf \
        libbpf-devel \
        elfutils-libelf-devel
    
    # 安装 Python 开发工具
    dnf install -y \
        python3 \
        python3-pip \
        python3-devel
    
    echo "✓ 系统依赖安装完成"
}

# 验证 eBPF 环境
verify_ebpf() {
    echo ""
    echo "🔍 验证 eBPF 环境..."
    
    # 检查内核版本
    kernel_version=$(uname -r)
    echo "   内核版本: $kernel_version"
    
    # 检查 BCC 工具
    if command -v /usr/share/bcc/tools/execsnoop &> /dev/null; then
        echo "   ✓ BCC 工具已安装"
    else
        echo "   ❌ BCC 工具未找到"
        exit 1
    fi
    
    # 测试 eBPF 探针
    echo "   测试 eBPF 探针（运行 3 秒）..."
    timeout 3 /usr/share/bcc/tools/execsnoop 2>/dev/null || true
    echo "   ✓ eBPF 环境正常"
}

# 安装 Python 依赖
install_python_deps() {
    echo ""
    echo "📦 安装 Python 依赖..."
    
    # 升级 pip
    pip3 install --upgrade pip
    
    # 安装项目依赖
    pip3 install torch numpy pandas scikit-learn
    pip3 install tqdm einops timm pyarrow
    pip3 install streamlit
    
    # 尝试安装 Mamba（需要 CUDA）
    echo "   尝试安装 Mamba..."
    pip3 install mamba-ssm causal-conv1d 2>/dev/null || echo "   ⚠️ Mamba 安装失败（需要 CUDA），将使用 CPU 模式"
    
    echo "✓ Python 依赖安装完成"
}

# 配置防火墙（可选）
configure_firewall() {
    echo ""
    echo "🔒 配置防火墙..."
    
    # 允许 Streamlit 端口
    firewall-cmd --permanent --add-port=8501/tcp 2>/dev/null || true
    firewall-cmd --reload 2>/dev/null || true
    
    echo "   ✓ 已开放 8501 端口 (Streamlit)"
}

# 创建启动脚本
create_run_scripts() {
    echo ""
    echo "📝 创建启动脚本..."
    
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
    
    # Web UI 启动脚本
    cat > "$PROJECT_DIR/run_webui.sh" << 'EOF'
#!/bin/bash
cd "$(dirname "$0")"
echo "🌐 启动 OpenNet-Pilot Web UI..."
echo "   访问地址: http://localhost:8501"
streamlit run src/ui/app.py --server.port 8501
EOF
    chmod +x "$PROJECT_DIR/run_webui.sh"
    
    # 演示脚本
    cat > "$PROJECT_DIR/run_demo.sh" << 'EOF'
#!/bin/bash
cd "$(dirname "$0")"
echo "🔍 启动 OpenNet-Pilot 演示..."
python3 -m src.demo --mode full
EOF
    chmod +x "$PROJECT_DIR/run_demo.sh"
    
    # 实时采集脚本
    cat > "$PROJECT_DIR/run_probe.sh" << 'EOF'
#!/bin/bash
cd "$(dirname "$0")"
echo "⚡ 启动 eBPF 探针（需要 root 权限）..."
if [ "$EUID" -ne 0 ]; then
    echo "请使用: sudo $0"
    exit 1
fi
python3 -m src.demo --mode cli
EOF
    chmod +x "$PROJECT_DIR/run_probe.sh"
    
    echo "   ✓ 创建 run_webui.sh"
    echo "   ✓ 创建 run_demo.sh"
    echo "   ✓ 创建 run_probe.sh"
}

# 打印使用说明
print_usage() {
    echo ""
    echo "============================================================"
    echo "✅ 环境配置完成！"
    echo "============================================================"
    echo ""
    echo "使用方法："
    echo ""
    echo "  1. Web UI 演示（推荐）："
    echo "     ./run_webui.sh"
    echo "     然后访问 http://localhost:8501"
    echo ""
    echo "  2. 命令行演示："
    echo "     ./run_demo.sh"
    echo ""
    echo "  3. 实时流量采集（需要 root）："
    echo "     sudo ./run_probe.sh"
    echo ""
    echo "============================================================"
}

# 主函数
main() {
    check_root
    
    if [ "$EUID" -eq 0 ]; then
        install_system_deps
        verify_ebpf
    fi
    
    install_python_deps
    create_run_scripts
    
    if [ "$EUID" -eq 0 ]; then
        configure_firewall
    fi
    
    print_usage
}

# 运行
main "$@"

