#!/bin/bash

# 加载环境变量
source ~/.bashrc

# 定义脚本目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 显示菜单函数
show_menu() {
    echo "==============================="
    echo "        Shell 脚本菜单         "
    echo "==============================="
    echo "1. 创建输入文件（select_creat_input.sh）"
    echo "2. 分割样本（split_samples.sh）"
    echo "3. 设置材料并松弛（seclect_material_relax.sh）"
    echo "4. 计算单层能量（cal_0-energy.sh）"
    echo "5. 检查是否完成（check_finished.sh）"
    echo "6. 更新INCAR文件（INCAR_relax）"
    echo "7. 更新INCAR文件（INCAR）"
    echo "8. 退出"
    echo "==============================="
}

# 处理用户选择
read_choice() {
    read -p "请输入您的选择 [1-8]: " choice 
    case $choice in
        1)
            echo "运行：创建输入文件（select_creat_input.sh）"
            bash "${SCRIPT_DIR}/select_creat_input.sh"
            ;;
        2)
            echo "运行：分割样本（split_samples.sh）"
            bash "${SCRIPT_DIR}/split_samples.sh"
            ;;
        3)
            echo "运行：设置材料并松弛（seclect_material_relax.sh）"
            bash "${SCRIPT_DIR}/seclect_material_relax.sh"
            ;;
        4)
            echo "运行：计算0能量（cal_0-energy.sh）"
            bash "${SCRIPT_DIR}/cal_0-energy.sh"
            ;;
        5)
            echo "运行：检查是否完成（check_finished.sh）"
            bash "${SCRIPT_DIR}/check_finished.sh"
            ;;
        6)
            echo "运行：更新INCAR文件（INCAR_relax）"
            # 假设有对应的脚本或功能
            ;;
        7)
            echo "运行：更新INCAR文件（INCAR）"
            # 假设有对应的脚本或功能
            ;;
        8)
            echo "退出程序。"
            exit 0
            ;;
        *)
            echo "无效的选择，请输入1-8之间的数字。"
            ;;
    esac
}

# 主循环
while true; do
    show_menu
    read_choice
    echo ""
done