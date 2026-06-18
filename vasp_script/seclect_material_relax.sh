#!/bin/bash
source ~/.bashrc
#脚本所在位置
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 工作路径
#输出一个警告：需要在筛选材料的目录下运行
echo "警告：请在筛选材料的目录下运行脚本"
echo "警告：请在目录下运行脚本"
echo "当前目录下的文件夹名称如下："
select samples in */; do
    if [ -n "$samples" ]; then # 如果选择不为空，退出循环
        break
    else
        echo "无效选择，请重新选择"
    fi
done

samples=${samples%/}

if [ ! -d "${samples}" ]; then
    echo "samples文件夹不存在"
    exit 1
fi

echo "samples文件夹下的所有文件夹名称如下："
folders=$(find "$samples" -maxdepth 1 -mindepth 1 -type d -exec basename {} \; | tr '\n' ';' | sed 's/;$//')
echo "$folders"
read -p "请输入要处理的材料(;|all)：" materials
if [ -z "$materials" ]; then
    echo "未输入材料，退出程序"
    exit 1
elif [ "$materials" == "all" ]; then
    materials=$folders
fi
#使用分号将输入内容分隔为数组
IFS=';' read -ra materials <<< "$materials"

#当前的文件夹目录
CURRENT_DIR=$(pwd)

#样本的文件夹目录
SAMPLES_DIR="$CURRENT_DIR/$samples/"

# 检查样本文件夹是否存在
if [ ! -d "$SAMPLES_DIR" ]; then
    echo "样本文件夹不存在: $SAMPLES_DIR"
    exit 1
fi

# 函数：更新EIGF值
update_EDIFFG() {
    local ediffg=$1
    local incar_file=$2

    if [ ! -f "$incar_file" ]; then
        echo "INCAR 文件不存在: $incar_file"
        return 1
    fi

    sed -i "/^EDIFFG=/c\EDIFFG=$ediffg" "$incar_file"
}

# 函数：更新LCHARG值
change_LCHARG() {
    local lcharg=$1
    local incar_file=$2

    if [ ! -f "$incar_file" ]; then
        echo "INCAR 文件不存在: $incar_file"
        return 1
    fi

    sed -i "/^LCHARG=/c\LCHARG=$lcharg" "$incar_file"
}

# 函数：检查并控制后台任务数
check_job() {
    while true; do
        job_num=$(bjobs | wc -l)
        # 减去表头行数
        job_num=$((job_num - 1))
        if [ "$job_num" -lt 150 ]; then
            break
        fi
        echo "后台任务数 ($job_num) 超过150，等待10秒..."
        sleep 10
    done
}

# 主程序
for material in "${materials[@]}"; do
    material_path="${SAMPLES_DIR}/${material}"
    
    if [ ! -d "$material_path" ]; then
        echo "跳过不存在的材料文件夹: $material_path"
        continue
    fi

    for stack in "$material_path"/*/; do
        [ -d "$stack" ] || continue

        for grid in "$stack"/*/; do
            [ -d "$grid" ] || continue

            pushd "$grid" > /dev/null

            # 创建符号链接
            ln -sf ../../INCAR_relax INCAR

            # 删除已有的输出文件
            if ls output.* 1> /dev/null 2>&1; then
                echo "删除文件: $(ls output*)"
                rm output.*
            fi

            # 提交VASP作业
            material_name=$(basename "$material_path")
            grid_name=$(basename "$grid")
            grid_name_sanitized=$(echo "$grid_name" | tr -cd '[:alnum:]')

            check_job
            wsy_vasp "${material_name}-${grid_name_sanitized}" 24
            #将路径写到运行目录下的run_{time}.txt
            echo "$grid" >> "run_$(date +%Y%m%d%H%M%S).txt"
            sleep 1

            echo "完成: ${material_name}-${grid_name}"

            popd > /dev/null
        done
    done
done
