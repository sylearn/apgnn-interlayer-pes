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
    count=0
    for stack in "$material_path"/*/; do
        [ -d "$stack" ] || continue

        for grid in "$stack"/*/; do
            [ -d "$grid" ] || continue

            pushd "$grid" > /dev/null
            if [ ! -f "INCAR" ]; then
                # 创建符号链接
                ln -sf ../../INCAR_relax INCAR
            fi
            #获取材料名称和网格名称
            material_name=$(basename "$material_path")
            grid_name=$(basename "$grid")
            grid_name_sanitized=$(echo "$grid_name" | tr -cd '[:alnum:]') #只保留字母和数字
            #如果只有四个文件：INCAR,POSCAR,POTCAR,KPOINTS，则提交VASP作业
            if [ "$(ls -1 | wc -l)" -eq 4 ]; then

                check_job
                wsy_vasp "${material_name}-${grid_name_sanitized}" 24
                count=$((count + 1))
                #将路径写到运行目录下的run_{time}.txt
                echo "提交: ${material_name}-${grid_name_sanitized}，此前未提交"
                sleep 1
            fi
            #如果OSZICAR是空文件.-s检查文件是否为空：如果文件存在且大小不为零则返回真
            if [ ! -s "OSZICAR" ]; then  
                echo "OSZICAR存在,但是空文件，说明运算失败需要重新算"
                #删除output开头的文件
                rm -f output*
                #重新提交VASP作业
                check_job
                wsy_vasp "${material_name}-${grid_name_sanitized}" 24
                count=$((count + 1))
                continue
            fi

            if [ -f "OSZICAR" ]; then
                #最后一行应该是：1 F= -.18450145E+02 E0= -.18450145E+02  d E =-.160058E-13 类似这样
                #倒数第二行：DAV:  22    -0.178820894095E+02   -0.11534E-06   -0.35395E-09   330   0.193E-04 检查第（这里是 -0.11534E-06）是否小于1E-5
                last_2_line=$(tail -n 2 OSZICAR) #倒数第二行
                if [[ $last_2_line == *"DAV:"* ]]; then
                    dE=$(echo $last_2_line | awk '{print $4}') #第四列
                    if (( $(echo "$dE < 0.00001" | bc -l) )); then
                        echo "完成: ${material_name}-${grid_name}的计算"
                        continue
                    fi
                fi
            fi
            #如果走到这里，说明计算出错
            echo "计算出错: ${grid}" >> "error_$(date +%Y%m%d%H%M%S).txt"

            popd > /dev/null
        done
    done
done
echo "总共提交 $count 个计算"