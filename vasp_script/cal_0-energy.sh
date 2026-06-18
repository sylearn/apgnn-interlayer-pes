#!/bin/bash
source ~/.bashrc
#当前所在位置
current_path=$(pwd)
#脚本所在位置
script_path=$(cd "$(dirname "$0")"; pwd)
#防止任务溢出
check_job() {
#keep the number of jobs < 200
bjobs > .temp.pol
job_num=$(wc -l < .temp.pol)
while [ $job_num -gt 150 ]
do
echo "Job number is greater than 150. Sleeping for 10 seconds..."
sleep 10
bjobs > .temp.pol
job_num=$(wc -l < .temp.pol)
done
rm .temp.pol
}

# 提示用户输入文件夹名称
#输出一个警告：需要在筛选材料的目录下运行
echo "警告：请在筛选材料的目录下运行脚本"
echo "警告：请在目录下运行脚本"
echo "警告：请在筛选材料的目录下运行脚本,选择文件夹：sampled_filter_material。"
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

# 分号分隔
IFS=';' read -ra material_array <<< "$materials"


for folder in "${material_array[@]}"; do
    # 构建材料文件夹路径
    folder_path="${current_path}/${samples}/${folder}"
    echo "当前目录: ${folder_path}"
    # 检查是否为文件夹
    if [[ ! -d "$folder_path" ]]; then
        echo "路径 '${folder_path}' 不是文件夹"
        continue
    fi

    # 进入材料目录并新建 energy_0 文件夹
    pushd "${folder_path}" > /dev/null 
    #检查是否存在energy_0文件夹。若存在询问是否删除
    if [ -d "energy_0" ]; then
        read -p "energy_0 文件夹已存在，是否删除？(y/n): " choice
        if [ "$choice" == "y" ]; then
            rm -rf energy_0
        else
            echo "退出程序"
            exit 1
        fi
    fi
    mkdir -p energy_0
    # 创建软链接和复制 INCAR_relax
    ln -s ../POSCAR energy_0/POSCAR
    cp $script_path/INCAR_relax energy_0/INCAR

    # 进入 energy_0 文件夹
    pushd energy_0 > /dev/null

    # 创建 TEMP 文件
    cat > TEMP <<EOF
102
2
0.04
EOF
    # 使用 vaspkit 处理 KPOINTS
    vaspkit < TEMP
    rm TEMP

    # 检查当前作业数
    check_job

    # 提交 VASP 计算
    wsy_vasp "${folder_path}" 24
    sleep 1

    # 返回上级目录
    popd > /dev/null
    popd > /dev/null
done

