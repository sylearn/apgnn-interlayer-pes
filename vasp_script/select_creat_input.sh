#!/bin/bash
source ~/.bashrc
#脚本的绝对路径，是指脚本所在目录
path_INCAR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# 创建KPOINTS的函数
create_kpoints() {
    cat > temp <<EOF
102
2
0.04
EOF
    vaspkit < temp
    rm temp
}

# 设置材料环境的函数
setup_material() {
    local material=$1
    pushd "$material" > /dev/null # 进入材料文件夹

    # 删除现有的POTCAR
    if [ -e POTCAR ]; then
        rm POTCAR
    fi

    # 创建KPOINTS
    create_kpoints
    rm INCAR

    # 创建POTCAR
    mv POTCAR POTCAR_1
    cat POTCAR_1 POTCAR_1 > POTCAR
    rm POTCAR_1
    # 创建INCAR,从脚本所在位置的INCAR_relax文件复制
    cp "$path_INCAR/INCAR_relax" INCAR_relax

    for stack in "${material}"/*/; do
        [ -d "${stack}" ] || continue
        for grid in "${stack}"/*/; do
            [ -d "${grid}" ] || continue
            pushd "$grid" > /dev/null

            # 删除以output开头的文件
            rm -f output*

            # 创建软连接
            ln -sf ../../KPOINTS KPOINTS
            ln -sf ../../POTCAR POTCAR
            material_name=${material%/}
            grid_name=${grid%/}
            echo "完成 ${material_name##*/}-${grid_name##*/}"
            popd > /dev/null
        done
    done
    popd > /dev/null
}

# 工作路径
#输出一个警告：需要在筛选材料后的目录下运行
echo "警告：请在 FILTER_MATERIAL_PATH 文件夹所在的目录下运行脚本（你能看到他的位置）"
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
IFS=';' read -ra material_array <<< "$materials"
samples=$(pwd)/"$samples"/

# 遍历并设置每个材料
for material in "${material_array[@]}"; do
    if [ -d "${samples}/${material}" ]; then
        setup_material "${samples}/${material}"
    else
        echo "材料文件夹不存在: ${samples}/${material}"
    fi
done
