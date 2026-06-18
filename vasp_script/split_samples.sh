#!/bin/bash
#输出当前文件夹名称
echo "当前文件夹：$(pwd)"
echo "请输入文件夹名称："
read dirname

# 确认文件夹是否存在
if [ ! -d "$dirname" ]; then
    echo "文件夹不存在：$dirname"
    exit 1
fi

# 用户输入拆分的份数
echo "请输入您想拆分的份数："
read n

# 检查输入是否为数字
re='^[0-9]+$'
if ! [[ $n =~ $re ]] ; then
   echo "错误：请输入一个数字"
   exit 1
fi

# 定义函数：获取用户输入的目录名
get_directory() {
    echo "请输入文件夹名称："
    read dirname

    if [ ! -d "$dirname" ]; then
        echo "文件夹不存在：$dirname"
        exit 1
    fi
}

# 定义函数：获取拆分的份数
get_split_number() {
    echo "请输入您想拆分的份数："
    read n

    re='^[0-9]+$'
    if ! [[ $n =~ $re ]]; then
        echo "错误：请输入一个数字"
        exit 1
    fi
}

# 调用函数获取目录和份数
get_directory
get_split_number

# 创建目标文件夹
for (( i=1; i<=n; i++ ))
do
    mkdir -p "${dirname}_${i}"
done

# 将所有子文件夹的名称读入数组，使用find命令更安全
folders=()
while IFS= read -r -d '' dir; do
    folders+=("$dir")
done < <(find "$dirname" -mindepth 1 -maxdepth 1 -type d -print0)

# 随机分配文件夹
for folder in "${folders[@]}"; do
    # 生成一个随机数来选择目标文件夹
    target=$((RANDOM % n + 1))
    mv "$folder" "${dirname}_${target}/"
    if [ $? -ne 0 ]; then
        echo "警告：无法移动文件夹 $folder 到 ${dirname}_${target}/"
    fi
done
echo "文件夹已成功拆分为 $n 份。"

