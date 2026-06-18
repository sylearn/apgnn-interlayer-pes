import os
import shutil
from typing import List
from tqdm import tqdm
import logging
import argparse

from dotenv import load_dotenv

load_dotenv()
# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s') # 配置日志，输出到控制台

def read_folder_names(file_path: str) -> List[str]:
    """
    从文件中读取文件夹名称列表。

    Args:
        file_path (str): 包含文件夹名称的文件路径。

    Returns:
        List[str]: 文件夹名称列表。
    """
    try:
        with open(file_path, 'r') as file:
            return [line.strip() for line in file if line.strip()]
    except IOError as e:
        logging.error(f"无法读取文件 '{file_path}': {e}")
        return []

def copy_folder(source: str, target: str) -> None:
    """
    复制单个文件夹。

    Args:
        source (str): 源文件夹路径。
        target (str): 目标文件夹路径。
    """
    try:
        shutil.copytree(source, target, dirs_exist_ok=True)
    except shutil.Error as e:
        logging.warning(f"复制文件夹 '{source}' 到 '{target}' 时发生错误: {e}")
    except OSError as e:
        logging.error(f"复制文件夹 '{source}' 到 '{target}' 时发生操作系统错误: {e}")

def copy_folders(source_path: str, target_path: str, folder_names: List[str]) -> None:
    """
    复制多个文件夹。

    Args:
        source_path (str): 源路径。
        target_path (str): 目标路径。
        folder_names (List[str]): 要复制的文件夹名称列表。
    """
    os.makedirs(target_path, exist_ok=True)

    for folder_name in tqdm(folder_names, desc="复制文件夹"):
        source_folder = os.path.join(source_path, folder_name)
        target_folder = os.path.join(target_path, folder_name)

        if os.path.exists(source_folder):
            copy_folder(source_folder, target_folder)
        else:
            logging.warning(f"文件夹 '{folder_name}' 在 '{source_path}' 中未找到。")

def main_copy(data_path: str, sampled_data_path: str, folder_names_file: str) -> None:
    """
    主函数，用于执行文件夹复制操作。

    Args:
        data_path (str): 源数据路径。
        sampled_data_path (str): 采样数据目标路径。
        folder_names_file (str): 包含要复制的文件夹名称的文件路径。
    """
    folder_names = read_folder_names(folder_names_file)
    if not folder_names:
        logging.error("没有找到要复制的文件夹名称。程序终止。")
        return

    copy_folders(data_path, sampled_data_path, folder_names)
    logging.info(f"完成复制到 {sampled_data_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="采样材料结构并复制文件夹。"
    )
    parser.add_argument('--data_path', type=str, required=True, help='源数据路径')
    parser.add_argument('--sampled_path', type=str, required=True, help='采样数据保存路径')
    parser.add_argument('--folder_file', type=str, required=True, help='包含材料名称的文件路径')
    args = parser.parse_args() # 解析命令行参数
    
    data_path = args.data_path
    sampled_data_path = args.sampled_path
    folder_names_file = args.folder_file
    
    main_copy(data_path, sampled_data_path, folder_names_file)
