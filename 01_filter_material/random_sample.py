import os
import random
from typing import List, Optional
from dotenv import load_dotenv
from utils.utils import dir_name
import argparse

# 加载环境变量
load_dotenv()

class FolderSampler:
    """
    用于对文件夹进行随机采样的类。
    """

    def __init__(self, folder_path: str, sample_ratio: float, random_seed: int = 42):
        """
        初始化 FolderSampler 实例。

        Args:
            folder_path (str): 要采样的父文件夹路径。
            sample_ratio (float): 采样比例，范围为0到1。
            random_seed (int, optional): 随机种子，用于确保结果可重现。默认为42。

        Raises:
            ValueError: 如果采样比例无效或文件夹不存在。
        """
        self.folder_path = folder_path
        self.sample_ratio = sample_ratio
        self.random_seed = random_seed

        self._validate_inputs()
        random.seed(self.random_seed)

    def _validate_inputs(self) -> None:
        """
        验证输入参数的有效性。

        Raises:
            ValueError: 如果采样比例无效或文件夹不存在。
        """
        if not 0 <= self.sample_ratio <= 1:
            raise ValueError("采样比例必须在0到1之间。")
        
        if not os.path.exists(self.folder_path):
            raise ValueError(f"文件夹 '{self.folder_path}' 不存在。")

    def sample_subfolders(self) -> List[str]:
        """
        从给定文件夹中随机采样子文件夹。

        Returns:
            List[str]: 采样得到的子文件夹路径列表。
        """
        subfolders = [f.path for f in os.scandir(self.folder_path) if f.is_dir()]
        sample_size = int(len(subfolders) * self.sample_ratio)
        return random.sample(subfolders, sample_size)

    @staticmethod
    def save_sampled_folders(folders: List[str], output_file: str) -> None:
        """
        将采样得到的文件夹列表保存到文件中。

        Args:
            folders (List[str]): 采样得到的文件夹路径列表。
            output_file (str): 输出文件的路径。
        """
        with open(output_file, 'w') as f:
            for folder in folders:
                f.write(f"{os.path.basename(folder)}\n")

def main():
    parser = argparse.ArgumentParser(
        description="随机采样子文件夹。"
    )
    parser.add_argument('--sample_ratio', type=float, default=1.0, help='采样比例（默认100%）。')
    parser.add_argument('--output_file', type=str, required=True, help='采样结果保存文件。')
    args = parser.parse_args()
    
    sample_ratio = args.sample_ratio
    output_file = args.output_file
    folder_path = os.getenv("FILTER_MATERIAL_PATH")  # 保持使用环境变量或根据需要修改
    
    sampler = FolderSampler(folder_path, sample_ratio)
    sampled_folders = sampler.sample_subfolders()
    FolderSampler.save_sampled_folders(sampled_folders, output_file)
    print(f"采样完成！\n采样比例为{sample_ratio},采样材料数为{len(sampled_folders)}")
    print(f"采样结果已保存到{output_file}")

if __name__ == "__main__":
    main()
