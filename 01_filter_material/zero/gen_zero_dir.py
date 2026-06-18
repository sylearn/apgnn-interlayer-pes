import os
import platform
import shutil
from dotenv import load_dotenv

load_dotenv()
"""
功能：
在path下新建文件夹zero_point_energy，将path目录下文件夹复制到zero_point_energy中
也可以选择：SAMPLE_FILTER_MATERIAL_PATH，这个是采样过后的材料，数量范围更小。
如果希望计算所有种类材料的零点能，则控制筛选材料（filter_data.py）的范围，然后运行本脚本。
"""

def gen_zero_dir(filter_path=os.environ.get("FILTER_MATERIAL_PATH")):
    # filter_path 的零点能目录为filter_path同级目录下的zero_point_energy文件夹
    zero_point_energy_path = os.path.join(os.path.dirname(filter_path), "zero_point_energy")
    print(f"zero_point_energy_path: {zero_point_energy_path}")
    #新建文件夹zero_point_energy
    os.makedirs(zero_point_energy_path, exist_ok=True)
    print(f"创建目标文件夹: {zero_point_energy_path}")

    #复制filter_path目录下的子文件夹到zero_point_energy中
    
    total_copied = 0
    
    # 如果FILTER_MATERIAL_PATH目录存在，复制其中的子文件夹
    if os.path.exists(filter_path):
        print(f"\n正在从{filter_path}目录复制文件 到 {zero_point_energy_path} 目录...")
        for item in os.listdir(filter_path):
            item_path = os.path.join(filter_path, item)
            if os.path.isdir(item_path):
                dest_path = os.path.join(zero_point_energy_path, item)
                print(f"  复制: {item}")
                #检查是否存在   
                if not os.path.exists(dest_path):
                    shutil.copytree(item_path, dest_path)
                    total_copied += 1
                else:
                    print(f"  跳过(已存在): {item}")
    else:
        print(f"\n{filter_path}目录不存在，跳过。请检查filter_path是否正确。")


    print("\n" + "="*50)
    print(f"复制完成! 共复制 {total_copied} 个文件夹")
    print("="*50 + "\n")

if __name__ == "__main__":
    filter_path=os.environ.get("FILTER_MATERIAL_PATH")  
    gen_zero_dir(filter_path)
