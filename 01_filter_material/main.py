from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

import argparse
import sys
import subprocess
import os

def run_script(script_path, args):
    """
    运行指定的脚本并传递参数。

    Args:
        script_path (str): 脚本文件的路径。
        args (list): 传递给脚本的命令行参数。
    """
    try:
        subprocess.check_call([sys.executable, script_path] + args)
    except subprocess.CalledProcessError as e:
        print(f"运行脚本 {script_path} 时出错: {e}")

def main():
    parser = argparse.ArgumentParser( 
        description="过滤材料模块的主控制脚本。"
    )
    

    subparsers = parser.add_subparsers(dest='command', help='可用的子命令')

    # 过滤数据子命令
    parser_filter = subparsers.add_parser('filter', help='过滤材料数据')
    parser_filter.add_argument('--database_path', type=str, required=False, default=os.environ.get('MATERIAL_DATABASE_PATH'), help='材料数据库路径，默认为环境变量 MATERIAL_DATABASE_PATH')
    parser_filter.add_argument('--save_path', type=str, required=False, default=os.environ.get('FILTER_MATERIAL_PATH'), help='筛选后材料的保存路径，默认为环境变量 FILTER_MATERIAL_PATH')

    # 结构优化子命令
    parser_relax = subparsers.add_parser('relax', help='优化材料结构')
    parser_relax.add_argument('--filter_path', type=str, required=False, default=os.environ.get('FILTER_MATERIAL_PATH'), help='筛选材料的路径，默认为环境变量 FILTER_MATERIAL_PATH')

    # 随机采样子文件夹子命令
    parser_sample = subparsers.add_parser('random', help='随机采样材料')
    parser_sample.add_argument('--sample_ratio', type=float, default=1.0, help='采样比例(0-1),默认1(100%)')
    parser_sample.add_argument('--output_file', type=str, required=False, default=os.environ.get('SAMPLE_FILTER_MATERIAL_RESULT'), help='采样结果保存文件，默认为环境变量 SAMPLE_FILTER_MATERIAL_RESULT')

    # 采样结构子命令
    parser_sample_structure = subparsers.add_parser('sample', help='新建目录，用于存放采样材料')
    parser_sample_structure.add_argument('--data_path', type=str, required=False, default=os.environ.get('FILTER_MATERIAL_PATH'), help='源数据路径，默认为环境变量 FILTER_MATERIAL_PATH')
    parser_sample_structure.add_argument('--sampled_path', type=str, required=False, default=os.environ.get('SAMPLE_FILTER_MATERIAL_PATH'), help='采样数据保存路径，默认为环境变量 SAMPLE_FILTER_MATERIAL_PATH')
    parser_sample_structure.add_argument('--folder_file', type=str, required=False, default=os.environ.get('SAMPLE_FILTER_MATERIAL_RESULT'), help='包含文件夹名称的文件路径，默认为环境变量 SAMPLE_FILTER_MATERIAL_RESULT')

    # 创建双层结构子命令
    parser_create_bilary = subparsers.add_parser('bilary', help='创建双层结构')
    parser_create_bilary.add_argument('--xy_accuracy', type=float, default=0.5, help='平移的精度')
    parser_create_bilary.add_argument('--interlayer_distance_min', type=float, default=2.4, help='层间距最小值')
    parser_create_bilary.add_argument('--interlayer_distance_max', type=float, default=4, help='层间距最大值')
    parser_create_bilary.add_argument('--interlayer_distance_step', type=float, default=0.2, help='层间距间隔')
    parser_create_bilary.add_argument('--source_path', type=str, required=False, default=os.environ.get('SAMPLE_FILTER_MATERIAL_PATH'), help='源文件路径，默认为环境变量 SAMPLE_FILTER_MATERIAL_PATH')
    args = parser.parse_args()

    if args.command == 'filter':
        script = os.path.join(os.path.dirname(__file__), 'filter_data.py')
        cmd_args = ['--database_path', args.database_path, '--save_path', args.save_path]
        run_script(script, cmd_args)
    
    elif args.command == 'relax':
        script = os.path.join(os.path.dirname(__file__), 'relax_structure.py')
        cmd_args = ['--filter_path', args.filter_path]
        run_script(script, cmd_args)
    
    elif args.command == 'random':
        script = os.path.join(os.path.dirname(__file__), 'random_sample.py')
        cmd_args = ['--sample_ratio', str(args.sample_ratio), '--output_file', args.output_file]
        run_script(script, cmd_args)
    
    elif args.command == 'sample':
        script = os.path.join(os.path.dirname(__file__), 'sample_structure.py')
        cmd_args = [
            '--data_path', args.data_path,
            '--sampled_path', args.sampled_path,
            '--folder_file', args.folder_file
        ]
        run_script(script, cmd_args)
    
    elif args.command == 'bilary':
        script = os.path.join(os.path.dirname(__file__), 'create_bilary_structure.py')
        cmd_args = [
            '--xy_accuracy', str(args.xy_accuracy),
            '--interlayer_distance_min', str(args.interlayer_distance_min),
            '--interlayer_distance_max', str(args.interlayer_distance_max),
            '--interlayer_distance_step', str(args.interlayer_distance_step),
            '--source_path', args.source_path
        ]
        run_script(script, cmd_args)
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()