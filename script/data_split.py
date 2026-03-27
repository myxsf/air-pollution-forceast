# data_splitter.py
import os
import pandas as pd
import numpy as np
import glob
import shutil
from datetime import datetime
import random
from config import Config


class DataSplitter:
    """
    数据集划分器
    将对齐后的数据按年份划分到train/val/test
    确保每个年份在三个数据集中都有数据
    """

    def __init__(self):
        self.file_stats = {}  # 文件统计信息
        self.split_info = {}  # 划分信息

    def scan_aligned_data(self):
        """扫描对齐后的数据文件"""
        print("=" * 60)
        print("扫描对齐数据文件...")
        print("=" * 60)

        if not Config.validate_paths():
            return False

        # 查找所有年份文件夹
        year_folders = glob.glob(os.path.join(Config.ALIGN_DATA_PATH, "chinavis_*"))
        print(f"找到 {len(year_folders)} 个年份文件夹")

        total_files = 0
        for folder in sorted(year_folders):
            folder_name = os.path.basename(folder)
            # 从文件夹名提取年份: 2013 -> 2013
            try:
                year = int(folder_name.split('_')[1])
            except:
                print(f"跳过无法解析的文件夹: {folder_name}")
                continue

            # 统计该年份的文件
            csv_files = glob.glob(os.path.join(folder, "*.csv"))
            self.file_stats[year] = {
                'folder': folder_name,
                'files': sorted(csv_files),
                'count': len(csv_files)
            }
            total_files += len(csv_files)

            print(f"年份 {year}: {len(csv_files)} 个文件")

        print(f"总文件数: {total_files}")
        return total_files > 0

    def split_data_by_year(self):
        """按年份划分数据集，确保每个年份在三个数据集中都有数据"""
        print("\n" + "=" * 60)
        print("开始数据划分...")
        print("=" * 60)
        print(f"划分比例: 训练集{Config.TRAIN_RATIO * 100}%, "
              f"验证集{Config.VAL_RATIO * 100}%, "
              f"测试集{Config.TEST_RATIO * 100}%")
        print("=" * 60)

        # 创建输出目录
        Config.create_directories()

        total_processed = 0
        self.split_info = {}

        for year, stats in self.file_stats.items():
            print(f"\n处理年份 {year}: {stats['count']} 个文件")

            # 按日期排序文件（确保时间顺序）
            files = stats['files']
            file_dates = [self._extract_date_from_filename(f) for f in files]
            sorted_files = [f for _, f in sorted(zip(file_dates, files))]

            # 计算每个集合的文件数量
            n_total = len(sorted_files)
            n_train = max(1, int(n_total * Config.TRAIN_RATIO))
            n_val = max(1, int(n_total * Config.VAL_RATIO))
            n_test = n_total - n_train - n_val

            # 确保每个集合至少有一个文件
            if n_test <= 0:
                n_test = 1
                n_train = n_total - n_val - n_test

            print(f"  划分: 训练集{n_train}, 验证集{n_val}, 测试集{n_test}")

            # 随机打乱（保持时间连续性可选）
            random.shuffle(sorted_files)

            # 划分文件
            train_files = sorted_files[:n_train]
            val_files = sorted_files[n_train:n_train + n_val]
            test_files = sorted_files[n_train + n_val:]

            # 复制文件到对应目录
            year_processed = self._copy_year_files(year, train_files, val_files, test_files)
            total_processed += year_processed

            # 记录划分信息
            self.split_info[year] = {
                'train': len(train_files),
                'val': len(val_files),
                'test': len(test_files),
                'total': n_total
            }

        print(f"\n" + "=" * 60)
        print(f"数据划分完成!")
        print(f"总处理文件数: {total_processed}")
        return total_processed > 0

    def _extract_date_from_filename(self, filepath):
        """从文件名提取日期"""
        filename = os.path.basename(filepath)
        # chinavis_20130101_Urumqi.csv -> 20130101
        try:
            date_str = filename.split('_')[1]
            return datetime.strptime(date_str, '%Y%m%d')
        except:
            return datetime.min

    def _copy_year_files(self, year, train_files, val_files, test_files):
        """复制指定年份的文件到对应目录"""
        year_processed = 0

        # 创建年份子目录
        year_train_dir = os.path.join(Config.TRAIN_PATH, str(year))
        year_val_dir = os.path.join(Config.VAL_PATH, str(year))
        year_test_dir = os.path.join(Config.TEST_PATH, str(year))

        os.makedirs(year_train_dir, exist_ok=True)
        os.makedirs(year_val_dir, exist_ok=True)
        os.makedirs(year_test_dir, exist_ok=True)

        # 复制训练集文件
        for file_path in train_files:
            filename = os.path.basename(file_path)
            dest_path = os.path.join(year_train_dir, filename)
            shutil.copy2(file_path, dest_path)
            year_processed += 1

        # 复制验证集文件
        for file_path in val_files:
            filename = os.path.basename(file_path)
            dest_path = os.path.join(year_val_dir, filename)
            shutil.copy2(file_path, dest_path)
            year_processed += 1

        # 复制测试集文件
        for file_path in test_files:
            filename = os.path.basename(file_path)
            dest_path = os.path.join(year_test_dir, filename)
            shutil.copy2(file_path, dest_path)
            year_processed += 1

        print(f"  复制完成: 训练集{len(train_files)}, 验证集{len(val_files)}, 测试集{len(test_files)}")
        return year_processed

    def generate_split_report(self):
        """生成划分报告"""
        report_file = os.path.join(Config.EXP_DATA_PATH, "data_split_report.txt")

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("数据集划分报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"划分时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("划分设置:\n")
            f.write(f"训练集比例: {Config.TRAIN_RATIO * 100}%\n")
            f.write(f"验证集比例: {Config.VAL_RATIO * 100}%\n")
            f.write(f"测试集比例: {Config.TEST_RATIO * 100}%\n\n")

            f.write("数据统计:\n")
            total_train = total_val = total_test = 0

            for year in sorted(self.split_info.keys()):
                info = self.split_info[year]
                f.write(f"年份 {year}:\n")
                f.write(f"  训练集: {info['train']} 个文件\n")
                f.write(f"  验证集: {info['val']} 个文件\n")
                f.write(f"  测试集: {info['test']} 个文件\n")
                f.write(f"  总计: {info['total']} 个文件\n\n")

                total_train += info['train']
                total_val += info['val']
                total_test += info['test']

            f.write("汇总统计:\n")
            f.write(f"总训练集文件: {total_train}\n")
            f.write(f"总验证集文件: {total_val}\n")
            f.write(f"总测试集文件: {total_test}\n")
            f.write(f"文件总数: {total_train + total_val + total_test}\n\n")

            f.write("目录结构:\n")
            f.write("exp_data/\n")
            f.write("├── train/\n")
            f.write("│   ├── 2013/\n")
            f.write("│   ├── 2014/\n")
            f.write("│   └── ...\n")
            f.write("├── val/\n")
            f.write("│   ├── 2013/\n")
            f.write("│   ├── 2014/\n")
            f.write("│   └── ...\n")
            f.write("└── test/\n")
            f.write("    ├── 2013/\n")
            f.write("    ├── 2014/\n")
            f.write("    └── ...\n")

        print(f"划分报告已保存: {report_file}")

    def display_split_summary(self):
        """显示划分摘要"""
        print("\n" + "=" * 60)
        print("数据划分摘要")
        print("=" * 60)

        total_train = total_val = total_test = 0

        for year in sorted(self.split_info.keys()):
            info = self.split_info[year]
            total_train += info['train']
            total_val += info['val']
            total_test += info['test']

            print(f"年份 {year}: "
                  f"训练集{info['train']:3d} "
                  f"验证集{info['val']:3d} "
                  f"测试集{info['test']:3d} "
                  f"总计{info['total']:3d}")

        print("-" * 60)
        print(f"汇总: "
              f"训练集{total_train:3d} "
              f"验证集{total_val:3d} "
              f"测试集{total_test:3d} "
              f"总计{total_train + total_val + total_test:3d}")

        print(f"\n输出目录: {Config.EXP_DATA_PATH}")
        print("目录结构:")
        print("exp_data/")
        print("├── train/2013/ [按年份分文件夹]")
        print("├── val/2014/   [每个年份在三个集合中都有数据]")
        print("└── test/2015/  [保持原始文件名]")

    def run_data_splitting(self):
        """运行数据划分流程"""
        print("数据集划分工具")
        print("=" * 60)
        print("功能: 将对齐数据划分为train/val/test数据集")
        print("要求: 每个年份在三个数据集中都有数据")
        print("=" * 60)

        # 扫描数据
        if not self.scan_aligned_data():
            return False

        # 划分数据
        if not self.split_data_by_year():
            return False

        # 生成报告
        self.generate_split_report()

        # 显示摘要
        self.display_split_summary()

        return True


def main():
    """主函数"""
    splitter = DataSplitter()
    splitter.run_data_splitting()


if __name__ == "__main__":
    main()