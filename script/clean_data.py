# clean_data.py
import os
import pandas as pd
import glob
import shutil
from datetime import datetime


class DataCleaner:
    """
    数据清理器
    处理2013-2019年所有站点数据文件，只保留到street列
    """

    def __init__(self):
        # 基础路径配置
        self.BASE_PATH = "/Users/xiangzai/Desktop/中科院/final/data"
        self.STATION_PATH = os.path.join(self.BASE_PATH, "站点数据", "挑战赛数据", "转换结果")
        self.CLEANED_PATH = os.path.join(self.BASE_PATH, "cleaned_data")

        # 创建输出目录
        os.makedirs(self.CLEANED_PATH, exist_ok=True)

    def scan_data_structure(self):
        """扫描数据结构"""
        print("=" * 50)
        print("扫描站点数据结构...")
        print("=" * 50)

        if not os.path.exists(self.STATION_PATH):
            print(f"✗ 站点数据路径不存在: {self.STATION_PATH}")
            return False

        print(f"站点数据路径: {self.STATION_PATH}")

        # 查找所有年份文件夹
        year_folders = glob.glob(os.path.join(self.STATION_PATH, "chinavis_*"))
        print(f"找到 {len(year_folders)} 个年份文件夹")

        for folder in sorted(year_folders):
            folder_name = os.path.basename(folder)
            csv_files = glob.glob(os.path.join(folder, "*.csv"))
            print(f"  {folder_name}: {len(csv_files)} 个CSV文件")

        return len(year_folders) > 0

    def clean_all_files(self):
        """清理所有文件"""
        print("\n" + "=" * 50)
        print("开始清理数据文件...")
        print("=" * 50)
        print("清理规则: 只保留到street列，删除后面的所有列")
        print("=" * 50)

        # 查找所有年份文件夹
        year_folders = glob.glob(os.path.join(self.STATION_PATH, "chinavis_*"))

        total_files = 0
        total_success = 0

        for year_folder in year_folders:
            try:
                folder_name = os.path.basename(year_folder)
                print(f"\n处理文件夹: {folder_name}")

                # 从文件夹名提取年份
                year = folder_name.split('_')[1]

                # 创建对应的输出文件夹
                output_folder = os.path.join(self.CLEANED_PATH, folder_name)
                os.makedirs(output_folder, exist_ok=True)

                # 处理该文件夹下的所有CSV文件
                csv_files = glob.glob(os.path.join(year_folder, "*.csv"))
                print(f"  找到 {len(csv_files)} 个文件")

                folder_success = 0
                for i, file_path in enumerate(csv_files, 1):
                    try:
                        success = self._clean_single_file(file_path, output_folder, i, len(csv_files))
                        total_files += 1
                        if success:
                            total_success += 1
                            folder_success += 1

                    except Exception as e:
                        print(f"    ✗ 处理文件失败: {e}")
                        continue

                print(f"  ✓ 完成: {folder_success}/{len(csv_files)} 个文件")

            except Exception as e:
                print(f"处理文件夹失败 {year_folder}: {e}")
                continue

        print(f"\n" + "=" * 50)
        print(f"清理完成!")
        print(f"总处理文件数: {total_files}")
        print(f"成功处理文件数: {total_success}")
        if total_files > 0:
            print(f"成功率: {total_success / total_files * 100:.1f}%")

        return total_success > 0

    def _clean_single_file(self, file_path, output_folder, current, total):
        """清理单个文件"""
        filename = os.path.basename(file_path)

        print(f"    [{current}/{total}] 处理: {filename}", end="")

        try:
            # 读取CSV文件
            df = pd.read_csv(file_path)
            original_columns = list(df.columns)
            original_rows = len(df)

            # 查找street列的位置
            if 'street' not in df.columns:
                print(f" - ✗ 缺少street列，可用列: {original_columns}")
                return False

            street_index = df.columns.get_loc('street')

            # 保留到street列（包括street列）
            columns_to_keep = df.columns[:street_index + 1].tolist()
            cleaned_df = df[columns_to_keep].copy()

            # 显示清理信息
            removed_columns = len(original_columns) - len(columns_to_keep)
            print(f" - ✓ 保留 {len(columns_to_keep)} 列, 删除 {removed_columns} 列")
            print(f"      保留列: {columns_to_keep}")

            # 保存清理后的文件
            output_path = os.path.join(output_folder, filename)
            cleaned_df.to_csv(output_path, index=False, encoding='utf-8')

            return True

        except Exception as e:
            print(f" - ✗ 处理失败: {e}")
            return False

    def generate_cleaning_report(self):
        """生成清理报告"""
        report_file = os.path.join(self.CLEANED_PATH, "cleaning_report.txt")

        cleaned_folders = glob.glob(os.path.join(self.CLEANED_PATH, "chinavis_*"))

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("数据清理报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"清理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("清理规则:\n")
            f.write("- 只保留到street列（包括street列）\n")
            f.write("- 删除street列之后的所有列\n")
            f.write("- 保持原文件名和目录结构\n\n")

            f.write("输出目录结构:\n")
            total_files = 0
            for folder in sorted(cleaned_folders):
                folder_name = os.path.basename(folder)
                files = glob.glob(os.path.join(folder, "*.csv"))
                f.write(f"{folder_name}/: {len(files)} 个文件\n")
                total_files += len(files)

            f.write(f"\n总输出文件数: {total_files}\n")
            f.write(f"输出路径: {self.CLEANED_PATH}\n")

            # 显示示例文件结构
            if cleaned_folders:
                sample_folder = cleaned_folders[0]
                sample_files = glob.glob(os.path.join(sample_folder, "*.csv"))[:3]
                f.write("\n示例文件:\n")
                for file in sample_files:
                    df_sample = pd.read_csv(file)
                    f.write(f"{os.path.basename(file)}: {len(df_sample.columns)} 列, {len(df_sample)} 行\n")
                    f.write(f"  列名: {list(df_sample.columns)}\n")

        print(f"\n清理报告已保存: {report_file}")

    def run_cleaning(self):
        """运行数据清理流程"""
        print("数据清理工具")
        print("=" * 60)
        print("功能: 清理2013-2019年所有站点数据文件")
        print("规则: 只保留到street列，删除后面的所有列")
        print("=" * 60)

        # 扫描数据结构
        if not self.scan_data_structure():
            return False

        # 清理所有文件
        if not self.clean_all_files():
            return False

        # 生成清理报告
        self.generate_cleaning_report()

        print("\n" + "=" * 60)
        print("数据清理完成!")
        print("=" * 60)
        print(f"清理后的数据保存在: {self.CLEANED_PATH}")
        print("目录结构保持不变，只删除了street列之后的数据")

        return True


def main():
    """主函数"""
    cleaner = DataCleaner()
    cleaner.run_cleaning()


if __name__ == "__main__":
    main()