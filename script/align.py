# align.py
import os
import pandas as pd
import numpy as np
import glob
from datetime import datetime
from sklearn.neighbors import NearestNeighbors
import warnings

warnings.filterwarnings('ignore')


class EnhancedDataAligner:
    """
    增强版数据对齐器
    增加四列卫星数据：
    - satellite_pm25: 卫星PM2.5数据
    - nearest_distance: 到最近卫星点的距离
    - nearest_lat: 最近卫星点的纬度
    - nearest_lon: 最近卫星点的经度
    """

    def __init__(self):
        self.satellite_data = None

        # 基础路径配置
        self.BASE_PATH = "/Users/xiangzai/Desktop/中科院/final/data"
        self.SATELLITE_PATH = os.path.join(self.BASE_PATH, "卫星数据", "乌鲁木齐pm2.5数据集")
        self.STATION_PATH = os.path.join(self.BASE_PATH, "站点数据", "挑战赛数据", "format_data")
        self.ALIGN_PATH = os.path.join(self.BASE_PATH, "align_data")

        # 创建输出目录
        os.makedirs(self.ALIGN_PATH, exist_ok=True)

    def load_all_satellite_data(self):
        """预先加载所有卫星数据到内存"""
        print("=" * 50)
        print("预加载所有卫星数据...")
        print("=" * 50)

        all_satellite_data = []
        years = [2013, 2014, 2015, 2016, 2017, 2018, 2019]

        for year in years:
            year_path = os.path.join(self.SATELLITE_PATH, str(year))
            if not os.path.exists(year_path):
                continue

            pattern = os.path.join(year_path, "CHAP_PM2.5_*.csv")
            files = glob.glob(pattern)
            print(f"年份 {year}: 找到 {len(files)} 个文件")

            for file_path in files:
                try:
                    filename = os.path.basename(file_path)
                    date_str = filename.split('_')[3]  # 20130101

                    df = pd.read_csv(file_path)
                    df['date_str'] = date_str

                    all_satellite_data.append(df)

                except Exception as e:
                    print(f"加载卫星文件失败 {filename}: {e}")
                    continue

        if all_satellite_data:
            self.satellite_data = pd.concat(all_satellite_data, ignore_index=True)
            print(f"✓ 卫星数据预加载完成: {len(self.satellite_data)} 条记录")

            # 按日期分组，方便快速查找
            self.satellite_by_date = {}
            for date_str, group in self.satellite_data.groupby('date_str'):
                self.satellite_by_date[date_str] = group

            print(f"  卫星数据日期范围: {min(self.satellite_by_date.keys())} 到 {max(self.satellite_by_date.keys())}")
            print(f"  可用日期数: {len(self.satellite_by_date)} 天")
            return True
        else:
            print("✗ 未找到卫星数据")
            return False

    def align_station_data(self):
        """对齐站点数据，增加四列卫星数据"""
        print("\n" + "=" * 50)
        print("开始对齐站点数据...")
        print("=" * 50)
        print("功能: 在站点数据中增加四列卫星数据:")
        print("  - satellite_pm25: 卫星PM2.5数据")
        print("  - nearest_distance: 到最近卫星点的距离")
        print("  - nearest_lat: 最近卫星点的纬度")
        print("  - nearest_lon: 最近卫星点的经度")
        print("=" * 50)

        if not os.path.exists(self.STATION_PATH):
            print(f"站点数据路径不存在: {self.STATION_PATH}")
            return False

        # 查找所有年份文件夹
        year_folders = glob.glob(os.path.join(self.STATION_PATH, "chinavis_*"))
        print(f"找到 {len(year_folders)} 个年份文件夹")

        total_processed = 0
        total_success = 0

        for year_folder in year_folders:
            try:
                folder_name = os.path.basename(year_folder)
                print(f"\n处理文件夹: {folder_name}")

                # 从文件夹名提取年份
                year = folder_name.split('_')[1]

                # 创建对应的输出文件夹
                output_folder = os.path.join(self.ALIGN_PATH, folder_name)
                os.makedirs(output_folder, exist_ok=True)

                # 处理该文件夹下的所有CSV文件
                pattern = os.path.join(year_folder, "chinavis_*.csv")
                files = sorted(glob.glob(pattern))
                print(f"  该文件夹下有 {len(files)} 个文件")

                folder_success = 0
                for i, file_path in enumerate(files, 1):
                    try:
                        success = self._align_single_file(file_path, output_folder, i, len(files))
                        total_processed += 1
                        if success:
                            total_success += 1
                            folder_success += 1

                    except Exception as e:
                        print(f"    ✗ 处理文件失败: {e}")
                        continue

                print(f"  ✓ 完成: {folder_success}/{len(files)} 个文件")

            except Exception as e:
                print(f"处理文件夹失败 {year_folder}: {e}")
                continue

        print(f"\n" + "=" * 50)
        print(f"对齐完成!")
        print(f"总处理文件数: {total_processed}")
        print(f"成功处理文件数: {total_success}")
        if total_processed > 0:
            print(f"成功率: {total_success / total_processed * 100:.1f}%")

        return total_success > 0

    def _align_single_file(self, file_path, output_folder, current, total):
        """处理单个文件，增加四列卫星数据"""
        filename = os.path.basename(file_path)

        print(f"    [{current}/{total}] 处理: {filename}", end="")

        try:
            # 从文件名提取日期
            date_str = filename.split('_')[1]  # 20130101

            # 读取站点数据
            station_df = pd.read_csv(file_path)
            original_columns = list(station_df.columns)
            print(f" - 原始列数: {len(original_columns)}")

            # 检查必需列
            if 'lat' not in station_df.columns or 'lon' not in station_df.columns:
                print(" ✗ 缺少经纬度列")
                return False

            # 处理卫星数据对齐
            if date_str in self.satellite_by_date:
                date_satellite = self.satellite_by_date[date_str]

                # 执行最近邻插值
                aligned_df = self._nearest_neighbor_interpolation(station_df, date_satellite)

                valid_count = aligned_df['satellite_pm25'].notna().sum()
                avg_distance = aligned_df['nearest_distance'].mean()
                print(f" - ✓ 对齐完成: {valid_count}个站点, 平均距离: {avg_distance:.3f}°")

            else:
                # 没有卫星数据，添加空列
                aligned_df = station_df.copy()
                aligned_df['satellite_pm25'] = np.nan
                aligned_df['nearest_distance'] = np.nan
                aligned_df['nearest_lat'] = np.nan
                aligned_df['nearest_lon'] = np.nan
                print(f" - ⚠ 无卫星数据，添加空列")

            # 保存结果（保持原文件名）
            output_path = os.path.join(output_folder, filename)
            aligned_df.to_csv(output_path, index=False, encoding='utf-8')

            # 显示新增的列
            new_columns = [col for col in aligned_df.columns if col not in original_columns]
            print(f"      新增列: {new_columns}")

            # 显示示例数据
            if date_str in self.satellite_by_date:
                sample_data = aligned_df.head(2)
                print("      示例数据:")
                for idx, row in sample_data.iterrows():
                    station_lat = f"{row['lat']:.3f}" if not pd.isna(row['lat']) else "NaN"
                    station_lon = f"{row['lon']:.3f}" if not pd.isna(row['lon']) else "NaN"
                    nearest_lat = f"{row['nearest_lat']:.3f}" if 'nearest_lat' in row and not pd.isna(
                        row['nearest_lat']) else "NaN"
                    nearest_lon = f"{row['nearest_lon']:.3f}" if 'nearest_lon' in row and not pd.isna(
                        row['nearest_lon']) else "NaN"
                    distance = f"{row['nearest_distance']:.3f}" if not pd.isna(row['nearest_distance']) else "NaN"

                    print(
                        f"        站点({station_lat}, {station_lon}) -> 卫星({nearest_lat}, {nearest_lon}), 距离: {distance}°")

            return True

        except Exception as e:
            print(f" - ✗ 处理失败: {e}")
            return False

    def _nearest_neighbor_interpolation(self, station_df, satellite_df):
        """最近邻插值算法，返回四列卫星数据"""
        # 准备坐标数据
        satellite_coords = satellite_df[['lon', 'lat']].values
        station_coords = station_df[['lon', 'lat']].values

        # 创建最近邻模型
        nn_model = NearestNeighbors(n_neighbors=1, algorithm='ball_tree')
        nn_model.fit(satellite_coords)

        # 找到每个站点最近的卫星点
        distances, indices = nn_model.kneighbors(station_coords)

        # 获取对应的卫星数据
        indices_flat = indices.flatten()
        satellite_pm25_values = satellite_df['PM2.5'].iloc[indices_flat].values
        satellite_lat_values = satellite_df['lat'].iloc[indices_flat].values
        satellite_lon_values = satellite_df['lon'].iloc[indices_flat].values
        distances = distances.flatten()

        # 添加到站点数据（增加四列）
        aligned_df = station_df.copy()
        aligned_df['satellite_pm25'] = satellite_pm25_values
        aligned_df['nearest_distance'] = distances
        aligned_df['nearest_lat'] = satellite_lat_values
        aligned_df['nearest_lon'] = satellite_lon_values

        return aligned_df

    def generate_report(self):
        """生成处理报告"""
        report_file = os.path.join(self.ALIGN_PATH, "alignment_report.txt")

        align_folders = glob.glob(os.path.join(self.ALIGN_PATH, "chinavis_*"))

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("卫星数据对齐报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("处理设置:\n")
            f.write("- 方法: 最近邻插值算法\n")
            f.write("- 新增列: satellite_pm25, nearest_distance, nearest_lat, nearest_lon\n")
            f.write("- 保持原文件名和目录结构\n\n")

            f.write("输出目录结构:\n")
            total_files = 0
            for folder in sorted(align_folders):
                folder_name = os.path.basename(folder)
                files = glob.glob(os.path.join(folder, "*.csv"))
                f.write(f"{folder_name}/: {len(files)} 个文件\n")
                total_files += len(files)

            f.write(f"\n总输出文件数: {total_files}\n")
            f.write(f"输出路径: {self.ALIGN_PATH}\n\n")

            f.write("新增列说明:\n")
            f.write("satellite_pm25: 最近卫星网格点的PM2.5浓度值\n")
            f.write("nearest_distance: 站点到最近卫星网格点的距离（度）\n")
            f.write("nearest_lat: 最近卫星网格点的纬度\n")
            f.write("nearest_lon: 最近卫星网格点的经度\n")

        print(f"\n处理报告已保存: {report_file}")

    def run_alignment(self):
        """运行对齐流程"""
        print("卫星数据对齐工具 - 增强版")
        print("=" * 60)
        print("特点: 在站点数据中增加四列卫星数据")
        print("  - satellite_pm25: 卫星PM2.5数据")
        print("  - nearest_distance: 到最近卫星点的距离")
        print("  - nearest_lat: 最近卫星点的纬度")
        print("  - nearest_lon: 最近卫星点的经度")
        print("=" * 60)

        # 加载卫星数据
        if not self.load_all_satellite_data():
            return False

        # 对齐站点数据
        if not self.align_station_data():
            return False

        # 生成报告
        self.generate_report()

        print("\n" + "=" * 60)
        print("对齐完成!")
        print("=" * 60)
        print(f"输出目录: {self.ALIGN_PATH}")
        print("每个站点数据文件已增加四列卫星数据:")
        print("  - satellite_pm25: 卫星PM2.5数据")
        print("  - nearest_distance: 到最近卫星点的距离")
        print("  - nearest_lat: 最近卫星点的纬度")
        print("  - nearest_lon: 最近卫星点的经度")

        return True


def main():
    """主函数"""
    try:
        aligner = EnhancedDataAligner()
        aligner.run_alignment()
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()