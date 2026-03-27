import os
import json
import pandas as pd
import glob
from datetime import datetime, timedelta
import re
from shapely.geometry import Point, Polygon, MultiPolygon
import xarray as xr
import numpy as np


def load_urumqi_boundary(json_file_path):
    """从GeoJSON文件加载乌鲁木齐边界多边形"""
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            geojson_data = json.load(f)

        print("成功加载乌鲁木齐边界GeoJSON文件")
        print(f"GeoJSON类型: {geojson_data.get('type')}")
        print(f"包含 {len(geojson_data['features'])} 个区域")

        # 提取所有乌鲁木齐区域的多边形
        polygons = []

        for i, feature in enumerate(geojson_data['features']):
            properties = feature.get('properties', {})
            name = properties.get('name', '未知')
            geometry = feature.get('geometry', {})

            print(f"区域 {i + 1}: {name}, 几何类型: {geometry.get('type')}")

            if geometry.get('type') == 'Polygon':
                coords = geometry['coordinates'][0]  # 外部边界
                polygon = Polygon(coords)
                polygons.append(polygon)
                print(f"  - 添加多边形: {len(coords)} 个点")

            elif geometry.get('type') == 'MultiPolygon':
                for j, polygon_coords in enumerate(geometry['coordinates']):
                    polygon = Polygon(polygon_coords[0])  # 每个多边形的外部边界
                    polygons.append(polygon)
                    print(f"  - 添加多边形的第{j + 1}部分: {len(polygon_coords[0])} 个点")

        if polygons:
            # 合并所有多边形
            merged_polygon = polygons[0]
            for polygon in polygons[1:]:
                merged_polygon = merged_polygon.union(polygon)

            print(f"成功创建乌鲁木齐边界，包含 {len(polygons)} 个子区域")
            return merged_polygon
        else:
            print("未找到有效的边界数据")
            return None

    except Exception as e:
        print(f"加载边界文件错误: {e}")
        return None


def is_point_in_urumqi(lat, lon, urumqi_polygon):
    """判断经纬度点是否在乌鲁木齐边界内"""
    try:
        if pd.isna(lat) or pd.isna(lon):
            return False

        point = Point(lon, lat)  # 注意：GeoJSON是[经度, 纬度]
        return urumqi_polygon.contains(point)

    except Exception as e:
        print(f"判断点位置错误: lat={lat}, lon={lon}, error={e}")
        return False


def find_data_files_by_year(base_data_path, target_year):
    """
    递归查找指定年份的所有数据文件
    优先查找CSV文件，如果不存在则查找NC文件
    """
    csv_files = []
    nc_files = []

    # 搜索CSV文件
    csv_patterns = [
        os.path.join(base_data_path, "**", f"*{target_year}*.csv"),
        os.path.join(base_data_path, str(target_year), "**", "*.csv"),
        os.path.join(base_data_path, "**", "*.csv"),
    ]

    # 搜索NC文件
    nc_patterns = [
        os.path.join(base_data_path, "**", f"*{target_year}*.nc"),
        os.path.join(base_data_path, str(target_year), "**", "*.nc"),
        os.path.join(base_data_path, "**", "*.nc"),
    ]

    # 查找CSV文件
    for pattern in csv_patterns:
        try:
            found_files = glob.glob(pattern, recursive=True)
            # 按年份筛选
            year_files = [f for f in found_files if str(target_year) in f]
            csv_files.extend(year_files)
            print(f"CSV搜索模式 '{pattern}': 找到 {len(year_files)} 个文件")
        except Exception as e:
            print(f"CSV搜索错误: {e}")
            continue

    # 如果找到CSV文件，直接返回
    if csv_files:
        csv_files = list(set([f for f in csv_files if str(target_year) in os.path.basename(f)]))
        print(f"总共找到 {len(csv_files)} 个{target_year}年CSV文件")
        return csv_files, []

    # 如果没有找到CSV文件，查找NC文件
    print("未找到CSV文件，开始查找NC文件...")

    for pattern in nc_patterns:
        try:
            found_files = glob.glob(pattern, recursive=True)
            # 按年份筛选
            year_files = [f for f in found_files if str(target_year) in f]
            nc_files.extend(year_files)
            print(f"NC搜索模式 '{pattern}': 找到 {len(year_files)} 个文件")
        except Exception as e:
            print(f"NC搜索错误: {e}")
            continue

    nc_files = list(set([f for f in nc_files if str(target_year) in os.path.basename(f)]))
    print(f"总共找到 {len(nc_files)} 个{target_year}年NC文件")

    return csv_files, nc_files


def nc_to_dataframe(nc_file_path):
    """将NC文件转换为DataFrame"""
    try:
        # 读取NC文件
        ds = xr.open_dataset(nc_file_path)
        print(f"NC文件变量: {list(ds.variables.keys())}")

        # 将数据转换为DataFrame
        df = ds.to_dataframe().reset_index()

        # 标准化列名（根据NC文件的变量名映射）
        column_mapping = {
            'lat': 'lat', 'latitude': 'lat', 'Latitude': 'lat',
            'lon': 'lon', 'longitude': 'lon', 'Longitude': 'lon',
            'station': 'station_id', 'station_id': 'station_id', 'site': 'station_id',
            'pm25': 'PM2.5', 'PM25': 'PM2.5', 'pm2_5': 'PM2.5',
            'pm10': 'PM10', 'PM10': 'PM10',
            'so2': 'SO2', 'SO2': 'SO2',
            'no2': 'NO2', 'NO2': 'NO2',
            'co': 'CO', 'CO': 'CO',
            'o3': 'O3', 'O3': 'O3',
            'u': 'U', 'U': 'U', 'uwind': 'U',
            'v': 'V', 'V': 'V', 'vwind': 'V',
            'temp': 'TEMP', 'temperature': 'TEMP', 'TEMP': 'TEMP',
            'rh': 'RH', 'humidity': 'RH', 'RH': 'RH',
            'psfc': 'PSFC', 'pressure': 'PSFC', 'PSFC': 'PSFC',
            'time': 'date', 'Time': 'date'
        }

        # 重命名列
        df_renamed = df.rename(columns={col: column_mapping.get(col, col) for col in df.columns})

        # 处理时间列
        if 'date' in df_renamed.columns:
            try:
                # 尝试将时间转换为字符串格式
                if hasattr(df_renamed['date'].iloc[0], 'strftime'):
                    df_renamed['date'] = df_renamed['date'].apply(lambda x: x.strftime('%Y%m%d'))
            except:
                pass

        print(f"NC文件转换成功: {len(df_renamed)} 行数据")
        return df_renamed

    except Exception as e:
        print(f"NC文件转换错误: {e}")
        return pd.DataFrame()


def extract_date_from_filename(filename, target_year):
    """从文件名中提取日期"""
    # 尝试匹配8位数字日期
    date_match = re.search(r'(\d{8})', filename)
    if date_match:
        date_str = date_match.group(1)
        if date_str.startswith(str(target_year)):
            return date_str

    # 尝试匹配6位数字日期
    date_match = re.search(r'(\d{6})', filename)
    if date_match:
        date_str = date_match.group(1)
        if date_str.startswith(str(target_year)[2:]):  # 匹配后两位年份
            return str(target_year) + date_str[2:]  # 补全为完整年份

    return None


def standardize_column_names(df):
    """标准化列名"""
    column_mapping = {
        'lat': 'lat', 'latitude': 'lat', '纬度': 'lat',
        'lon': 'lon', 'longitude': 'lon', '经度': 'lon',
        'station_id': 'station_id', 'station': 'station_id', 'site_id': 'station_id',
        'PM2.5': 'PM2.5', 'pm2.5': 'PM2.5', 'pm25': 'PM2.5',
        'PM10': 'PM10', 'pm10': 'PM10',
        'SO2': 'SO2', 'so2': 'SO2',
        'NO2': 'NO2', 'no2': 'NO2',
        'CO': 'CO', 'co': 'CO',
        'O3': 'O3', 'o3': 'O3',
        'U': 'U', 'u': 'U', 'u_wind': 'U',
        'V': 'V', 'v': 'V', 'v_wind': 'V',
        'TEMP': 'TEMP', 'temp': 'TEMP', 'temperature': 'TEMP',
        'RH': 'RH', 'rh': 'RH', 'humidity': 'RH',
        'PSFC': 'PSFC', 'psfc': 'PSFC', 'pressure': 'PSFC',
    }

    new_columns = []
    for col in df.columns:
        col_lower = str(col).lower()
        matched = False
        for key, standard_name in column_mapping.items():
            if key.lower() in col_lower:
                new_columns.append(standard_name)
                matched = True
                break
        if not matched:
            new_columns.append(col)

    df.columns = new_columns
    return df


def filter_urumqi_by_coordinates(df, urumqi_polygon):
    """通过经纬度筛选乌鲁木齐范围内的站点"""
    if df.empty or 'lat' not in df.columns or 'lon' not in df.columns:
        print("数据为空或缺少经纬度列")
        return df

    print(f"筛选前数据量: {len(df)} 条")

    # 确保经纬度是数值类型
    df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
    df['lon'] = pd.to_numeric(df['lon'], errors='coerce')

    # 筛选在乌鲁木齐边界内的点
    urumqi_mask = df.apply(
        lambda row: is_point_in_urumqi(row['lat'], row['lon'], urumqi_polygon),
        axis=1
    )

    urumqi_df = df[urumqi_mask].copy()

    print(f"筛选后数据量: {len(urumqi_df)} 条 (乌鲁木齐站点)")

    # 显示筛选结果统计
    if len(urumqi_df) > 0:
        print(f"乌鲁木齐站点经纬度范围:")
        print(f"  经度: {urumqi_df['lon'].min():.4f} - {urumqi_df['lon'].max():.4f}")
        print(f"  纬度: {urumqi_df['lat'].min():.4f} - {urumqi_df['lat'].max():.4f}")

    return urumqi_df


def process_daily_files_by_year(base_data_path, json_file_path, output_base_path, target_year):
    """处理指定年份数据，按天存放乌鲁木齐站点数据"""

    # 加载乌鲁木齐边界
    print(f"\n{'=' * 60}")
    print(f"开始处理{target_year}年数据")
    print(f"{'=' * 60}")

    urumqi_polygon = load_urumqi_boundary(json_file_path)

    if urumqi_polygon is None:
        print("无法加载乌鲁木齐边界，使用近似边界")
        # 乌鲁木齐大致边界：经度87.3-88.2，纬度43.4-44.2
        urumqi_polygon = Polygon([
            [87.3, 43.4], [88.2, 43.4], [88.2, 44.2], [87.3, 44.2], [87.3, 43.4]
        ])
    else:
        # 显示边界范围
        bounds = urumqi_polygon.bounds
        print(f"乌鲁木齐边界范围:")
        print(f"  经度: {bounds[0]:.4f} - {bounds[2]:.4f}")
        print(f"  纬度: {bounds[1]:.4f} - {bounds[3]:.4f}")

    # 查找数据文件
    csv_files, nc_files = find_data_files_by_year(base_data_path, target_year)

    if not csv_files and not nc_files:
        print(f"未找到{target_year}年的数据文件")
        return 0, 0, 0

    # 按日期组织文件
    date_files = {}

    # 处理CSV文件
    for file_path in csv_files:
        filename = os.path.basename(file_path)
        date_str = extract_date_from_filename(filename, target_year)
        if date_str:
            if date_str not in date_files:
                date_files[date_str] = []
            date_files[date_str].append(('csv', file_path))

    # 处理NC文件
    for file_path in nc_files:
        filename = os.path.basename(file_path)
        date_str = extract_date_from_filename(filename, target_year)
        if date_str:
            if date_str not in date_files:
                date_files[date_str] = []
            date_files[date_str].append(('nc', file_path))

    print(f"按日期分组完成: {len(date_files)} 天有数据")

    # 创建输出目录
    output_dir = os.path.join(output_base_path, f"chinavis_dataset_{target_year}_Urumqi")
    os.makedirs(output_dir, exist_ok=True)

    # 处理每一天
    processed_dates = []
    total_records_before = 0
    total_records_after = 0

    # 生成目标年份所有日期
    start_date = datetime(target_year, 1, 1)
    if target_year == datetime.now().year:
        end_date = datetime.now()
    else:
        end_date = datetime(target_year, 12, 31)

    current_date = start_date
    while current_date <= end_date:
        date_str = current_date.strftime('%Y%m%d')

        if date_str in date_files:
            print(f"\n=== 处理 {date_str} ===")

            daily_data = []
            for file_type, file_path in date_files[date_str]:
                try:
                    # 读取文件
                    if file_type == 'csv':
                        df = pd.read_csv(file_path)
                        print(f"  读取CSV {os.path.basename(file_path)}: {len(df)} 条原始数据")
                    else:  # nc文件
                        df = nc_to_dataframe(file_path)
                        if df.empty:
                            continue
                        print(f"  读取NC {os.path.basename(file_path)}: {len(df)} 条原始数据")

                    total_records_before += len(df)

                    # 标准化列名
                    df = standardize_column_names(df)

                    # 通过坐标筛选乌鲁木齐站点
                    urumqi_df = filter_urumqi_by_coordinates(df, urumqi_polygon)

                    if not urumqi_df.empty:
                        total_records_after += len(urumqi_df)
                        # 添加必要字段
                        urumqi_df['date'] = date_str
                        urumqi_df['city'] = '乌鲁木齐'

                        # 确保有station_id
                        if 'station_id' not in urumqi_df.columns:
                            urumqi_df['station_id'] = [f'station_{i + 1:03d}' for i in range(len(urumqi_df))]

                        daily_data.append(urumqi_df)

                except Exception as e:
                    print(f"  处理文件失败: {e}")
                    continue

            if daily_data:
                # 合并当天数据
                combined_df = pd.concat(daily_data, ignore_index=True)

                # 按要求的列顺序排列
                desired_columns = [
                    'PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3',
                    'U', 'V', 'TEMP', 'RH', 'PSFC',
                    'lat', 'lon', 'date', 'city', 'station_id'
                ]

                # 只保留存在的列
                existing_columns = [col for col in desired_columns if col in combined_df.columns]
                combined_df = combined_df[existing_columns]

                # 保存每日文件
                output_file = os.path.join(output_dir, f"乌鲁木齐站点_{date_str}.csv")
                combined_df.to_csv(output_file, index=False, encoding='utf-8-sig')

                processed_dates.append(date_str)
                print(f"  ✓ 保存: {output_file} ({len(combined_df)} 条乌鲁木齐站点数据)")

                # 显示站点统计
                if 'station_id' in combined_df.columns:
                    stations = combined_df['station_id'].nunique()
                    print(f"    包含 {stations} 个唯一站点")
            else:
                print(f"  ✗ 无乌鲁木齐站点数据")
        else:
            print(f"{date_str}: 无数据文件")

        current_date += timedelta(days=1)

    # 生成年度报告
    generate_processing_report(output_dir, processed_dates, total_records_before, total_records_after, target_year)

    return len(processed_dates), total_records_before, total_records_after


def generate_processing_report(output_dir, processed_dates, total_before, total_after, target_year):
    """生成处理报告"""
    report_path = os.path.join(output_dir, f"{target_year}_处理报告.txt")

    total_days = 366 if (target_year % 4 == 0 and target_year % 100 != 0) or (target_year % 400 == 0) else 365

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"乌鲁木齐{target_year}年站点数据处理报告（基于坐标筛选）\n")
        f.write("=" * 60 + "\n")
        f.write(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"成功处理天数: {len(processed_dates)}/{total_days}\n")
        f.write(f"完整度: {len(processed_dates) / total_days * 100:.1f}%\n")
        f.write(f"原始数据总量: {total_before} 条\n")
        f.write(f"筛选后数据量: {total_after} 条\n")
        if total_before > 0:
            f.write(f"筛选比例: {total_after / total_before * 100:.1f}%\n\n")
        else:
            f.write(f"筛选比例: 0.0%\n\n")

        f.write("成功处理的日期:\n")
        for i, date_str in enumerate(processed_dates, 1):
            f.write(f"{date_str} ")
            if i % 10 == 0:
                f.write("\n")

    print(f"\n年度处理报告已保存: {report_path}")
    print(f"{target_year}年原始数据总量: {total_before} 条")
    print(f"{target_year}年筛选后数据量: {total_after} 条")
    if total_before > 0:
        print(f"{target_year}年筛选比例: {total_after / total_before * 100:.1f}%")


def process_multiple_years(base_data_path, json_file_path, output_base_path, start_year, end_year):
    """处理多个年份的数据"""
    print(f"\n{'=' * 80}")
    print(f"开始批量处理 {start_year}-{end_year} 年乌鲁木齐站点数据")
    print(f"{'=' * 80}")

    total_years = end_year - start_year + 1
    year_stats = []

    for year_index, target_year in enumerate(range(start_year, end_year + 1), 1):
        print(f"\n[{year_index}/{total_years}] 处理{target_year}年数据...")

        try:
            processed_days, total_before, total_after = process_daily_files_by_year(
                base_data_path, json_file_path, output_base_path, target_year
            )

            year_stats.append({
                'year': target_year,
                'processed_days': processed_days,
                'total_before': total_before,
                'total_after': total_after
            })

            print(f"{target_year}年处理完成: {processed_days}天数据")

        except Exception as e:
            print(f"处理{target_year}年数据时出错: {e}")
            year_stats.append({
                'year': target_year,
                'processed_days': 0,
                'total_before': 0,
                'total_after': 0,
                'error': str(e)
            })
            continue

    # 生成总报告
    generate_summary_report(output_base_path, year_stats, start_year, end_year)

    return year_stats


def generate_summary_report(output_base_path, year_stats, start_year, end_year):
    """生成多年度汇总报告"""
    summary_path = os.path.join(output_base_path, f"乌鲁木齐_{start_year}-{end_year}_年度汇总报告.txt")

    total_years = len(year_stats)
    successful_years = len([s for s in year_stats if s['processed_days'] > 0])
    total_before_all = sum([s['total_before'] for s in year_stats])
    total_after_all = sum([s['total_after'] for s in year_stats])

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"乌鲁木齐{start_year}-{end_year}年站点数据处理汇总报告\n")
        f.write("=" * 80 + "\n")
        f.write(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"处理年份范围: {start_year}-{end_year} ({total_years}年)\n")
        f.write(f"成功处理年份: {successful_years}年\n")
        f.write(f"总原始数据量: {total_before_all:,} 条\n")
        f.write(f"总筛选后数据量: {total_after_all:,} 条\n")
        if total_before_all > 0:
            f.write(f"总筛选比例: {total_after_all / total_before_all * 100:.1f}%\n\n")

        f.write("各年度处理详情:\n")
        f.write("-" * 80 + "\n")
        f.write("年份    处理天数    原始数据量    筛选后数据量    筛选比例\n")
        f.write("-" * 80 + "\n")

        for stats in year_stats:
            year = stats['year']
            days = stats['processed_days']
            before = stats['total_before']
            after = stats['total_after']

            if before > 0:
                ratio = after / before * 100
            else:
                ratio = 0

            f.write(f"{year}    {days:>6}天    {before:>10,}    {after:>12,}    {ratio:>6.1f}%\n")

    print(f"\n{'=' * 80}")
    print("多年度处理完成！")
    print(f"{'=' * 80}")
    print(f"处理年份: {start_year}-{end_year} ({total_years}年)")
    print(f"成功处理: {successful_years}年")
    print(f"总原始数据: {total_before_all:,} 条")
    print(f"总筛选数据: {total_after_all:,} 条")
    if total_before_all > 0:
        print(f"总筛选比例: {total_after_all / total_before_all * 100:.1f}%")
    print(f"汇总报告: {summary_path}")
    print(f"{'=' * 80}")


def main():
    """主函数"""
    # 配置路径
    json_file_path = "/Users/xiangzai/Desktop/中科院/final/data/乌鲁木齐市.json"
    base_data_path = "/Users/xiangzai/Desktop/中科院/final/data/站点数据/挑战赛数据"
    output_base_path = "/Users/xiangzai/Desktop/中科院/final/data/站点数据/挑战赛数据/转换结果"

    print("乌鲁木齐多年度站点数据处理系统")
    print("=" * 60)

    # 用户选择处理模式
    print("请选择处理模式:")
    print("1. 处理单个年份")
    print("2. 处理多个年份")

    try:
        mode = input("请输入选择 (1 或 2): ").strip()

        if mode == "1":
            # 单个年份处理
            target_year = int(input("请输入要处理的年份 (例如: 2013): "))
            if target_year < 2000 or target_year > datetime.now().year:
                print(f"年份必须在2000-{datetime.now().year}之间")
                return

            print(f"\n开始处理{target_year}年乌鲁木齐站点数据...")
            processed_count, total_before, total_after = process_daily_files_by_year(
                base_data_path, json_file_path, output_base_path, target_year
            )
            print(f"\n{target_year}年处理完成！")
            print(f"成功处理 {processed_count} 天的乌鲁木齐站点数据")

        elif mode == "2":
            # 多个年份处理
            start_year = int(input("请输入起始年份 (例如: 2013): "))
            end_year = int(input("请输入结束年份 (例如: 2023): "))

            if start_year < 2000 or end_year > datetime.now().year or start_year > end_year:
                print(f"年份必须在2000-{datetime.now().year}之间且起始年份不大于结束年份")
                return

            # 处理多个年份
            year_stats = process_multiple_years(base_data_path, json_file_path, output_base_path, start_year, end_year)
            print(f"\n批量处理完成！共处理 {len(year_stats)} 个年份数据")

        else:
            print("无效的选择，请输入 1 或 2")
            return

    except ValueError:
        print("请输入有效的数字")
        return
    except Exception as e:
        print(f"处理过程中出错: {e}")
        return


if __name__ == "__main__":
    # 安装所需库
    try:
        from shapely.geometry import Point, Polygon, MultiPolygon
        import xarray as xr
    except ImportError as e:
        print(f"请安装所需库: pip install shapely xarray")
        print(f"错误详情: {e}")
        exit(1)

    main()