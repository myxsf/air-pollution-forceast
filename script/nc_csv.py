import os
import pandas as pd
import xarray as xr
import numpy as np
import glob
from datetime import datetime, timedelta
import re
import shutil


def find_nc_files(base_path, target_years):
    """
    查找指定年份的NC文件
    """
    nc_files = {}

    for year in target_years:
        year_files = []

        # 搜索模式
        search_patterns = [
            os.path.join(base_path, f"new_{year}", "*.nc"),
            os.path.join(base_path, str(year), "**", "*.nc"),
            os.path.join(base_path, "**", f"*{year}*.nc"),
        ]

        for pattern in search_patterns:
            try:
                found_files = glob.glob(pattern, recursive=True)
                # 按年份筛选
                year_found = [f for f in found_files if str(year) in f]
                year_files.extend(year_found)
                print(f"搜索模式 '{pattern}': 找到 {len(year_found)} 个{year}年NC文件")
            except Exception as e:
                print(f"搜索错误: {e}")
                continue

        # 去重
        year_files = list(set(year_files))
        nc_files[year] = year_files

    return nc_files


def extract_date_from_nc_filename(filename):
    """
    从NC文件名中提取日期
    """
    # 尝试匹配多种日期格式
    date_patterns = [
        r'(\d{8})',  # 8位数字日期
        r'(\d{6})',  # 6位数字日期
        r'(\d{4}-\d{2}-\d{2})',  # 年月日格式
    ]

    for pattern in date_patterns:
        match = re.search(pattern, filename)
        if match:
            date_str = match.group(1)
            # 标准化为YYYYMMDD格式
            if len(date_str) == 8:
                return date_str
            elif len(date_str) == 6:
                # 假设是YYMMDD格式，补全为20YYMMDD
                return "20" + date_str if int(date_str[:2]) < 50 else "19" + date_str
            elif '-' in date_str:
                return date_str.replace('-', '')

    return None


def nc_to_dataframe(nc_file_path):
    """
    将NC文件转换为DataFrame
    """
    try:
        # 读取NC文件
        ds = xr.open_dataset(nc_file_path)
        print(f"读取NC文件: {os.path.basename(nc_file_path)}")
        print(f"变量: {list(ds.variables.keys())}")
        print(f"维度: {dict(ds.dims)}")

        # 将数据转换为DataFrame
        df = ds.to_dataframe().reset_index()

        # 标准化列名映射
        column_mapping = {
            # 污染物浓度
            'pm2_5': 'PM2.5', 'PM2.5': 'PM2.5', 'pm25': 'PM2.5',
            'pm10': 'PM10', 'PM10': 'PM10',
            'so2': 'SO2', 'SO2': 'SO2',
            'no2': 'NO2', 'NO2': 'NO2',
            'co': 'CO', 'CO': 'CO',
            'o3': 'O3', 'O3': 'O3',

            # 气象要素
            'u': 'U', 'U': 'U', 'uwnd': 'U', 'u_wind': 'U',
            'v': 'V', 'V': 'V', 'vwnd': 'V', 'v_wind': 'V',
            'temp': 'TEMP', 'temperature': 'TEMP', 'TEMP': 'TEMP',
            'rh': 'RH', 'humidity': 'RH', 'RH': 'RH',
            'psfc': 'PSFC', 'pressure': 'PSFC', 'PSFC': 'PSFC',

            # 坐标信息
            'lat': 'lat', 'latitude': 'lat', 'Latitude': 'lat',
            'lon': 'lon', 'longitude': 'lon', 'Longitude': 'lon',
            'station': 'station_id', 'station_id': 'station_id', 'site': 'station_id',

            # 时间信息
            'time': 'date', 'Time': 'date', 'datetime': 'date'
        }

        # 重命名列
        new_columns = []
        for col in df.columns:
            col_lower = str(col).lower()
            matched = False
            for key, standard_name in column_mapping.items():
                if key.lower() == col_lower or key.lower() in col_lower:
                    new_columns.append(standard_name)
                    matched = True
                    break
            if not matched:
                new_columns.append(col)

        df.columns = new_columns

        # 处理时间列
        if 'date' in df.columns:
            try:
                # 将时间转换为字符串格式YYYYMMDD
                if hasattr(df['date'].iloc[0], 'strftime'):
                    df['date'] = df['date'].apply(lambda x: x.strftime('%Y%m%d'))
            except:
                pass

        print(f"转换成功: {len(df)} 行数据")
        return df

    except Exception as e:
        print(f"NC文件转换错误: {e}")
        return pd.DataFrame()


def add_units_to_columns(df):
    """
    为数据列添加单位（根据图3的要求）
    """
    units_mapping = {
        'PM2.5': 'PM2.5(μg/m³)',
        'PM10': 'PM10(μg/m³)',
        'SO2': 'SO2(μg/m³)',
        'NO2': 'NO2(μg/m³)',
        'CO': 'CO(mg/m³)',
        'O3': 'O3(μg/m³)',
        'U': 'U(m/s)',
        'V': 'V(m/s)',
        'TEMP': 'TEMP(K)',
        'RH': 'RH(%)',
        'PSFC': 'PSFC(Pa)'
    }

    new_columns = []
    for col in df.columns:
        if col in units_mapping:
            new_columns.append(units_mapping[col])
        else:
            new_columns.append(col)

    df.columns = new_columns
    return df


def organize_by_month_and_save(df, date_str, output_base_path, year):
    """
    按月份组织数据并保存
    """
    if df.empty:
        return

    # 提取月份信息
    month = date_str[4:6]  # YYYYMMDD中的MM部分
    month_folder = f"{year}{month}"

    # 创建月份文件夹
    month_path = os.path.join(output_base_path, str(year), month_folder)
    os.makedirs(month_path, exist_ok=True)

    # 按照图4的格式命名CSV文件
    csv_filename = f"CN-Reanalysis-daily-{date_str}00.csv"
    csv_path = os.path.join(month_path, csv_filename)

    # 确保有必要的列
    if 'date' not in df.columns:
        df['date'] = date_str

    # 添加单位到列名
    df_with_units = add_units_to_columns(df)

    # 选择需要的列（根据图3的格式）
    desired_columns = [
        'PM2.5(μg/m³)', 'PM10(μg/m³)', 'SO2(μg/m³)', 'NO2(μg/m³)',
        'CO(mg/m³)', 'O3(μg/m³)', 'U(m/s)', 'V(m/s)', 'TEMP(K)',
        'RH(%)', 'PSFC(Pa)', 'lat', 'lon', 'date', 'station_id'
    ]

    # 只保留存在的列
    existing_columns = [col for col in desired_columns if col in df_with_units.columns]
    df_final = df_with_units[existing_columns]

    # 保存CSV文件
    df_final.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"保存: {csv_path} ({len(df_final)} 行)")


def process_year_nc_files(base_path, target_year, output_base_path):
    """
    处理指定年份的所有NC文件
    """
    print(f"\n{'=' * 60}")
    print(f"开始处理{target_year}年NC文件")
    print(f"{'=' * 60}")

    # 查找NC文件
    nc_files_dict = find_nc_files(base_path, [target_year])
    nc_files = nc_files_dict.get(target_year, [])

    if not nc_files:
        print(f"未找到{target_year}年的NC文件")
        return 0

    print(f"找到 {len(nc_files)} 个{target_year}年NC文件")

    processed_count = 0
    monthly_stats = {}

    for i, nc_file in enumerate(nc_files, 1):
        print(f"\n[{i}/{len(nc_files)}] 处理: {os.path.basename(nc_file)}")

        try:
            # 从文件名提取日期
            filename = os.path.basename(nc_file)
            date_str = extract_date_from_nc_filename(filename)

            if not date_str:
                print(f"无法从文件名提取日期: {filename}")
                continue

            # 验证日期是否属于目标年份
            if not date_str.startswith(str(target_year)):
                print(f"日期{date_str}不属于{target_year}年，跳过")
                continue

            # 转换NC文件为DataFrame
            df = nc_to_dataframe(nc_file)

            if df.empty:
                print("转换失败或数据为空")
                continue

            # 按月份组织并保存
            organize_by_month_and_save(df, date_str, output_base_path, target_year)
            processed_count += 1

            # 统计月度数据
            month = date_str[4:6]
            if month not in monthly_stats:
                monthly_stats[month] = 0
            monthly_stats[month] += 1

        except Exception as e:
            print(f"处理文件失败: {e}")
            continue

    # 生成处理报告
    generate_processing_report(output_base_path, target_year, processed_count, monthly_stats, len(nc_files))

    return processed_count


def generate_processing_report(output_base_path, target_year, processed_count, monthly_stats, total_files):
    """
    生成处理报告
    """
    report_path = os.path.join(output_base_path, str(target_year), f"{target_year}_处理报告.txt")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"{target_year}年NC转CSV处理报告\n")
        f.write("=" * 60 + "\n")
        f.write(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"目标年份: {target_year}\n")
        f.write(f"总NC文件数: {total_files} 个\n")
        f.write(f"成功处理: {processed_count} 个\n")
        f.write(f"处理成功率: {processed_count / total_files * 100:.1f}%\n\n")

        f.write("各月份处理统计:\n")
        f.write("-" * 40 + "\n")
        for month in sorted(monthly_stats.keys()):
            f.write(f"{target_year}{month}月: {monthly_stats[month]} 个文件\n")

        f.write(f"\n输出路径: {os.path.join(output_base_path, str(target_year))}\n")
        f.write("文件命名格式: CN-Reanalysis-daily-YYYYMMDD00.csv\n")
        f.write("文件夹结构: 年/年月/每日CSV文件\n")

    print(f"\n处理报告已保存: {report_path}")


def create_folder_structure(base_path, years):
    """
    创建按年份和月份组织的文件夹结构（模仿图2）
    """
    for year in years:
        year_path = os.path.join(base_path, str(year))
        os.makedirs(year_path, exist_ok=True)

        # 创建12个月份文件夹（模仿图2的201301-201312结构）
        for month in range(1, 13):
            month_folder = f"{year}{month:02d}"  # 格式: 201301, 201302, ...
            month_path = os.path.join(year_path, month_folder)
            os.makedirs(month_path, exist_ok=True)

        print(f"创建文件夹结构: {year_path} (12个月份文件夹)")


def main():
    """
    主函数 - 处理2014年和2019年NC文件转CSV
    """
    # 根据图5配置路径
    base_data_path = "/Users/xiangzai/Desktop/中科院/final/data/站点数据/挑战赛数据"
    output_base_path = "/Users/xiangzai/Desktop/中科院/final/data/站点数据/挑战赛数据"

    # 目标年份
    target_years = [2014, 2019]

    print("NC文件转CSV处理程序")
    print("=" * 60)
    print("处理任务:")
    print("1. 将2014年和2019年的NC文件转换为CSV格式")
    print("2. 按月份分类组织文件（模仿图2的文件夹结构）")
    print("3. 按照图3的格式添加单位到列名")
    print("4. 按照图4的格式命名CSV文件")
    print("5. 按照图5的路径结构保存结果")
    print("=" * 60)

    # 检查输入路径
    if not os.path.exists(base_data_path):
        print(f"错误: 数据路径不存在: {base_data_path}")
        print("请检查图5中的路径配置")
        return

    # 创建输出文件夹结构
    print("创建输出文件夹结构...")
    create_folder_structure(output_base_path, target_years)

    # 处理每个目标年份
    total_processed = 0

    for year in target_years:
        print(f"\n{'=' * 60}")
        print(f"开始处理{year}年数据")
        print(f"{'=' * 60}")

        # 检查输入数据是否存在
        year_input_paths = [
            os.path.join(base_data_path, f"new_{year}"),
            os.path.join(base_data_path, str(year))
        ]

        data_exists = False
        for path in year_input_paths:
            if os.path.exists(path):
                print(f"找到输入数据路径: {path}")
                data_exists = True
                break

        if not data_exists:
            print(f"警告: 未找到{year}年的输入数据路径")
            continue

        # 处理该年份的NC文件
        processed_count = process_year_nc_files(base_data_path, year, output_base_path)
        total_processed += processed_count

        print(f"{year}年处理完成: {processed_count} 个文件")

    # 生成总报告
    print(f"\n{'=' * 60}")
    print("处理完成！")
    print(f"{'=' * 60}")
    print(f"目标年份: {target_years}")
    print(f"总处理文件数: {total_processed}")
    print(f"输出路径: {output_base_path}")
    print(f"文件夹结构: 年/年月/每日CSV文件")
    print(f"文件命名: CN-Reanalysis-daily-YYYYMMDD00.csv")
    print(f"列名格式: 带单位的污染物和气象参数名称")
    print(f"{'=' * 60}")

    # 显示生成的文件夹结构
    print("\n生成的文件夹结构:")
    for year in target_years:
        year_path = os.path.join(output_base_path, str(year))
        if os.path.exists(year_path):
            month_folders = [f for f in os.listdir(year_path) if os.path.isdir(os.path.join(year_path, f))]
            print(f"{year}年: {len(month_folders)} 个月份文件夹")
            for month in sorted(month_folders)[:3]:  # 显示前3个月作为示例
                month_path = os.path.join(year_path, month)
                csv_files = [f for f in os.listdir(month_path) if f.endswith('.csv')]
                print(f"  {month}: {len(csv_files)} 个CSV文件")
            if len(month_folders) > 3:
                print(f"  ... 等其他 {len(month_folders) - 3} 个月份")


if __name__ == "__main__":
    # 安装所需库
    try:
        import xarray as xr
        import pandas as pd
    except ImportError as e:
        print(f"请安装所需库: pip install xarray pandas")
        print(f"错误详情: {e}")
        exit(1)

    main()