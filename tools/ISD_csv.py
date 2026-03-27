import os
import csv
import gzip
import pandas as pd
from datetime import datetime, timedelta
import re


def parse_isd_lite_gz_file(gz_file_path, output_csv_path):
    """
    解析ISD-Lite的.gz文件并转换为CSV格式（中文列名版）

    Parameters:
    - gz_file_path: .gz文件路径
    - output_csv_path: 输出CSV文件路径
    """

    # 定义字段宽度（固定宽度格式）
    field_widths = [4, 2, 2, 2, 6, 6, 6, 6, 6, 6, 6, 6]

    # 中文列名定义
    field_names_chinese = [
        '观测年份', '观测月份', '观测日期', '观测小时',
        '气温', '露点温度', '海平面气压',
        '风向', '风速', '总云量代码',
        '1小时降水量', '6小时降水量'
    ]

    field_names_english = [
        'Observation_Year', 'Observation_Month', 'Observation_Day', 'Observation_Hour',
        'Air_Temperature', 'Dew_Point_Temperature', 'Sea_Level_Pressure',
        'Wind_Direction', 'Wind_Speed', 'Sky_Condition_Code',
        'Precipitation_1h', 'Precipitation_6h'
    ]

    # 缩放因子配置
    scale_factors = {
        'Air_Temperature': 10,
        'Dew_Point_Temperature': 10,
        'Sea_Level_Pressure': 10,
        'Wind_Speed': 10,
        'Precipitation_1h': 10,
        'Precipitation_6h': 10
    }

    try:
        # 使用gzip打开.gz文件
        with gzip.open(gz_file_path, 'rt', encoding='utf-8') as file:
            lines = file.readlines()

        # 创建输出目录
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

        with open(output_csv_path, 'w', newline='', encoding='utf-8-sig') as csv_file:
            writer = csv.writer(csv_file)

            # 写入标题行（中文列名）
            headers = []
            for chinese_name, english_name in zip(field_names_chinese, field_names_english):
                headers.extend([f'{chinese_name}_原始值', chinese_name])

            headers.extend(['UTC时间戳', '北京时时间戳', '数据质量标记'])
            writer.writerow(headers)

            # 解析每一行数据
            processed_count = 0
            error_count = 0

            for line_num, line in enumerate(lines, 1):
                try:
                    line = line.strip()
                    if not line or len(line) < 61:
                        error_count += 1
                        continue

                    # 解析固定宽度字段
                    start_pos = 0
                    parsed_data = []

                    for width in field_widths:
                        if start_pos + width > len(line):
                            field_value = ''
                        else:
                            field_value = line[start_pos:start_pos + width].strip()
                        parsed_data.append(field_value)
                        start_pos += width

                    # 处理每个字段
                    row_data = []
                    timestamp_utc = None
                    timestamp_beijing = None
                    data_quality = '正常'

                    for i, (ch_name, en_name, raw_value) in enumerate(
                            zip(field_names_chinese, field_names_english, parsed_data)):
                        # 添加原始值
                        row_data.append(raw_value)

                        # 处理转换后的值
                        if raw_value and raw_value not in ['-9999', '9999', '999', '']:
                            try:
                                if en_name in scale_factors:
                                    # 应用缩放因子
                                    scaled_value = float(raw_value) / scale_factors[en_name]
                                    row_data.append(f"{scaled_value:.1f}")
                                else:
                                    row_data.append(raw_value)

                                # 构建时间戳（使用前4个字段）
                                if i == 3:  # 到达小时字段
                                    try:
                                        year = int(parsed_data[0])
                                        month = int(parsed_data[1])
                                        day = int(parsed_data[2])
                                        hour = int(parsed_data[3])

                                        # 验证日期有效性
                                        datetime(year, month, day, hour)
                                        timestamp_utc = datetime(year, month, day, hour)
                                        # 转换为北京时间（UTC+8）
                                        timestamp_beijing = timestamp_utc + timedelta(hours=8)

                                    except (ValueError, TypeError):
                                        data_quality = '时间格式错误'
                                        timestamp_utc = None
                                        timestamp_beijing = None

                            except (ValueError, TypeError):
                                row_data.append('')
                        else:
                            row_data.append('')

                    # 添加时间戳
                    row_data.append(timestamp_utc.isoformat() if timestamp_utc else '')
                    row_data.append(timestamp_beijing.isoformat() if timestamp_beijing else '')
                    row_data.append(data_quality)

                    writer.writerow(row_data)
                    processed_count += 1

                except Exception as e:
                    error_count += 1
                    continue

        print(f"✅ 成功解析 {os.path.basename(gz_file_path)} - 处理 {processed_count} 行，错误 {error_count} 行")
        return True

    except Exception as e:
        print(f"❌ 处理文件 {os.path.basename(gz_file_path)} 时出错: {e}")
        return False


def detect_available_years(root_dir):
    """
    自动检测目录中可用的年份

    Parameters:
    - root_dir: 根目录路径

    Returns:
    - 排序后的年份列表
    """

    if not os.path.exists(root_dir):
        print(f"❌ 根目录不存在: {root_dir}")
        return []

    available_years = []

    # 检测目录结构
    for item in os.listdir(root_dir):
        item_path = os.path.join(root_dir, item)

        # 如果是目录且名称是4位数字（年份）
        if os.path.isdir(item_path) and re.match(r'^\d{4}$', item):
            year = int(item)
            # 检查年份是否在合理范围内（1900-2024）
            if 1900 <= year <= 2024:
                # 检查目录中是否有.gz文件
                gz_files = [f for f in os.listdir(item_path) if f.endswith('.gz')]
                if gz_files:
                    available_years.append(item)

    # 按年份排序
    available_years.sort()

    return available_years


def process_single_year(year_dir, output_base_dir, year):
    """
    处理单个年份的数据

    Parameters:
    - year_dir: 年份目录路径
    - output_base_dir: 输出基础目录
    - year: 年份
    """

    if not os.path.exists(year_dir):
        print(f"❌ 年份目录不存在: {year_dir}")
        return 0, 0

    # 创建年份输出目录
    output_dir = os.path.join(output_base_dir, f'{year}_processed')
    os.makedirs(output_dir, exist_ok=True)

    # 处理所有.gz文件
    gz_files = [f for f in os.listdir(year_dir) if f.endswith('.gz')]
    total_files = len(gz_files)

    if total_files == 0:
        print(f"⚠️ 在 {year} 目录中未找到.gz文件")
        return 0, 0

    print(f"\n📅 处理 {year} 年数据:")
    print(f"🔍 找到 {total_files} 个.gz文件")

    success_count = 0
    for file_name in gz_files:
        gz_file_path = os.path.join(year_dir, file_name)
        csv_file_name = file_name.replace('.gz', '_processed.csv')
        output_csv_path = os.path.join(output_dir, csv_file_name)

        if parse_isd_lite_gz_file(gz_file_path, output_csv_path):
            success_count += 1

    print(f"✅ {year} 年处理完成: {success_count}/{total_files} 个文件")
    return success_count, total_files


def batch_process_dynamic_years(root_dir, output_base_dir, specific_years=None):
    """
    动态批量处理所有检测到的年份数据

    Parameters:
    - root_dir: 包含年份文件夹的根目录
    - output_base_dir: 输出文件的基础目录
    - specific_years: 指定处理的年份列表（可选）
    """

    # 自动检测可用年份
    if specific_years is None:
        available_years = detect_available_years(root_dir)
    else:
        # 验证指定的年份
        available_years = []
        for year in specific_years:
            year_str = str(year)
            year_dir = os.path.join(root_dir, year_str)
            if os.path.exists(year_dir):
                gz_files = [f for f in os.listdir(year_dir) if f.endswith('.gz')]
                if gz_files:
                    available_years.append(year_str)
                else:
                    print(f"⚠️ 指定年份 {year} 目录中无.gz文件")
            else:
                print(f"⚠️ 指定年份 {year} 目录不存在")

    if not available_years:
        print("❌ 未找到可处理的年份数据")
        return 0, 0

    print(f"🚀 开始批量处理 {len(available_years)} 年气象数据")
    print("=" * 60)
    print(f"📋 检测到年份: {', '.join(available_years)}")

    total_success = 0
    total_files = 0

    for year in available_years:
        year_dir = os.path.join(root_dir, year)
        success_count, file_count = process_single_year(year_dir, output_base_dir, year)
        total_success += success_count
        total_files += file_count

    print(f"\n🎉 所有年份处理完成!")
    print(f"📊 总体统计: 成功处理 {total_success}/{total_files} 个文件")
    print(f"📍 输出目录: {output_base_dir}")

    return total_success, total_files, available_years


def generate_year_range_report(output_base_dir, years):
    """
    生成年份范围数据分析报告

    Parameters:
    - output_base_dir: 输出文件的基础目录
    - years: 处理的年份列表
    """

    print(f"\n📈 动态年份范围数据分析报告 (1900-2024)")
    print("=" * 60)

    year_stats = []

    for year in years:
        year_output_dir = os.path.join(output_base_dir, f'{year}_processed')

        if not os.path.exists(year_output_dir):
            print(f"⚠️ {year} 年输出目录不存在")
            continue

        csv_files = [f for f in os.listdir(year_output_dir) if f.endswith('.csv')]

        if not csv_files:
            print(f"⚠️ {year} 年无CSV文件")
            continue

        # 统计该年份的数据
        total_stations = len(csv_files)
        total_records = 0
        valid_records = 0

        # 抽样分析几个文件
        sample_files = csv_files[:3]  # 取前3个文件作为样本
        sample_stats = []

        for sample_file in sample_files:
            try:
                df = pd.read_csv(os.path.join(year_output_dir, sample_file))
                station_valid = len(df[df['数据质量标记'] == '正常'])
                station_total = len(df)

                sample_stats.append({
                    'station': sample_file.split('-')[0],
                    'valid': station_valid,
                    'total': station_total,
                    'ratio': station_valid / station_total if station_total > 0 else 0
                })

                total_records += station_total
                valid_records += station_valid

            except Exception as e:
                continue

        # 计算年份统计
        valid_ratio = valid_records / total_records if total_records > 0 else 0

        year_stats.append({
            'year': year,
            'stations': total_stations,
            'valid_ratio': valid_ratio,
            'sample_stats': sample_stats
        })

        print(f"\n📅 {year} 年统计:")
        print(f"  站点数量: {total_stations}")
        print(f"  数据有效性: {valid_ratio:.1%}")
        print(f"  样本站点分析:")
        for stat in sample_stats:
            print(f"    • 站点 {stat['station']}: {stat['valid']}/{stat['total']} 有效 ({stat['ratio']:.1%})")

    # 生成总体报告
    if year_stats:
        print(f"\n📊 总体跨年度统计:")
        print(f"  覆盖年份: {len(year_stats)} 年 ({min(years)}-{max(years)})")
        print(f"  总站点数: {sum(stat['stations'] for stat in year_stats)}")

        # 计算平均有效性
        avg_validity = sum(stat['valid_ratio'] for stat in year_stats) / len(year_stats)
        print(f"  平均数据有效性: {avg_validity:.1%}")

        # 找出数据质量最好和最差的年份
        best_year = max(year_stats, key=lambda x: x['valid_ratio'])
        worst_year = min(year_stats, key=lambda x: x['valid_ratio'])

        print(f"  数据质量最佳年份: {best_year['year']} ({best_year['valid_ratio']:.1%})")
        print(f"  数据质量最差年份: {worst_year['year']} ({worst_year['valid_ratio']:.1%})")


def check_and_validate_directory(root_dir):
    """
    检查并验证目录结构

    Parameters:
    - root_dir: 根目录路径
    """

    print(f"🔍 目录结构检查与验证")
    print("=" * 50)

    if not os.path.exists(root_dir):
        print(f"❌ 根目录不存在: {root_dir}")
        return False

    print(f"📁 根目录: {root_dir}")
    print(f"📊 目录内容分析:")

    items = os.listdir(root_dir)
    if not items:
        print("❌ 目录为空")
        return False

    # 分析目录内容
    year_dirs = []
    other_dirs = []
    files = []

    for item in items:
        item_path = os.path.join(root_dir, item)
        if os.path.isdir(item_path):
            if re.match(r'^\d{4}$', item) and 1900 <= int(item) <= 2024:
                year_dirs.append(item)
            else:
                other_dirs.append(item)
        else:
            files.append(item)

    print(f"✅ 检测到年份目录 ({len(year_dirs)} 个): {', '.join(sorted(year_dirs))}")

    if other_dirs:
        print(f"📂 其他目录 ({len(other_dirs)} 个): {', '.join(other_dirs)}")

    if files:
        print(f"📄 文件 ({len(files)} 个): {', '.join(files[:10])}{'...' if len(files) > 10 else ''}")

    # 检查每个年份目录的内容
    print(f"\n🔎 年份目录详细检查:")
    for year in sorted(year_dirs):
        year_path = os.path.join(root_dir, year)
        gz_files = [f for f in os.listdir(year_path) if f.endswith('.gz')]
        print(f"  {year}: {len(gz_files)} 个.gz文件")

    return True


# 使用示例
if __name__ == "__main__":
    # 配置路径
    root_directory = '/Users/xiangzai/Desktop/中科院/气象数据'
    output_directory = '/Users/xiangzai/Desktop/中科院/处理后的气象数据'

    print("🚀 开始动态处理气象数据 (支持1900-2024年)")
    print("=" * 70)

    # 检查目录结构
    if not check_and_validate_directory(root_directory):
        exit(1)

    # 动态处理所有检测到的年份
    total_success, total_files, processed_years = batch_process_dynamic_years(
        root_directory,
        output_directory
    )

    # 生成动态年份范围报告
    if processed_years:
        generate_year_range_report(output_directory, processed_years)

    print(f"\n📍 处理完成! 共处理 {len(processed_years)} 个年份的数据")
    print(f"📁 输出目录: {output_directory}")

    # 提示用户其他可选功能
    print(f"\n💡 可选功能提示:")
    print(f"  1. 如需处理特定年份，可修改代码调用:")
    print(f"     batch_process_dynamic_years(root_dir, output_dir, specific_years=[2020, 2021, 2022])")
    print(f"  2. 支持任意1900-2024年间的数据自动检测和处理")