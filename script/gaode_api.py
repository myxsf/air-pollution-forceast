import pandas as pd
import requests
import time
import os
import glob
from datetime import datetime, timedelta
import re
import numpy as np

# 高德地图API Key
AMAP_API_KEY = '2175b1b6f42d8afbb4a0a51e37a1cfc0'


def get_location_info(lat, lon):
    """
    使用高德地图逆地理编码API获取位置信息
    返回城市信息，用于判断是否属于乌鲁木齐
    """
    url = "https://restapi.amap.com/v3/geocode/regeo"
    params = {
        'key': AMAP_API_KEY,
        'location': f'{lon},{lat}',
        'output': 'json',
        'extensions': 'base'
    }

    try:
        response = requests.get(url, params=params)
        data = response.json()

        if data['status'] == '1' and data['info'] == 'OK':
            address_component = data['regeocode']['addressComponent']
            city = address_component.get('city', '')
            district = address_component.get('district', '')
            township = address_component.get('township', '')
            formatted_address = data['regeocode']['formatted_address']

            # 判断是否为乌鲁木齐
            is_urumqi = '乌鲁木齐' in city or '乌鲁木齐' in formatted_address

            return {
                'is_urumqi': is_urumqi,
                'city': city,
                'district': district,
                'township': township,
                'formatted_address': formatted_address
            }
        else:
            print(f"  API请求失败: {data.get('info')}")
            return None

    except Exception as e:
        print(f"  请求过程中发生错误: {e}")
        return None


def handle_duplicate_u_columns(df):
    """
    处理U列重复问题：保留第二列U，删除第一列U
    根据图2的描述，原文件有两列U，需要保留第二列
    """
    if df.empty:
        return df

    # 查找所有包含U的列
    u_columns = [col for col in df.columns if 'U' in str(col).upper() and 'U_WIND' not in str(col).upper()]

    print(f"发现 {len(u_columns)} 个U列: {u_columns}")

    if len(u_columns) >= 2:
        # 保留第二列U，删除第一列U
        first_u_col = u_columns[0]
        second_u_col = u_columns[1]

        print(f"删除第一列U: {first_u_col}")
        print(f"保留第二列U: {second_u_col}")

        # 将第二列U的值复制到标准列名
        df['U(m/s)'] = df[second_u_col]

        # 删除所有U列，然后重新添加标准列
        for u_col in u_columns:
            if u_col in df.columns:
                df = df.drop(u_col, axis=1)

    elif len(u_columns) == 1:
        # 只有一个U列，直接重命名
        u_col = u_columns[0]
        print(f"重命名U列: {u_col} -> U(m/s)")
        df = df.rename(columns={u_col: 'U(m/s)'})

    return df


def standardize_column_names(df):
    """标准化列名并添加单位"""
    column_mapping = {
        'PM2.5': 'PM2.5(μg/m³)', 'pm2.5': 'PM2.5(μg/m³)', 'pm25': 'PM2.5(μg/m³)',
        'PM10': 'PM10(μg/m³)', 'pm10': 'PM10(μg/m³)',
        'SO2': 'SO2(μg/m³)', 'so2': 'SO2(μg/m³)',
        'NO2': 'NO2(μg/m³)', 'no2': 'NO2(μg/m³)',
        'CO': 'CO(mg/m³)', 'co': 'CO(mg/m³)',
        'O3': 'O3(μg/m³)', 'o3': 'O3(μg/m³)',
        'U': 'U(m/s)', 'u': 'U(m/s)', 'u_wind': 'U(m/s)',
        'V': 'V(m/s)', 'v': 'V(m/s)', 'v_wind': 'V(m/s)',
        'TEMP': 'TEMP(℃)', 'temp': 'TEMP(℃)', 'temperature': 'TEMP(℃)',
        'RH': 'RH(%)', 'rh': 'RH(%)', 'humidity': 'RH(%)',
        'PSFC': 'PSFC(Pa)', 'psfc': 'PSFC(Pa)', 'pressure': 'PSFC(Pa)',
        'lat': 'lat', 'latitude': 'lat', '纬度': 'lat',
        'lon': 'lon', 'longitude': 'lon', '经度': 'lon',
        'station_id': 'station_id', 'station': 'station_id', 'site_id': 'station_id',
        'date': 'date'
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


def process_and_clean_data(df, date_str):
    """
    处理并清洗数据：
    1. 处理U列重复问题（保留第二列U）
    2. 添加单位到列名
    3. 使用高德API判断是否为乌鲁木齐
    4. 去除重复数据
    5. 精简输出列
    """
    if df.empty:
        return df

    print(f"原始数据量: {len(df)} 条")
    print(f"原始列名: {list(df.columns)}")

    # 1. 首先处理U列重复问题（关键步骤）
    df = handle_duplicate_u_columns(df)
    print("U列处理完成")

    # 2. 标准化列名（添加单位）
    df = standardize_column_names(df)
    print("列名标准化完成")

    # 3. 确保有经纬度列
    if 'lat' not in df.columns or 'lon' not in df.columns:
        print("错误：数据中缺少经纬度列")
        return pd.DataFrame()

    # 4. 重置索引以确保唯一性
    df = df.reset_index(drop=True)

    # 5. 处理每个站点的位置信息
    urumqi_stations = []
    processed_locations = {}  # 缓存已处理的位置

    for index in range(len(df)):
        try:
            row = df.iloc[index]
            station_id = row.get('station_id', f'station_{index + 1:03d}')
            lat = row['lat']
            lon = row['lon']

            # 检查经纬度是否有效
            if pd.isna(lat) or pd.isna(lon):
                continue

            # 检查是否已处理过该位置
            location_key = f"{lat:.6f}_{lon:.6f}"

            if location_key in processed_locations:
                location_info = processed_locations[location_key]
                print(f"  使用缓存数据: 站点 {station_id}")
            else:
                # 调用高德API获取位置信息
                print(f"  处理站点 {station_id} ({lat:.4f}, {lon:.4f})...")
                location_info = get_location_info(lat, lon)
                processed_locations[location_key] = location_info

                if location_info:
                    if location_info['is_urumqi']:
                        print(f"    ✓ 属于乌鲁木齐: {location_info['city']}")
                    else:
                        print(f"    ✗ 不属于乌鲁木齐: {location_info['city']}")
                else:
                    print(f"    ✗ API调用失败")

                # API频率限制
                time.sleep(0.2)

            # 如果是乌鲁木齐站点，保留数据
            if location_info and location_info['is_urumqi']:
                # 创建新的数据行
                new_row = {}
                for col in df.columns:
                    new_row[col] = row[col]

                # 添加地址信息
                new_row['city'] = '乌鲁木齐市'
                new_row['district'] = location_info.get('district', '')
                new_row['street'] = location_info.get('township', '')
                new_row['formatted_address'] = location_info.get('formatted_address', '')
                new_row['date'] = date_str  # 确保日期正确

                urumqi_stations.append(new_row)

        except Exception as e:
            print(f"  处理第{index}行数据时出错: {e}")
            continue

    # 创建新的DataFrame
    if urumqi_stations:
        result_df = pd.DataFrame(urumqi_stations)
        print(f"乌鲁木齐站点数量: {len(result_df)} 条")

        # 6. 去除重复数据（基于station_id）
        if 'station_id' in result_df.columns:
            before_dedup = len(result_df)
            result_df = result_df.drop_duplicates(subset=['station_id'], keep='first')
            after_dedup = len(result_df)
            if before_dedup != after_dedup:
                print(f"站点去重后: {before_dedup} -> {after_dedup} 条")

        # 7. 确保数据格式正确
        # 处理数值类型
        numeric_columns = [
            'PM2.5(μg/m³)', 'PM10(μg/m³)', 'SO2(μg/m³)', 'NO2(μg/m³)',
            'CO(mg/m³)', 'O3(μg/m³)', 'U(m/s)', 'V(m/s)', 'TEMP(℃)',
            'RH(%)', 'PSFC(Pa)', 'lat', 'lon'
        ]

        for col in numeric_columns:
            if col in result_df.columns:
                result_df[col] = pd.to_numeric(result_df[col], errors='coerce')

        # 8. 按照标准列顺序排列
        desired_columns = [
            'PM2.5(μg/m³)', 'PM10(μg/m³)', 'SO2(μg/m³)', 'NO2(μg/m³)',
            'CO(mg/m³)', 'O3(μg/m³)', 'U(m/s)', 'V(m/s)', 'TEMP(℃)',
            'RH(%)', 'PSFC(Pa)', 'lat', 'lon', 'date', 'city', 'station_id',
            'district', 'street'
        ]

        # 只保留存在的列
        existing_columns = [col for col in desired_columns if col in result_df.columns]
        result_df = result_df[existing_columns]

        # 最后重置索引确保唯一性
        result_df = result_df.reset_index(drop=True)

        # 显示U列统计信息
        if 'U(m/s)' in result_df.columns:
            u_values = result_df['U(m/s)'].dropna()
            if len(u_values) > 0:
                print(f"U列统计: 最小值={u_values.min():.2f}, 最大值={u_values.max():.2f}, "
                      f"平均值={u_values.mean():.2f}, 非空值={len(u_values)}个")
            else:
                print("U列无有效数据")

        return result_df
    else:
        print("没有找到乌鲁木齐的站点数据")
        return pd.DataFrame()


def find_data_files_by_year(base_data_path, target_year):
    """查找指定年份的数据文件"""
    search_patterns = [
        os.path.join(base_data_path, "**", f"*{target_year}*.csv"),
        os.path.join(base_data_path, str(target_year), "**", "*.csv"),
        os.path.join(base_data_path, "**", "乌鲁木齐站点_*.csv"),
        os.path.join(base_data_path, "**", "*.csv")
    ]

    csv_files = []
    for pattern in search_patterns:
        try:
            found_files = glob.glob(pattern, recursive=True)
            # 按年份筛选
            year_files = [f for f in found_files if str(target_year) in f or '乌鲁木齐站点_' in f]
            csv_files.extend(year_files)
        except Exception as e:
            print(f"搜索错误: {e}")
            continue

    # 去重并排序
    csv_files = list(set(csv_files))
    csv_files.sort()

    # 进一步按年份筛选
    final_files = [f for f in csv_files if str(target_year) in f]

    print(f"总共找到 {len(final_files)} 个{target_year}年数据文件")
    return final_files


def extract_date_from_filename(filename, target_year):
    """从文件名中提取日期"""
    # 尝试匹配8位数字日期
    date_match = re.search(r'(\d{8})', filename)
    if date_match:
        date_str = date_match.group(1)
        if date_str.startswith(str(target_year)):
            return date_str

    # 尝试匹配6位数字日期（后两位年份）
    date_match = re.search(r'(\d{6})', filename)
    if date_match:
        date_str = date_match.group(1)
        if date_str.startswith(str(target_year)[2:]):  # 匹配后两位年份
            return str(target_year) + date_str[2:]  # 补全为完整年份

    # 如果文件名中没有明确日期，从文件路径中推断
    if '乌鲁木齐站点_' in filename:
        date_match = re.search(r'乌鲁木齐站点_(\d{8})', filename)
        if date_match:
            return date_match.group(1)

    return None


def batch_process_single_year(target_year):
    """批量处理单个年份的乌鲁木齐站点数据文件"""
    # 动态构建输入输出路径
    base_path = '/Users/xiangzai/Desktop/中科院/final/data/站点数据/挑战赛数据/转换结果'
    input_folder = os.path.join(base_path, f'chinavis_dataset_{target_year}_Urumqi')
    output_folder = os.path.join(base_path, f'chinavis_{target_year}_Urumqi')

    # 如果标准路径不存在，尝试其他可能的路径
    if not os.path.exists(input_folder):
        print(f"标准输入路径不存在: {input_folder}")
        # 尝试其他可能的路径模式
        alternative_paths = [
            '/Users/xiangzai/Desktop/中科院/final/data/站点数据/挑战赛数据',
            '/Users/xiangzai/Desktop/中科院/final/data/输出结果/乌鲁木齐站点数据_2013_按天存放',
            base_path
        ]

        for alt_path in alternative_paths:
            csv_files = find_data_files_by_year(alt_path, target_year)
            if csv_files:
                input_folder = alt_path
                print(f"使用替代路径: {input_folder}")
                break
        else:
            print(f"未找到{target_year}年的数据文件")
            return 0, 0, 0

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"创建输出文件夹: {output_folder}")

    # 查找数据文件
    csv_files = find_data_files_by_year(input_folder, target_year)
    if not csv_files:
        print(f"在 {input_folder} 中未找到{target_year}年的CSV文件")
        return 0, 0, 0

    print(f"找到 {len(csv_files)} 个{target_year}年数据文件需要处理")

    total_processed = 0
    total_urumqi_stations = 0
    processed_dates = []

    for i, file_path in enumerate(csv_files, 1):
        filename = os.path.basename(file_path)

        # 从文件名提取日期
        date_str = extract_date_from_filename(filename, target_year)
        if not date_str:
            print(f"无法从文件名 {filename} 中提取日期，跳过该文件")
            continue

        # 按照要求格式命名输出文件
        output_filename = f"chinavis_{date_str}_Urumqi.csv"
        output_path = os.path.join(output_folder, output_filename)

        print(f"\n[{i}/{len(csv_files)}] 正在处理文件: {filename}")
        print(f"提取日期: {date_str}")
        print(f"输出文件: {output_filename}")
        print("=" * 50)

        try:
            # 读取CSV文件
            df = pd.read_csv(file_path)
            print(f"原始数据量: {len(df)} 条")
            total_processed += len(df)

            # 显示原始列名，特别是U列
            print(f"原始列名: {list(df.columns)}")
            u_columns = [col for col in df.columns if 'U' in str(col).upper() and 'U_WIND' not in str(col).upper()]
            print(f"U列检测: {u_columns}")

            # 添加日期信息（如果数据中没有日期列）
            if 'date' not in df.columns:
                df['date'] = date_str

            # 处理并清洗数据
            df_cleaned = process_and_clean_data(df, date_str)

            if not df_cleaned.empty:
                # 保存结果
                df_cleaned.to_csv(output_path, index=False, encoding='utf-8-sig')
                total_urumqi_stations += len(df_cleaned)
                processed_dates.append(date_str)

                print(f"✓ 成功保存: {output_filename}")
                print(f"  乌鲁木齐站点数: {len(df_cleaned)} 条")
                print(f"  输出列: {list(df_cleaned.columns)}")

                # 显示前几个站点的U值信息
                if len(df_cleaned) > 0 and 'U(m/s)' in df_cleaned.columns:
                    print("  前3个站点的U值:")
                    for j in range(min(3, len(df_cleaned))):
                        station_info = df_cleaned.iloc[j]
                        u_value = station_info.get('U(m/s)', 'N/A')
                        print(f"    站点 {j + 1}: ID={station_info.get('station_id', 'N/A')}, "
                              f"U值={u_value}")
            else:
                print(f"✗ 该文件无乌鲁木齐站点数据")

        except Exception as e:
            print(f"处理文件失败: {e}")
            import traceback
            print(f"详细错误信息: {traceback.format_exc()}")
            continue

        # 文件间延时
        time.sleep(1)

    # 生成年度处理报告
    generate_year_report(output_folder, processed_dates, total_processed, total_urumqi_stations, target_year)

    return len(csv_files), total_processed, total_urumqi_stations


def generate_year_report(output_folder, processed_dates, total_processed, total_urumqi_stations, target_year):
    """生成年度处理报告"""
    report_path = os.path.join(output_folder, f"{target_year}_处理报告.txt")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"乌鲁木齐{target_year}年站点数据处理报告（基于高德API筛选）\n")
        f.write("=" * 60 + "\n")
        f.write(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"成功处理日期数: {len(processed_dates)} 天\n")
        f.write(f"总原始数据量: {total_processed} 条\n")
        f.write(f"总乌鲁木齐站点数: {total_urumqi_stations} 条\n")
        if total_processed > 0:
            retention_rate = total_urumqi_stations / total_processed * 100
            f.write(f"数据保留比例: {retention_rate:.1f}%\n\n")
        else:
            f.write(f"数据保留比例: 0.0%\n\n")

        f.write("处理说明:\n")
        f.write("- 使用高德API筛选乌鲁木齐范围内的站点\n")
        f.write("- 处理U列重复：保留第二列U，删除第一列U\n")
        f.write("- 去除重复站点数据\n")
        f.write("- 添加标准单位到列名\n\n")

        f.write("成功处理的日期:\n")
        for i, date_str in enumerate(processed_dates, 1):
            f.write(f"{date_str} ")
            if i % 10 == 0:
                f.write("\n")

    print(f"\n{'=' * 60}")
    print(f"{target_year}年批量处理完成！")
    print(f"{'=' * 60}")
    print(f"输出文件夹: {output_folder}")
    print(f"总处理文件数: {len(processed_dates)} 个")
    print(f"总原始数据量: {total_processed} 条")
    print(f"总乌鲁木齐站点数: {total_urumqi_stations} 条")
    if total_processed > 0:
        retention_rate = total_urumqi_stations / total_processed * 100
        print(f"数据保留比例: {retention_rate:.1f}%")

    # 显示处理的日期列表
    if processed_dates:
        processed_dates.sort()
        print(f"成功处理的日期: {', '.join(processed_dates[:10])}" +
              ("..." if len(processed_dates) > 10 else ""))

    print(f"{'=' * 60}")


def main():
    """主函数"""
    print("=== 乌鲁木齐站点数据API筛选处理程序 ===")
    print("处理逻辑:")
    print("1. 读取经纬度数据")
    print("2. 调用高德API获取实际位置信息")
    print("3. 根据API返回的城市信息判断是否属于乌鲁木齐")
    print("4. 处理U列重复：保留第二列U，删除第一列U")
    print("5. 只保留乌鲁木齐市范围内的站点")
    print("6. 去除重复站点并添加单位")
    print("7. 按 chinavis_YYYYMMDD_Urumqi.csv 格式输出")

    # 用户选择处理模式
    print("\n请选择处理模式:")
    print("1. 处理单个年份")
    print("2. 处理多个年份（不连续）")

    try:
        mode = input("请输入选择 (1 或 2): ").strip()

        if mode == "1":
            # 单个年份处理
            target_year = int(input("请输入要处理的年份 (例如: 2013): "))
            if target_year < 2000 or target_year > datetime.now().year:
                print(f"年份必须在2000-{datetime.now().year}之间")
                return

            print(f"\n开始处理{target_year}年乌鲁木齐站点数据...")
            batch_process_single_year(target_year)

        elif mode == "2":
            # 多个年份处理（不连续）
            print("请输入要处理的年份（用逗号分隔，例如: 2014,2019）")
            years_input = input("请输入年份: ").strip()
            years_list = [int(year.strip()) for year in years_input.split(',') if year.strip().isdigit()]

            # 验证年份
            valid_years = []
            for year in years_list:
                if 2000 <= year <= datetime.now().year:
                    valid_years.append(year)
                else:
                    print(f"警告: 年份{year}不在有效范围内(2000-{datetime.now().year})，已跳过")

            if not valid_years:
                print("没有有效的年份输入")
                return

            print(f"将要处理的年份: {valid_years}")

            # 处理每个年份
            for target_year in valid_years:
                print(f"\n处理{target_year}年数据...")
                batch_process_single_year(target_year)

            print(f"\n批量处理完成！共处理 {len(valid_years)} 个年份数据")

        else:
            print("无效的选择，请输入 1 或 2")
            return

    except ValueError:
        print("请输入有效的数字")
        return
    except Exception as e:
        print(f"处理过程中出错: {e}")
        import traceback
        print(f"详细错误信息: {traceback.format_exc()}")
        return


# 执行批量处理
if __name__ == "__main__":
    main()