# #筛选出上海区域的气象数据
# import os
# import pandas as pd
# import shutil

# # 步骤 1: 读取 CSV 文件并筛选出“省份”为“上海”的行
# input_file = "/Volumes/Elements/AirQualityAnalysis/气象数据/_数据说明/中国地面气象站基本气象要素观测资料台站表.csv"
# output_file = "/Volumes/Elements/AirQualityAnalysis/气象数据/_数据说明/上海气象站表.csv"

# # 读取 CSV 文件
# df = pd.read_csv(input_file, encoding="utf-8")

# # 筛选出“省份”为“上海”的行
# shanghai_df = df[df["省份"].str.contains("上海", na=False)]

# # 保存筛选后的数据到新的 CSV 文件
# shanghai_df.to_csv(output_file, index=False, encoding="utf-8")
# print(f"筛选后的上海气象站数据已保存到: {output_file}")

# # 步骤 2: 提取筛选后的“区站号”
# station_ids = shanghai_df["区站号"].unique().tolist()
# print(f"上海的区站号列表: {station_ids}")

# # 步骤 3: 根据区站号查找对应的文件并复制到目标目录
# source_dir = "/Volumes/Elements/AirQualityAnalysis/data/met_dataset"
# target_dir = "/Volumes/Elements/AirQualityAnalysis/data/met_dataset_shanghai"

# # 确保目标目录存在
# os.makedirs(target_dir, exist_ok=True)

# # 遍历源目录及其所有子目录中的所有文件
# for root, dirs, files in os.walk(source_dir):
#     for filename in files:
#         if filename.endswith(".csv"):  # 确保只处理 CSV 文件
#             # 检查文件名是否以区站号开头
#             for station_id in station_ids:
#                 if filename.startswith(str(station_id)):
#                     # 提取文件名中的年份
#                     parts = filename.split("-")

#                     year = parts[2][:4]  # 假设年份是文件名的第三部分的前4位
#                     print(year)
#                     # 创建目标年份文件夹
#                     year_dir = os.path.join(target_dir, year)
#                     os.makedirs(year_dir, exist_ok=True)
#                     # 构建源文件和目标文件的完整路径
#                     source_path = os.path.join(root, filename)
#                     target_path = os.path.join(year_dir, filename)
#                     # 复制文件
#                     shutil.copy2(source_path, target_path)
#                     print(f"已复制文件: {filename} 到 {year_dir}")

# print("任务完成！")




import os
import pandas as pd
import numpy as np

# 步骤 1: 读取 CSV 文件并筛选出“省份”为“上海”的行
input_file = "/Volumes/Elements/AirQualityAnalysis/气象数据/_数据说明/中国地面气象站基本气象要素观测资料台站表.csv"
# 读取 CSV 文件
df = pd.read_csv(input_file, encoding="utf-8")

# 步骤 2: 提取筛选后的“区站号”
station_ids = df["区站号"].unique().tolist()
# print(f"站号列表: {station_ids}")

# 步骤 3: 根据区站号查找对应的文件并复制到目标目录
source_dir = "/Volumes/Elements/AirQualityAnalysis/data/met_dataset"
target_dir = "/Volumes/Elements/AirQualityAnalysis/data/met_dataset_new"

# 确保目标目录存在
os.makedirs(target_dir, exist_ok=True)

# 遍历源目录及其所有子目录中的所有文件
for root, dirs, files in os.walk(source_dir):
    for filename in files:
        if filename.endswith(".csv"):  # 确保只处理 CSV 文件
            # 检查文件名是否以区站号开头
            for station_id in station_ids:
                if filename.startswith(str(station_id)):
                    # 提取文件名中的年份
                    parts = filename.split("-")
                    year = parts[2][:4]  # 假设年份是文件名的第三部分的前4位
                    print(f"文件 {filename} 对应的年份: {year}")

                    # 创建目标年份文件夹
                    year_dir = os.path.join(target_dir, year)
                    os.makedirs(year_dir, exist_ok=True)

                    # 构建源文件和目标文件的完整路径
                    source_path = os.path.join(root, filename)
                    target_path = os.path.join(year_dir, filename)

                    # 读取源文件
                    csv_df = pd.read_csv(source_path)

                    # 删除指定列（如果存在）
                    columns_to_drop = ["Liquid Precipitation Depth (1 Hour)", "Liquid Precipitation Depth (6 Hour)"]
                    csv_df = csv_df.drop(columns=[col for col in columns_to_drop if col in csv_df.columns], axis=1)

                    # 将值为 -9999 的数据替换为 NaN
                    csv_df.replace(-9999, np.nan, inplace=True)

                    # 使用前向填充和后向填充处理缺失值
                    csv_df.fillna(method='ffill', inplace=True)  # 前向填充
                    csv_df.fillna(method='bfill', inplace=True)  # 后向填充

                    # 获取该区站号对应的气象站基本信息
                    station_info = df[df['区站号'] == station_id].iloc[0]
                    province = station_info['省份']
                    station_name = station_info['站名']
                    latitude = station_info['纬度（度分）']
                    longitude = station_info['经度（度分）']
                    pressure_sensor_height = station_info['气压传感器拔海高度（米）']
                    observation_field_height = station_info['观测场拔海高度（米）']

                    # 将气象站基本信息添加到CSV文件中
                    csv_df['省份'] = province
                    csv_df['区站号'] = station_id
                    csv_df['站名'] = station_name
                    csv_df['纬度（度分）'] = latitude
                    csv_df['经度（度分）'] = longitude
                    csv_df['气压传感器拔海高度（米）'] = pressure_sensor_height
                    csv_df['观测场拔海高度（米）'] = observation_field_height
                    print(csv_df.columns.tolist())  # 查看所有列名

                    # 将时间列合并为一个日期列
                    csv_df['Date'] = pd.to_datetime(csv_df[['Observation Year', 'Observation Month', 'Observation Day']])

                    # 按天聚合数据
                    daily_df = csv_df.groupby('Date').agg({
                        'Air Temperature': 'mean',  # 计算每天的平均气温
                        'Dew Point Temperature': 'mean',  # 计算每天的平均露点温度
                        'Sea Level Pressure': 'mean',  # 计算每天的平均气压
                        'Wind Direction': lambda x: x.mode().iloc[0],  # 计算每天的主导风向
                        'Wind Speed Rate': 'mean',  # 计算每天的平均风速
                        'Sky Condition Total Coverage Code': 'mean',  # 计算每天的平均天空状况代码
                        '省份': 'first',  # 保留省份信息
                        '区站号': 'first',  # 保留区站号信息
                        '站名': 'first',  # 保留站名信息
                        '纬度（度分）': 'first',  # 保留纬度信息
                        '经度（度分）': 'first',  # 保留经度信息
                        '气压传感器拔海高度（米）': 'first',  # 保留气压传感器高度信息
                        '观测场拔海高度（米）': 'first'  # 保留观测场高度信息
                    }).reset_index()

                    # 保存更新后的CSV文件
                    daily_df.to_csv(target_path, index=False)
                    print(f"已更新文件: {filename} 并保存到 {target_path}")

print("任务完成！")