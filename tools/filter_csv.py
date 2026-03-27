# #1、删除行,列数据改名||针对地形数据,删除高程为-128的行,并改高程名

# import pandas as pd

# # 指定输入和输出文件路径
# input_file_path = '/Volumes/Elements/AirQualityAnalysis/data/DEM_dataset/全省范围的地形（范围和省份行政边界一致）/上海市.csv'
# output_file_path = '/Volumes/Elements/AirQualityAnalysis/data/DEM_dataset/全省范围的地形（范围和省份行政边界一致）/new_上海市.csv'

# # 读取 CSV 文件
# df = pd.read_csv(input_file_path)

# # 删除 band_1 列值为 -128 的行
# filtered_df = df[df['band_1'] != -128]

# # 将 band_1 列名更改为 elevation
# filtered_df = filtered_df.rename(columns={'band_1': 'elevation'})

# # 保存新的 CSV 文件
# filtered_df.to_csv(output_file_path, index=False)
# print(f"已将筛选后的数据保存到 {output_file_path}，共 {len(filtered_df)} 个点")



# #2、读取文件,筛选特定的行||针对站点列表数据,筛选出不同年份的上海地区的站点
# '''
# 21年开始:
# 监测点编码: 1141A, 监测点名称: 普陀
# 监测点编码: 1142A, 监测点名称: 十五厂
# 监测点编码: 1143A, 监测点名称: 虹口
# 监测点编码: 1144A, 监测点名称: 徐汇上师大
# 监测点编码: 1145A, 监测点名称: 杨浦四漂
# 监测点编码: 1146A, 监测点名称: 青浦淀山湖(对照点)
# 监测点编码: 1147A, 监测点名称: 静安监测站
# 监测点编码: 1148A, 监测点名称: 浦东川沙
# 监测点编码: 1149A, 监测点名称: 浦东新区监测站
# 监测点编码: 1150A, 监测点名称: 浦东张江
# 监测点编码: 3265A, 监测点名称: 宝山庙行
# 监测点编码: 3266A, 监测点名称: 崇明上实东滩
# 监测点编码: 3268A, 监测点名称: 嘉定南翔
# 监测点编码: 3269A, 监测点名称: 金山新城
# 监测点编码: 3270A, 监测点名称: 闵行浦江
# 监测点编码: 3271A, 监测点名称: 青浦徐泾
# 监测点编码: 3272A, 监测点名称: 松江图书馆
# 监测点编码: 3273A, 监测点名称: 长宁仙霞
# 监测点编码: 3274A, 监测点名称: 浦东惠南
# 监测点编码: 3544A, 监测点名称: 奉贤南桥新城
# '''
# import os
# import csv
# import re

# # 指定文件夹路径
# folder_path = '/Volumes/Elements/AirQualityAnalysis/data/station_dataset_esc/_站点列表'

# # 获取文件夹中的所有文件
# files = os.listdir(folder_path)

# # 遍历文件
# for file in files:
#     # 检查文件是否为 CSV 文件
#     if file.endswith('.csv'):
#         # 解析文件名中的日期
#         match = re.search(r'(\d{4}\.\d{2}(\.\d{2})?)', file)
#         if match:
#             date_str = match.group(1)
#             # 如果日期是 YYYY.MM 格式，补充日期部分为 01
#             if len(date_str.split('.')) == 2:
#                 date_str += '.01'
#         else:
#             date_str = '未知日期'

#         # 构建文件完整路径
#         file_path = os.path.join(folder_path, file)

#         # 打开并读取 CSV 文件
#         with open(file_path, 'r', encoding='utf-8') as csvfile:
#             reader = csv.DictReader(csvfile)
#             print(f"处理文件: {file}，日期: {date_str}")

#             # 筛选城市为上海的行
#             for row in reader:
#                 if row.get('城市') == '上海':
#                     print(f"监测点编码: {row.get('监测点编码')}, 监测点名称: {row.get('监测点名称')}")




import pandas as pd

# 定义输入输出路径
input_path = "/Volumes/Elements/AirQualityAnalysis/output/station_satellite_mapping_results/all_merged.csv"
output_path = "/Volumes/Elements/AirQualityAnalysis/output/station_satellite_mapping_results/all_merged_selected.csv"

# 读取合并后的数据
df = pd.read_csv(input_path)

# 定义目标列顺序
target_columns = [
    "lat", "lon", "date", "id", "elevation", 
    "U(m/s)", "V(m/s)", "TEMP(K)", "RH(%)", "PSFC(Pa)",
    "PM2.5_station(微克每立方米)", "PM2.5_satellite(微克每立方米)", "PM2.5_diff(微克每立方米)"
]

# 验证列是否存在
missing_cols = [col for col in target_columns if col not in df.columns]
if missing_cols:
    raise ValueError(f"缺失以下关键列：{missing_cols}")

# 筛选并调整列顺序
df_selected = df[target_columns]

# 保存结果
df_selected.to_csv(output_path, index=False)
print(f"处理完成！结果已保存至：{output_path}")



# import pandas as pd

# # 读取两个文件
# all_merged_file = '/Volumes/Elements/AirQualityAnalysis/output/station_satellite_mapping_results/all_merged.csv'
# elevation_file = '/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/station_info_with_elevation.csv'

# all_merged_df = pd.read_csv(all_merged_file)
# elevation_df = pd.read_csv(elevation_file)

# # 合并两个数据框，基于lat和lon匹配
# merged_df = pd.merge(all_merged_df, elevation_df[['lat', 'lon', 'id']], on=['lat', 'lon'], how='left')

# # 保存合并后的数据
# merged_df.to_csv(all_merged_file, index=False)
# print("Elevation column added successfully.")