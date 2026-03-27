# import os
# import pandas as pd
# from datetime import datetime

# # 定义源文件夹和目标文件夹
# source_folder = "/Volumes/Elements/AirQualityAnalysis/output/satellite_interpolated_results"
# target_folder = "/Volumes/Elements/AirQualityAnalysis/output/satellite_interpolated_results_month"

# # 如果目标文件夹不存在，则创建它
# if not os.path.exists(target_folder):
#     os.makedirs(target_folder)

# # 获取源文件夹中的所有CSV文件
# files = [f for f in os.listdir(source_folder) if f.startswith('satellite_interpolated_values_') and f.endswith('.csv')]

# # 按日期对文件进行排序
# files.sort(key=lambda x: datetime.strptime(x.split('_')[-1].split('.')[0], '%Y%m%d'))

# # 按月份分组
# monthly_data = {}
# for file in files:
#     # 从文件名中提取日期
#     try:
#         date_part = file.split('_')[-1].split('.')[0]
#         date = datetime.strptime(date_part, '%Y%m%d')
#         year_month = date.strftime('%Y%m')
        
#         # 读取CSV文件
#         file_path = os.path.join(source_folder, file)
#         data = pd.read_csv(file_path)
        
#         # 将数据添加到对应月份的字典中
#         if year_month not in monthly_data:
#             monthly_data[year_month] = []
            
#         monthly_data[year_month].append(data)
#     except Exception as e:
#         print(f"处理文件 {file} 时出错: {e}")

# # 合并每个月份的数据并保存
# for year_month, data_list in monthly_data.items():
#     # 合并每个月份的所有数据
#     combined_data = pd.concat(data_list, ignore_index=True)
    
#     # 按日期排序
#     if 'date' in combined_data.columns:
#         combined_data['date'] = pd.to_datetime(combined_data['date'])
#         combined_data = combined_data.sort_values(by='date')
    
#     # 保存到新的CSV文件
#     output_filename = f"satellite_interpolated_values_{year_month}.csv"
#     output_path = os.path.join(target_folder, output_filename)
#     combined_data.to_csv(output_path, index=False)
    
#     print(f"已保存 {output_filename}")

# print("按月合并完成！")

import os
import pandas as pd

# 定义源文件夹和目标文件夹
source_folder = "/Volumes/Elements/AirQualityAnalysis/output/station_satellite_mapping_results"
target_folder = "/Volumes/Elements/AirQualityAnalysis/output/station_satellite_mapping_results"

# 如果目标文件夹不存在，则创建它
if not os.path.exists(target_folder):
    os.makedirs(target_folder)

# 获取源文件夹中的所有CSV文件
files = [f for f in os.listdir(source_folder) if f.endswith('.csv')]

# 初始化合并数据
combined_data = pd.DataFrame()

# 处理每个文件
for file in files:
    try:
        # 读取CSV文件
        file_path = os.path.join(source_folder, file)
        data = pd.read_csv(file_path)
        
        # 检查是否存在'date'列
        if 'date' not in data.columns:
            print(f"文件 {file} 中没有'date'列，跳过...")
            continue
        
        # 尝试将'date'列转换为字符串类型
        data['date'] = data['date'].astype(str)
        
        # 将数据添加到combined_data中
        combined_data = pd.concat([combined_data, data], ignore_index=True)
        
        print(f"已处理文件 {file}")
    except Exception as e:
        print(f"处理文件 {file} 时出错: {e}")

# 按日期排序
if not combined_data.empty and 'date' in combined_data.columns:
    combined_data['date'] = pd.to_datetime(combined_data['date'], format='%Y%m%d', errors='coerce')
    combined_data = combined_data.dropna(subset=['date'])
    combined_data = combined_data.sort_values(by='date')
else:
    print("警告：合并数据为空或没有有效的'date'列。")

# 保存到新的CSV文件
output_filename = f"all_merged.csv"
output_path = os.path.join(target_folder, output_filename)
combined_data.to_csv(output_path, index=False)

print(f"已保存 {output_filename}")
print("合并完成！")