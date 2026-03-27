'''
Field 1: 观测年份（Observation Year）
Field 2: 观测月份（Observation Month）
Field 3: 观测日（Observation Day）
Field 4: 观测小时（Observation Hour）
Field 5: 空气温度（Air Temperature），单位：摄氏度，缩放因子：10
Field 6: 露点温度（Dew Point Temperature），单位：摄氏度，缩放因子：10
Field 7: 海平面气压（Sea Level Pressure），单位：百帕，缩放因子：10
Field 8: 风向（Wind Direction），单位：角度
Field 9: 风速（Wind Speed Rate），单位：米/秒，缩放因子：10
Field 10: 总云量代码（Sky Condition Total Coverage Code）
Field 11: 一小时降水量（Liquid Precipitation Depth Dimension - One Hour Duration），单位：毫米，缩放因子：10
Field 12: 六小时降水量（Liquid Precipitation Depth Dimension - Six Hour Duration），单位：毫米，缩放因子：10


解释:
Field 1: 2014（观测年份）
Field 2: 01（观测月份）
Field 3: 01（观测日）
Field 4: 00（观测小时）
Field 5: 126 → 12.6°C（空气温度）
Field 6: 11 → 1.1°C（露点温度）
# Field 7: 10212 → 1021.2 hPa（海平面气压）
Field 8: 150 → 150°（风向）
Field 9: 20 → 2.0 m/s（风速）
# Field 10: 0（总云量代码）
# Field 11: -9999（一小时降水量，缺失值）
# Field 12: -9999（六小时降水量，缺失值）
'''
# # 打开文件
# with open('/Volumes/Elements/AirQualityAnalysis/气象数据/china_isd_lite_2014/450070-99999-2014', 'r') as file:
#     # 读取文件内容
#     lines = file.readlines()

# # 打印前10行内容
# for line in lines[:10]:
#     print(line.strip())



# import os
# import csv

# # 指定根目录
# root_dir = '/Volumes/Elements/AirQualityAnalysis/气象数据'
# out_put = '/Volumes/Elements/AirQualityAnalysis/data/met_dataset'
# # 遍历根目录下的所有文件夹
# for folder_name in os.listdir(root_dir):
#     # 检查是否是文件夹且以 china_isd_lite_ 开头
#     if os.path.isdir(os.path.join(root_dir, folder_name)) and folder_name.startswith('china_isd_lite_'):
#         folder_path = os.path.join(root_dir, folder_name)

#         # 遍历文件夹中的所有文件
#         for file_name in os.listdir(folder_path):
#             # 检查是否是文件
#             if os.path.isfile(os.path.join(folder_path, file_name)):
#                 file_path = os.path.join(folder_path, file_name)

#                 # 打开文件并读取内容
#                 with open(file_path, 'r') as file:
#                     lines = file.readlines()

#                 # 创建 CSV 文件路径
#                 csv_file_name = os.path.splitext(file_name)[0] + '.csv'
#                 out_put_path = os.path.join(out_put, folder_name)
#                 os.makedirs(out_put_path, exist_ok=True)
#                 csv_file_path = os.path.join(out_put_path, csv_file_name)

#                 # 将内容写入 CSV 文件
#                 with open(csv_file_path, 'w', newline='') as csv_file:
#                     writer = csv.writer(csv_file)

#                     # 写入标题行（如果需要）
#                     # writer.writerow(['列1', '列2', '列3'])  # 根据实际数据结构调整

#                     # 写入数据行
#                     for line in lines:
#                         writer.writerow([line.strip()])  # 假设每行是一个字段，根据实际数据结构调整

#                 print(f"已将 {file_name} 转换为 {csv_file_name}")


import os
import csv

# 指定根目录
root_dir = '/Users/xiangzai/Desktop/中科院/气象数据/2019-2023中国气象数据'
out_put = '/Users/xiangzai/Desktop/中科院/气象数据'

# 遍历根目录下的所有文件夹
for folder_name in os.listdir(root_dir):
    # 检查是否是文件夹且以 china_isd_lite_ 开头
    if os.path.isdir(os.path.join(root_dir, folder_name)) and folder_name.startswith('china_isd_lite_'):
        folder_path = os.path.join(root_dir, folder_name)

        # 遍历文件夹中的所有文件
        for file_name in os.listdir(folder_path):
            # 检查是否是文件
            if os.path.isfile(os.path.join(folder_path, file_name)):
                file_path = os.path.join(folder_path, file_name)

                try:
                    # 打开文件并读取内容
                    with open(file_path, 'r', encoding='latin-1') as file:
                        lines = file.readlines()
                except Exception as e:
                    print(f"读取文件 {file_name} 时出错: {e}")
                    continue

                # 创建 CSV 文件路径
                csv_file_name = os.path.splitext(file_name)[0] + '.csv'
                out_put_path = os.path.join(out_put, folder_name)
                os.makedirs(out_put_path, exist_ok=True)
                csv_file_path = os.path.join(out_put_path, csv_file_name)

                # 定义 CSV 文件的列名
                headers = [
                    'Observation Year', 'Observation Month', 'Observation Day', 'Observation Hour',
                    'Air Temperature', 'Dew Point Temperature', 'Sea Level Pressure',
                    'Wind Direction', 'Wind Speed Rate', 'Sky Condition Total Coverage Code',
                    'Liquid Precipitation Depth (1 Hour)', 'Liquid Precipitation Depth (6 Hour)'
                ]

                # 将内容写入 CSV 文件
                with open(csv_file_path, 'w', newline='', encoding='utf-8') as csv_file:
                    writer = csv.writer(csv_file)

                    # 写入标题行
                    writer.writerow(headers)

                    # 写入数据行
                    for line in lines:
                        # 解析每行数据
                        try:
                            # 提取每个字段
                            year = line[0:4].strip()
                            month = line[5:7].strip()
                            day = line[8:11].strip()
                            hour = line[11:13].strip()

                            air_temp = line[13:19].strip()
                            dew_point_temp = line[19:25].strip()
                            sea_level_pressure = line[25:31].strip()
                            wind_direction = line[31:37].strip()
                            wind_speed = line[37:43].strip()
                            sky_condition = line[43:49].strip()
                            precip_1h = line[49:55].strip()
                            precip_6h = line[55:61].strip()

                            # 将解析后的数据写入 CSV
                            writer.writerow([
                                year, month, day, hour,
                                air_temp, dew_point_temp, sea_level_pressure,
                                wind_direction, wind_speed, sky_condition,
                                precip_1h, precip_6h
                            ])
                        except Exception as e:
                            print(f"解析行 {line.strip()} 时出错: {e}")
                            continue

                print(f"已将 {file_name} 转换为 {csv_file_name}")