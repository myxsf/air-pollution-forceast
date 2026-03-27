import pandas as pd

# 读取 CSV 文件
csv_file = '/Volumes/Elements/AirQualityAnalysis/output/test/all_test_interpolated_data.csv'  # 替换为你的 CSV 文件路径
df_csv = pd.read_csv(csv_file)

# 读取 Excel 文件
excel_file = '/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/shanghai_chinavis_station_info.xlsx'
df_excel = pd.read_excel(excel_file)

# 创建 station_id 到 id 的映射字典
station_id_to_id = dict(zip(df_excel['station_id'], df_excel['id']))

# 替换 CSV 文件中的 station_id 为对应的 id
df_csv['station_id'] = df_csv['station_id'].map(station_id_to_id)

# 保存修改后的 CSV 文件
output_file = '/Volumes/Elements/AirQualityAnalysis/output/test/all_test_interpolated_data.csv'  # 替换为你想要保存的文件路径
df_csv.to_csv(output_file, index=False)

print(f"Station IDs in {csv_file} have been replaced with corresponding IDs and saved to {output_file}")