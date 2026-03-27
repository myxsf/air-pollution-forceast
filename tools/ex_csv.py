import pandas as pd

csv_file_path = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/satellite_dataset/satellite_shanghai_pm25_202301.csv'
# 读取 CSV 文件
df = pd.read_csv(csv_file_path)

# 检查时间列的格式
print(df['date'].unique())

# 检查经纬度列的范围
print(df['lat'].min(), df['lat'].max())
print(df['lon'].min(), df['lon'].max())

# 检查数据列的值
print(df['PM2.5'].describe())