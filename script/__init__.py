import pandas as pd
import numpy as np

# 读取文件
df = pd.read_csv("/Users/xiangzai/Desktop/中科院/final/data/站点数据/挑战赛数据/2013/201301/CN-Reanalysis-daily-2013010100.csv")

# 目标经纬度
target_lat = 43.00470733642578
target_lon = 87.44715881347656

# 计算每个点与目标点的距离
df["dist"] = np.sqrt((df["lat"] - target_lat)**2 + (df["lon"] - target_lon)**2)

# 找到最近点
nearest_point = df.loc[df["dist"].idxmin()]

print("最近点经纬度：", nearest_point["lat"], nearest_point["lon"])
print("PM2.5 值：", nearest_point["PM2.5"])