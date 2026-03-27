import os
import pandas as pd
from netCDF4 import Dataset

# 源文件夹路径
source_dir = "/Users/xiangzai/Desktop/中科院/final/data/卫星数据/青藏pm2.5数据集/2013"
# 目标文件夹路径
target_dir = "/Users/xiangzai/Desktop/中科院/final/data"

# 确保目标文件夹存在
os.makedirs(target_dir, exist_ok=True)

# 遍历源文件夹中的所有 .nc 文件
for filename in os.listdir(source_dir):
    if filename.endswith(".nc"):
        # 构建完整的文件路径
        nc_file_path = os.path.join(source_dir, filename)
        # 打开 .nc 文件
        nc = Dataset(nc_file_path, 'r')

        # 提取变量
        lat = nc.variables['lat'][:]
        lon = nc.variables['lon'][:]
        # time = nc.variables['time'][:]
        # wind = nc.variables['win'][:]
        PM25=nc.variables['PM2.5'][:]

        # 创建一个空的 DataFrame
        data = []

        # 将数据添加到列表中
        for i in range(len(PM25)):
            for j in range(len(lat)):
                for k in range(len(lon)):
                    data.append({
                        'PM2.5': PM25[i],
                        'lat': lat[j],
                        'lon': lon[k],
                        # 'wind': wind[i, j, k]

                    })

        # 关闭 .nc 文件
        nc.close()

        # 将列表转换为 DataFrame
        df = pd.DataFrame(data)

        # 构建目标 .csv 文件路径
        csv_file_path = os.path.join(target_dir, filename.replace('.nc', '.csv'))
        # 保存为 .csv 文件
        df.to_csv(csv_file_path, index=False)
        print(f"已将 {filename} 转换为 {csv_file_path}")

print("所有文件转换完成！")