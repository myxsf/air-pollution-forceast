# import os
# import yaml
# import rasterio
# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np

# # # 1. 从 config.yaml 读取配置
# # config_path = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/config.yaml"
# # with open(config_path, "r") as f:
# #     config = yaml.safe_load(f)

# # 2. 获取 TIF 文件路径和可视化保存路径
# DEM_dataset_dir = '/Volumes/Elements/AirQualityAnalysis/data/DEM_dataset/全省范围的地形（范围和省份行政边界一致）'
# vis_dir = '/Volumes/Elements/AirQualityAnalysis/data/DEM_dataset/全省范围的地形（范围和省份行政边界一致）' # 替换为实际配置中的路径字段

# # 确保 vis_dir 存在，如果不存在则创建
# os.makedirs(vis_dir, exist_ok=True)

# # 3. 遍历 DEM_dataset_dir 中的所有 .tif 文件
# for filename in os.listdir(DEM_dataset_dir):
#     if filename.endswith(".tif"):
#         tif_path = os.path.join(DEM_dataset_dir, filename)
        
#         try:
#             # 读取 TIF 文件
#             with rasterio.open(tif_path) as src:
#                 # 获取元数据
#                 meta = src.meta
#                 # 读取所有波段的数据
#                 data = src.read()
                
#                 # 获取经纬度信息
#                 transform = src.transform
#                 height = src.height
#                 width = src.width
                
#                 # 创建经纬度网格
#                 lons = np.arange(width) * transform[0] + transform[2]
#                 lats = np.arange(height) * transform[4] + transform[5]
#                 lons, lats = np.meshgrid(lons, lats)
                
#                 # 将数据展平并创建 DataFrame
#                 df = pd.DataFrame({
#                     'latitude': lats.flatten(),
#                     'longitude': lons.flatten(),
#                 })
                
#                 # 如果有多个波段，添加每个波段的值
#                 for i in range(data.shape[0]):
#                     df[f'band_{i+1}'] = data[i].flatten()
                
#                 # 保存为 CSV 文件
#                 csv_filename = os.path.splitext(filename)[0] + '.csv'
#                 csv_path = os.path.join(vis_dir, csv_filename)
#                 df.to_csv(csv_path, index=False)
#                 print(f"已将 {filename} 转换为 {csv_filename}")
                
#                 # 可视化
#                 plt.figure(figsize=(12, 8))
#                 plt.imshow(data[0], extent=[lons.min(), lons.max(), lats.min(), lats.max()], cmap='viridis')
#                 plt.colorbar(label='Value')
#                 plt.title(f'{filename} Visualization')
#                 plt.xlabel('Longitude')
#                 plt.ylabel('Latitude')
                
#                 # 保存可视化结果
#                 vis_filename = os.path.splitext(filename)[0] + '.png'
#                 vis_path = os.path.join(vis_dir, vis_filename)
#                 plt.savefig(vis_path)
#                 plt.close()
#                 print(f"已保存可视化结果到 {vis_filename}")
                
#         except Exception as e:
#             print(f"处理文件 {filename} 时出错: {e}")




import os
import yaml
import rasterio
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 2. 获取 TIF 文件路径和可视化保存路径
# DEM_dataset_dir = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/satellite_dataset'
# vis_dir = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/satellite_dataset'  # 替换为实际配置中的路径字段
DEM_dataset_dir = '/Volumes/Elements/AirQualityAnalysis/output/tif/PM2.5_1'
vis_dir = '/Volumes/Elements/AirQualityAnalysis/output/tif/PM2.5_1_csv'  # 替换为实际配置中的路径字段

# 确保 vis_dir 存在，如果不存在则创建
os.makedirs(vis_dir, exist_ok=True)

def tif_to_csv(tif_path, csv_path):
    """
    将 TIF 文件转换为 CSV 文件
    """
    try:
        with rasterio.open(tif_path) as src:
            # 获取元数据
            meta = src.meta
            # 读取所有波段的数据
            data = src.read()
            
            # 获取经纬度信息
            transform = src.transform
            height = src.height
            width = src.width
            
            # 创建经纬度网格
            lons = np.arange(width) * transform[0] + transform[2]
            lats = np.arange(height) * transform[4] + transform[5]
            lons, lats = np.meshgrid(lons, lats)
            
            # 将数据展平并创建 DataFrame
            df = pd.DataFrame({
                'lat': lats.flatten(),
                'lon': lons.flatten(),
            })
            
            # 如果有多个波段，添加每个波段的值
            for i in range(data.shape[0]):
                df[f'band_{i+1}'] = data[i].flatten()
            
            # 保存为 CSV 文件
            df.to_csv(csv_path, index=False)
            print(f"已将 {tif_path} 转换为 {csv_path}")
            
    except Exception as e:
        print(f"处理文件 {tif_path} 转换为 CSV 时出错: {e}")

# def visualize_tif(tif_path, vis_path):
#     """
#     对 TIF 文件进行可视化并保存为图像
#     """
#     try:
#         with rasterio.open(tif_path) as src:
#             # 读取所有波段的数据
#             data = src.read()
            
#             # 获取经纬度信息
#             transform = src.transform
#             height = src.height
#             width = src.width
            
#             # 创建经纬度网格
#             lons = np.arange(width) * transform[0] + transform[2]
#             lats = np.arange(height) * transform[4] + transform[5]
#             lons, lats = np.meshgrid(lons, lats)
            
#             # 可视化
#             plt.figure(figsize=(12, 8))
#             plt.imshow(data[0], extent=[lons.min(), lons.max(), lats.min(), lats.max()], cmap='viridis')
#             plt.colorbar(label='Value')
#             plt.title(f'{os.path.basename(tif_path)} Visualization')
#             plt.xlabel('Longitude')
#             plt.ylabel('Latitude')
            
#             # 保存可视化结果
#             plt.savefig(vis_path)
#             plt.close()
#             print(f"已保存可视化结果到 {vis_path}")
            
#     except Exception as e:
#         print(f"处理文件 {tif_path} 可视化时出错: {e}")

# 3. 遍历 DEM_dataset_dir 中的所有 .tif 文件
for filename in os.listdir(DEM_dataset_dir):
    if filename.endswith(".tif"):
        tif_path = os.path.join(DEM_dataset_dir, filename)
        
        # 转换为 CSV
        csv_filename = os.path.splitext(filename)[0] + '.csv'
        csv_path = os.path.join(vis_dir, csv_filename)
        tif_to_csv(tif_path, csv_path)
        
        # # 可视化
        # vis_filename = os.path.splitext(filename)[0] + '.png'
        # vis_path = os.path.join(vis_dir, vis_filename)
        # visualize_tif(tif_path, vis_path)