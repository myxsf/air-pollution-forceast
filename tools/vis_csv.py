
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import griddata

def visualize_csv_data(csv_path, output_image_path):
    """
    读取 CSV 文件并可视化 Elevation 列的数据
    """
    try:
        # 读取 CSV 文件
        df = pd.read_csv(csv_path)
 
        # 提取经纬度和 Elevation 数据
        # lats = df['latitude'].values
        # lons = df['longitude'].values
        # elevation = df['elevation'].values
        lats = df['lat'].values
        lons = df['lon'].values
        elevation = df['U(m/s)'].values

        # # 获取 Elevation 的最小值和最大值
        # min_elevation = np.min(elevation)
        # max_elevation = np.max(elevation)
        min_elevation = np.min(elevation)
        max_elevation = np.max(elevation)

        # 可视化
        plt.figure(figsize=(12, 8))
        plt.scatter(lons, lats, c=elevation, cmap='viridis', s=1, vmin=min_elevation, vmax=max_elevation)
        plt.colorbar(label='U(m/s)')
        plt.title('U(m/s) Visualization')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        # plt.colorbar(label='Elevation (m)')
        # plt.title('Elevation Visualization')
        # plt.xlabel('Longitude')
        # plt.ylabel('Latitude')
        
        # 保存可视化结果
        plt.savefig(output_image_path)
        plt.close()
        print(f"已保存可视化结果到 {output_image_path}")
        
    except Exception as e:
        print(f"可视化过程中出错: {e}")

if __name__ == "__main__":
    # 指定文件路径
    # csv_path = '/Volumes/Elements/AirQualityAnalysis/data/DEM_dataset/全省范围的地形（范围和省份行政边界一致）/new_上海市.csv'
    # output_image_path = '/Volumes/Elements/AirQualityAnalysis/data/DEM_dataset/全省范围的地形（范围和省份行政边界一致）/new_上海市.png'    
    csv_path = '/Volumes/Elements/AirQualityAnalysis/data/chinavis_dataset/CN-Reanalysis2014010100.csv'
    output_image_path = '/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/data/vis/CN-Reanalysis2014010100.png'    

    # 可视化
    visualize_csv_data(csv_path, output_image_path)
    

