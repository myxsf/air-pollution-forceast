# import json
# import os
# import pandas as pd
# from shapely.geometry import shape, Point
# from shapely.ops import unary_union
# from tqdm import tqdm

# # 获取卫星数据文件夹路径
# # processed_dir = '/Volumes/Elements/AirQualityAnalysis/data/DEM_dataset/全省范围的地形（范围和省份行政边界一致）'
# processed_dir = '/Volumes/Elements/AirQualityAnalysis/China-VIS2021-Challenge/data/source/hour/2014'
# output_dir = '/Volumes/Elements/AirQualityAnalysis/data/chinavis_dataset'
# geojson_file_path = '/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/上海市.geoJson'

# def filter_data_by_geojson(satellite_file_path, geojson_file_path, output_file_path):
#     # 读取geojson文件
#     with open(geojson_file_path, 'r', encoding='utf-8-sig') as f:
#         geojson_data = json.load(f)

#     # 提取上海所有区域的几何形状
#     shanghai_geoms = []
#     for feature in geojson_data['features']:
#         shanghai_geoms.append(shape(feature['geometry']))

#     # 将所有几何形状合并为一个统一的形状
#     shanghai_union = unary_union(shanghai_geoms)

#     # 读取卫星数据
#     satellite_df = pd.read_csv(satellite_file_path)
#     print(satellite_df.columns)
#     # 筛选位于上海区域的卫星数据
#     filtered_data = []
#     for _, row in tqdm(satellite_df.iterrows(), total=len(satellite_df), desc="Filtering points"):
#         # point = Point(row['longitude'], row['latitude'])
#         point = Point(row['lon'], row['lat'])
#         if shanghai_union.contains(point):
#             filtered_data.append(row)

#     # 保存筛选后的数据
#     filtered_df = pd.DataFrame(filtered_data)
#     filtered_df.to_csv(output_file_path, index=False)
#     print(f"筛选后的卫星数据已保存到 {output_file_path}，共 {len(filtered_df)} 个点")

# def process_files(processed_dir, geojson_file_path):
#     # 遍历文件夹中的所有文件
#     for file_name in os.listdir(processed_dir):
#         if file_name.endswith(".csv"):
#             # 构造输入文件路径
#             satellite_file_path = os.path.join(processed_dir, file_name)
            
#             # 构造输出文件路径
#             output_file_name = f"{file_name}"
#             output_file_path = os.path.join(output_dir, output_file_name)
            
#             # 调用筛选函数
#             filter_data_by_geojson(satellite_file_path, geojson_file_path, output_file_path)

# if __name__ == "__main__":
#     print("——————开始裁剪上海区域数据——————")
#     process_files(processed_dir, geojson_file_path)
#     print("——————完成裁剪上海区域数据——————")



# import json
# import os
# import pandas as pd
# from shapely.geometry import shape, Point
# from shapely.ops import unary_union
# from tqdm import tqdm

# # 获取卫星数据文件夹路径
# processed_dir = '/Volumes/Elements/AirQualityAnalysis/chinavis2021挑战赛数据/每日分析数据/201401'
# output_dir = '/Volumes/Elements/AirQualityAnalysis/data/chinavis_dataset_day_shanghai'
# geojson_file_path = '/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/上海市.geoJson'

# def filter_data_by_geojson(satellite_file_path, geojson_file_path, output_file_path):
#     # 读取geojson文件
#     with open(geojson_file_path, 'r', encoding='utf-8-sig') as f:
#         geojson_data = json.load(f)

#     # 提取上海所有区域的几何形状
#     shanghai_geoms = []
#     for feature in geojson_data['features']:
#         shanghai_geoms.append(shape(feature['geometry']))

#     # 将所有几何形状合并为一个统一的形状
#     shanghai_union = unary_union(shanghai_geoms)

#     # 读取卫星数据
#     satellite_df = pd.read_csv(satellite_file_path)
    
#     # 打印原始列名
#     print("原始列名:", satellite_df.columns.tolist())
    
#     # 去掉列名前后的空格
#     satellite_df.columns = satellite_df.columns.str.strip()
    
#     satellite_df = satellite_df.iloc[:, :-1]  # 删除最后一列
#     # 打印清理后的列名
#     print("清理后的列名:", satellite_df.columns.tolist())

#     # 筛选位于上海区域的卫星数据
#     filtered_data = []
#     for _, row in tqdm(satellite_df.iterrows(), total=len(satellite_df), desc="Filtering points"):
#         point = Point(row['lon'], row['lat'])
#         if shanghai_union.contains(point):
#             filtered_data.append(row)

#     # 保存筛选后的数据
#     filtered_df = pd.DataFrame(filtered_data)
#     filtered_df.to_csv(output_file_path, index=False)
#     print(f"筛选后的卫星数据已保存到 {output_file_path}，共 {len(filtered_df)} 个点")

# def process_files(processed_dir, geojson_file_path):
#     # 遍历文件夹中的所有文件
#     for file_name in os.listdir(processed_dir):
#         if file_name.endswith(".csv"):
#             # 构造输入文件路径
#             satellite_file_path = os.path.join(processed_dir, file_name)
            
#             # 构造输出文件路径
#             output_file_name = f"{file_name}"
#             output_file_path = os.path.join(output_dir, output_file_name)
            
#             # 调用筛选函数
#             filter_data_by_geojson(satellite_file_path, geojson_file_path, output_file_path)

# if __name__ == "__main__":
#     print("——————开始裁剪上海区域数据——————")
#     process_files(processed_dir, geojson_file_path)
#     print("——————完成裁剪上海区域数据——————")


# import os
# import json
# import rasterio
# from rasterio.mask import mask
# import geopandas as gpd
# from shapely.ops import unary_union

# # 输入路径和输出路径
# processed_dir_tif = '/Volumes/Elements/AirQualityAnalysis/data/2_sat_preprocess'
# output_dir_tif = '/Volumes/Elements/AirQualityAnalysis/data/shanghai_sat_201401'
# if not os.path.exists(output_dir_tif):
#     os.makedirs(output_dir_tif)

# geojson_file_path = '/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/上海市.geoJson'

# def filter_tiff_by_geojson(satellite_tif_path, geojson_file_path, output_tif_path):
#     # 读取GeoJSON文件
#     geojson_data = gpd.read_file(geojson_file_path)
#     # 合并所有几何形状
#     shanghai_union = geojson_data.geometry.union_all()  # 使用union_all()替代unary_union
#     # 将几何形状转换为GeoPandas的GeoSeries
#     shanghai_gdf = gpd.GeoDataFrame(geometry=[shanghai_union])

#     # 读取GeoTIFF文件
#     with rasterio.open(satellite_tif_path) as src:
#         # 使用mask函数裁剪GeoTIFF
#         out_image, out_transform = mask(src, shanghai_gdf.geometry, crop=True)
#         # 更新元数据
#         out_meta = src.meta.copy()
#         out_meta.update({
#             "driver": "GTiff",
#             "height": out_image.shape[1],
#             "width": out_image.shape[2],
#             "transform": out_transform
#         })

#     # 保存裁剪后的GeoTIFF文件
#     with rasterio.open(output_tif_path, "w", **out_meta) as dest:
#         dest.write(out_image)

# def process_tif_files(processed_dir, geojson_file_path):
#     # 遍历文件夹中的所有GeoTIFF文件
#     for file_name in os.listdir(processed_dir):
#         if "201401" in file_name and file_name.endswith(".tif"):
#             # 构造输入文件路径
#             satellite_tif_path = os.path.join(processed_dir, file_name)
#             # 构造输出文件路径
#             output_tif_name = f"{file_name}"
#             output_tif_path = os.path.join(output_dir_tif, output_tif_name)
#             # 调用裁剪函数
#             filter_tiff_by_geojson(satellite_tif_path, geojson_file_path, output_tif_path)

# if __name__ == "__main__":
#     print("——————开始裁剪上海区域GeoTIFF数据——————")
#     process_tif_files(processed_dir_tif, geojson_file_path)
#     print("——————完成裁剪上海区域GeoTIFF数据——————")


import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point, Polygon
from scipy.interpolate import griddata

# 1. 读取CSV文件并解析数据
def read_and_parse_csv(csv_file):
    """
    读取并解析CSV文件，返回包含监测站数据的DataFrame
    
    参数:
        csv_file (str): CSV文件路径
    
    返回:
        pd.DataFrame: 包含监测站数据的DataFrame
    """
    try:
        # 由于CSV文件格式特殊，使用逐行读取并解析
        data = []
        with open(csv_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            station_data = {}
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip()
                    if key in ['lat', 'lon']:
                        value = float(value)
                    elif key in ['PM2.5(微克每立方米)', 'PM10(微克每立方米)', 'SO2(微克每立方米)', 
                                'NO2(微克每立方米)', 'CO(毫克每立方米)', 'O3(微克每立方米)']:
                        value = float(value)
                    elif key in ['U(m/s)', 'V(m/s)']:
                        value = float(value)
                    elif key in ['TEMP(K)', 'RH(%)', 'PSFC(Pa)']:
                        value = float(value)
                    station_data[key] = value
                else:
                    if station_data:
                        data.append(station_data)
                        station_data = {}
            # 添加最后一个监测站数据
            if station_data:
                data.append(station_data)
        
        # 转换为DataFrame
        df = pd.DataFrame(data)
        return df
    
    except Exception as e:
        print(f"读取CSV文件时出错: {e}")
        return None

# 2. 将监测站数据插值到规则网格上
def interpolate_to_grid(df, grid_resolution=0.01):
    """
    将监测站数据插值到规则网格上
    
    参数:
        df (pd.DataFrame): 包含监测站数据的DataFrame
        grid_resolution (float): 网格分辨率（度）
    
    返回:
        dict: 包含网格数据的字典，键为污染物名称，值为插值后的网格数据
    """
    try:
        # 提取坐标和值
        lons = df['lon'].values
        lats = df['lat'].values
        
        # 定义网格范围
        lon_min, lon_max = lons.min(), lons.max()
        lat_min, lat_max = lats.min(), lats.max()
        
        # 创建网格
        grid_lon = np.arange(lon_min, lon_max + grid_resolution, grid_resolution)
        grid_lat = np.arange(lat_min, lat_max + grid_resolution, grid_resolution)
        grid_lon, grid_lat = np.meshgrid(grid_lon, grid_lat)
        
        # 插值
        grid_data = {}
        for column in df.columns:
            if column in ['PM2.5(微克每立方米)', 'PM10(微克每立方米)', 'SO2(微克每立方米)', 
                         'NO2(微克每立方米)', 'CO(毫克每立方米)', 'O3(微克每立方米)']:
                values = df[column].values
                grid = griddata(
                    (lons, lats),
                    values,
                    (grid_lon, grid_lat),
                    method='linear'  # 使用线性插值
                )
                grid_data[column] = grid
        
        return {
            'grid_lon': grid_lon,
            'grid_lat': grid_lat,
            'data': grid_data
        }
    
    except Exception as e:
        print(f"插值到网格时出错: {e}")
        return None

# 3. 判断点是否在多边形内
def is_point_in_polygon(point, polygon):
    """
    判断点是否在多边形内
    
    参数:
        point (shapely.geometry.Point): 点
        polygon (shapely.geometry.Polygon): 多边形
    
    返回:
        bool: 点是否在多边形内
    """
    try:
        return polygon.contains(point)
    except Exception as e:
        print(f"判断点是否在多边形内时出错: {e}")
        return False

# 4. 筛选上海市范围内的网格数据
def filter_grid_data_in_shanghai(grid_data, shanghai_geojson):
    """
    筛选上海市范围内的网格数据
    
    参数:
        grid_data (dict): 包含网格数据的字典
        shanghai_geojson (str): 上海GeoJSON文件路径
    
    返回:
        dict: 筛选后的网格数据
    """
    try:
        # 读取GeoJSON数据
        gdf = gpd.read_file(shanghai_geojson)
        
        # 合并所有区的边界多边形
        shanghai_polygon = None
        for _, row in gdf.iterrows():
            if shanghai_polygon is None:
                shanghai_polygon = row['geometry']
            else:
                shanghai_polygon = shanghai_polygon.union(row['geometry'])
        
        # 提取网格坐标
        grid_lon = grid_data['grid_lon'].flatten()
        grid_lat = grid_data['grid_lat'].flatten()
        
        # 判断每个网格点是否在上海市范围内
        mask = []
        for lon, lat in zip(grid_lon, grid_lat):
            point = Point(lon, lat)
            mask.append(is_point_in_polygon(point, shanghai_polygon))
        
        # 筛选数据
        filtered_data = {
            'grid_lon': grid_lon[mask],
            'grid_lat': grid_lat[mask],
            'data': {}
        }
        
        for key, value in grid_data['data'].items():
            filtered_data['data'][key] = value.flatten()[mask]
        
        return filtered_data
    
    except Exception as e:
        print(f"筛选上海市范围内的网格数据时出错: {e}")
        return None

# 主函数
def main(csv_file, shanghai_geojson, output_file):
    """
    主函数
    
    参数:
        csv_file (str): CSV文件路径
        shanghai_geojson (str): 上海GeoJSON文件路径
        output_file (str): 输出文件路径
    """
    try:
        # 1. 读取CSV文件并解析数据
        df = read_and_parse_csv(csv_file)
        if df is None or df.empty:
            print("没有数据可处理")
            return
        
        # 2. 将监测站数据插值到规则网格上
        grid_data = interpolate_to_grid(df)
        if grid_data is None:
            print("插值失败")
            return
        
        # 3. 筛选上海市范围内的网格数据
        filtered_data = filter_grid_data_in_shanghai(grid_data, shanghai_geojson)
        if filtered_data is None:
            print("筛选失败")
            return
        
        # 4. 保存结果
        try:
            # 创建输出DataFrame
            output_df = pd.DataFrame({
                'lon': filtered_data['grid_lon'],
                'lat': filtered_data['grid_lat']
            })
            
            # 添加污染物数据
            for key, value in filtered_data['data'].items():
                output_df[key] = value
            
            # 保存为CSV文件
            output_df.to_csv(output_file, index=False)
            print(f"结果已保存到 {output_file}")
        
        except Exception as e:
            print(f"保存结果时出错: {e}")
    
    except Exception as e:
        print(f"主函数执行时出错: {e}")

# 执行
if __name__ == "__main__":
    csv_file = '/Volumes/Elements/AirQualityAnalysis/data/chinavis_dataset_day_shanghai/chinavis_shanghai_20130101.csv'
    shanghai_geojson = '/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/上海市.geoJson'
    output_file = '/Volumes/Elements/AirQualityAnalysis/output/shanghai_filtered_grid_data.csv'
    
    main(csv_file, shanghai_geojson, output_file)