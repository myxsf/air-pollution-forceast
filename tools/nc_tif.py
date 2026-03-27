# import netCDF4
# import rasterio
# from rasterio.transform import from_origin
# import numpy as np

# def nc_to_tif(nc_file_path, tif_file_path, variable_name, lat_var_name='lat', lon_var_name='lon'):
#     """
#     将 NetCDF 文件转换为 GeoTIFF 文件

#     参数:
#     nc_file_path (str): NetCDF 文件路径
#     tif_file_path (str): 输出 GeoTIFF 文件路径
#     variable_name (str): 要转换的变量名称
#     lat_var_name (str): 纬度变量名称，默认为 'lat'
#     lon_var_name (str): 经度变量名称，默认为 'lon'
#     """
#     try:
#         # 打开 NetCDF 文件
#         nc = netCDF4.Dataset(nc_file_path, 'r')

#         # 提取变量数据
#         var = nc.variables[variable_name][:]
        
#         # 提取经纬度数据
#         lats = nc.variables[lat_var_name][:]
#         lons = nc.variables[lon_var_name][:]

#         # 确保数据是二维的
#         if len(var.shape) == 2:
#             data = var
#         elif len(var.shape) == 3:
#             # 如果是三维数据，取第一个时间步
#             data = var[0, :, :]
#         else:
#             raise ValueError("不支持的变量维度")

#         # 创建变换矩阵
#         min_lon, max_lon = np.min(lons), np.max(lons)
#         min_lat, max_lat = np.min(lats), np.max(lats)
#         res_lon = (max_lon - min_lon) / (len(lons) - 1)
#         res_lat = (max_lat - min_lat) / (len(lats) - 1)
#         transform = from_origin(min_lon, max_lat, res_lon, res_lat)

#         # 创建 TIF 文件的元数据
#         profile = {
#             'driver': 'GTiff',
#             'height': len(lats),
#             'width': len(lons),
#             'count': 1,
#             'dtype': data.dtype,
#             'crs': 'EPSG:4326',  # WGS84
#             'transform': transform,
#             'compress': 'lzw'
#         }

#         # 保存为 TIF 文件
#         with rasterio.open(tif_file_path, 'w', **profile) as dst:
#             dst.write(data.astype(profile['dtype']), 1)

#         print(f"已将 NetCDF 文件转换为 GeoTIFF 文件并保存到 {tif_file_path}")
        
#     except Exception as e:
#         print(f"转换过程中出错: {e}")

# if __name__ == "__main__":
#     # 指定文件路径
#     nc_file_path = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/satellite_dataset/CHAP_PM2.5_M1K_202301_V4.nc'
#     tif_file_path = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/satellite_dataset/CHAP_PM2.5_M1K_202301_V4.tif'
#     variable_name = 'PM2.5'  # 替换为您的变量名称

#     # 转换为 TIF 文件
#     nc_to_tif(nc_file_path, tif_file_path, variable_name)

# #PM2.5
# import netCDF4
# import rasterio
# from rasterio.transform import from_origin
# import numpy as np

# def nc_to_tif(nc_file_path, tif_file_path, variable_name, lat_var_name='lat', lon_var_name='lon'):
#     """
#     将 NetCDF 文件转换为 GeoTIFF 文件

#     参数:
#     nc_file_path (str): NetCDF 文件路径
#     tif_file_path (str): 输出 GeoTIFF 文件路径
#     variable_name (str): 要转换的变量名称
#     lat_var_name (str): 纬度变量名称，默认为 'lat'
#     lon_var_name (str): 经度变量名称，默认为 'lon'
#     """
#     try:
#         # 打开 NetCDF 文件
#         nc = netCDF4.Dataset(nc_file_path, 'r')

#         # 提取变量数据
#         var = nc.variables[variable_name][:]
        
#         # 提取经纬度数据
#         lats = nc.variables[lat_var_name][:]
#         lons = nc.variables[lon_var_name][:]

#         # 检查数据是否为空或无效
#         if np.all(np.isnan(var)):
#             raise ValueError("数据为空，无法生成 GeoTIFF 文件")

#         print(f"数据形状: {var.shape}")
#         print(f"数据类型: {var.dtype}")
#         print(f"数据范围: min={np.nanmin(var)}, max={np.nanmax(var)}")
#         print(f"无效值比例: {np.isnan(var).sum() / var.size * 100:.2f}%")

#         # 确保数据是二维的
#         if len(var.shape) == 2:
#             data = var
#         elif len(var.shape) == 3:
#             # 如果是三维数据，取第一个时间步
#             data = var[0, :, :]
#         else:
#             raise ValueError("不支持的变量维度")

#         # 替换无效值为 0
#         # data = np.nan_to_num(data, nan=0.0)

#         # # 使用数据的最小值和最大值
#         # valid_min = np.nanmin(data)
#         # valid_max = np.nanmax(data)
#         # data = np.clip(data, valid_min, valid_max)

#         # # 将数据转换为 8 位整数
#         # data = (data - valid_min) / (valid_max - valid_min) * 255
#         # data = data.astype(np.uint8)

#         # 创建变换矩阵
#         min_lon, max_lon = np.min(lons), np.max(lons)
#         min_lat, max_lat = np.min(lats), np.max(lats)
#         res_lon = (max_lon - min_lon) / (len(lons) - 1)
#         res_lat = (max_lat - min_lat) / (len(lats) - 1)
#         transform = from_origin(min_lon, max_lat, res_lon, res_lat)

#         # 创建 TIF 文件的元数据
#         profile = {
#             'driver': 'GTiff',
#             'height': len(lats),
#             'width': len(lons),
#             'count': 1,
#             'dtype': 'uint8',
#             'crs': 'EPSG:4326',  # WGS84
#             'transform': transform,
#             'compress': 'lzw',
#             'nodata': 0
#         }

#         # 保存为 TIF 文件
#         with rasterio.open(tif_file_path, 'w', **profile) as dst:
#             dst.write(data, 1)

#         print(f"已将 NetCDF 文件转换为 GeoTIFF 文件并保存到 {tif_file_path}")
        
#     except Exception as e:
#         print(f"转换过程中出错: {e}")

# if __name__ == "__main__":
#     # 指定文件路径
#     nc_file_path = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/satellite_dataset/SHANGHAI_PM2.5_M1K_202301_V4.nc'
#     tif_file_path = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/satellite_dataset/SHANGHAI_PM2.5_M1K_202301_V4.tif'
#     variable_name = 'PM2.5'  # 替换为您的变量名称

#     # 转换为 TIF 文件
#     nc_to_tif(nc_file_path, tif_file_path, variable_name)


# import netCDF4
# import rasterio
# from rasterio.transform import from_origin
# import numpy as np

# def nc_to_tif(nc_file_path, tif_file_path, variable_name, lat_var_name='latitude', lon_var_name='longitude'):
#     """
#     将 NetCDF 文件转换为 GeoTIFF 文件

#     参数:
#     nc_file_path (str): NetCDF 文件路径
#     tif_file_path (str): 输出 GeoTIFF 文件路径
#     variable_name (str): 要转换的变量名称
#     lat_var_name (str): 纬度变量名称，默认为 'latitude'
#     lon_var_name (str): 经度变量名称，默认为 'longitude'
#     """
#     try:
#         # 打开 NetCDF 文件
#         nc = netCDF4.Dataset(nc_file_path, 'r')

#         # 提取变量数据
#         var = nc.variables[variable_name][:]
        
#         # 提取经纬度数据
#         lats = nc.variables[lat_var_name][:]
#         lons = nc.variables[lon_var_name][:]

#         # 检查数据是否为空或无效
#         if np.all(np.isnan(var)):
#             raise ValueError("数据为空，无法生成 GeoTIFF 文件")

#         print(f"数据形状: {var.shape}")
#         print(f"数据类型: {var.dtype}")
#         print(f"数据范围: min={np.nanmin(var)}, max={np.nanmax(var)}")
#         print(f"无效值比例: {np.isnan(var).sum() / var.size * 100:.2f}%")

#         # 确保数据是二维的
#         if len(var.shape) == 2:
#             data = var
#         elif len(var.shape) == 3:
#             # 如果是三维数据，取第一个时间步
#             data = var[0, :, :]
#         else:
#             raise ValueError("不支持的变量维度")

#         # # 替换无效值为 0
#         # data = np.nan_to_num(data, nan=0.0)

#         # 使用数据的最小值和最大值
#         valid_min = np.nanmin(data)
#         valid_max = np.nanmax(data)
#         data = np.clip(data, valid_min, valid_max)

#         # 将数据转换为 8 位整数
#         data = (data - valid_min) / (valid_max - valid_min) * 255
#         data = data.astype(np.uint8)
#         print(data)

#         # 创建变换矩阵
#         min_lon, max_lon = np.min(lons), np.max(lons)
#         min_lat, max_lat = np.min(lats), np.max(lats)
#         res_lon = (max_lon - min_lon) / (len(lons) - 1)
#         res_lat = (max_lat - min_lat) / (len(lats) - 1)
#         transform = from_origin(min_lon, max_lat, res_lon, res_lat)

#         # 创建 TIF 文件的元数据
#         profile = {
#             'driver': 'GTiff',
#             'height': len(lats),
#             'width': len(lons),
#             'count': 1,
#             'dtype': 'uint8',
#             'crs': 'EPSG:4326',  # WGS84
#             'transform': transform,
#             'compress': 'lzw',
#             'nodata': 0
#         }

#         # 保存为 TIF 文件
#         with rasterio.open(tif_file_path, 'w', **profile) as dst:
#             dst.write(data, 1)

#         print(f"已将 NetCDF 文件转换为 GeoTIFF 文件并保存到 {tif_file_path}")
        
#     except Exception as e:
#         print(f"转换过程中出错: {e}")

# if __name__ == "__main__":
#     # 指定文件路径
#     nc_file_path = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/dem_dataset/shanghai.nc'
#     tif_file_path = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/dem_dataset/new_shanghai.tif'
#     variable_name = 'elevation'  # 替换为您的变量名称

#     # 转换为 TIF 文件
#     nc_to_tif(nc_file_path, tif_file_path, variable_name)

#wind
# import os
# import netCDF4 as nc
# import numpy as np
# import rasterio as rio
# from rasterio.transform import Affine
# from rasterio import crs

# def nc_to_tif(nc_file_path, tif_file_path):
#     """
#     将 nc 文件转换为 tif 文件
#     :param nc_file_path: 输入的 nc 文件路径
#     :param tif_file_path: 输出的 tif 文件路径
#     """
#     # 打开 nc 文件
#     nc_data = nc.Dataset(nc_file_path)
    
#     # 提取变量
#     lon_data = nc_data.variables['lon'][:]
#     lat_data = nc_data.variables['lat'][:]
#     var_name = list(nc_data.variables.keys())[-1]  # 假设最后一个变量是要转换的变量
#     value_data = nc_data.variables[var_name][:]

#     # 获取数据的维度信息
#     n_time, n_lat, n_lon = value_data.shape

#     # 定义地理转换参数
#     transform = Affine.translation(lon_data[0], lat_data[-1]) * Affine.scale(
#         lon_data[1] - lon_data[0], lat_data[-2] - lat_data[-1])

#     # 创建 tif 文件
#     with rio.open(
#         tif_file_path,
#         'w',
#         driver='GTiff',
#         height=n_lat,
#         width=n_lon,
#         count=n_time,  # 每个时间步作为一个波段
#         dtype=value_data.dtype,
#         crs='+proj=latlong',
#         transform=transform,
#     ) as dst:
#         for i in range(n_time):
#             dst.write(value_data[i, :, :], i + 1)

# # 源文件夹路径
# source_dir = "/Volumes/Elements/AirQualityAnalysis/风速数据"
# # 目标文件夹路径
# target_dir = "/Volumes/Elements/AirQualityAnalysis/data/wind_dataset"

# # 确保目标文件夹存在
# os.makedirs(target_dir, exist_ok=True)

# # 遍历源文件夹中的所有 .nc 文件
# for filename in os.listdir(source_dir):
#     if filename.endswith(".nc"):
#         # 构建完整的文件路径
#         nc_file_path = os.path.join(source_dir, filename)
#         # 构建目标 .tif 文件路径
#         tif_file_path = os.path.join(target_dir, filename.replace('.nc', '.tif'))
#         # 转换文件
#         nc_to_tif(nc_file_path, tif_file_path)
#         print(f"已将 {filename} 转换为 {tif_file_path}")

# print("所有文件转换完成！")



# #PM2.5
import os
import netCDF4
import rasterio
from rasterio.transform import from_origin
import numpy as np

def nc_to_tif(nc_file_path, tif_file_path, variable_name, lat_var_name='lat', lon_var_name='lon'):
    """
    将 NetCDF 文件转换为 GeoTIFF 文件

    参数:
    nc_file_path (str): NetCDF 文件路径
    tif_file_path (str): 输出 GeoTIFF 文件路径
    variable_name (str): 要转换的变量名称
    lat_var_name (str): 纬度变量名称，默认为 'lat'
    lon_var_name (str): 经度变量名称，默认为 'lon'
    """
    try:
        # 打开 NetCDF 文件
        nc = netCDF4.Dataset(nc_file_path, 'r')

        # 提取变量数据
        var = nc.variables[variable_name][:]
        
        # 提取经纬度数据
        lats = nc.variables[lat_var_name][:]
        lons = nc.variables[lon_var_name][:]

        # 检查数据是否为空或无效
        if np.all(np.isnan(var)):
            raise ValueError("数据为空，无法生成 GeoTIFF 文件")

        # print(f"数据形状: {var.shape}")
        # print(f"数据类型: {var.dtype}")
        # print(f"数据范围: min={np.nanmin(var)}, max={np.nanmax(var)}")
        # print(f"无效值比例: {np.isnan(var).sum() / var.size * 100:.2f}%")

        # 确保数据是二维的
        if len(var.shape) == 2:
            data = var
        elif len(var.shape) == 3:
            # 如果是三维数据，取第一个时间步
            data = var[0, :, :]
        else:
            raise ValueError("不支持的变量维度")

        # 替换无效值为 0
        # data = np.nan_to_num(data, nan=0.0)

        # # 使用数据的最小值和最大值
        # valid_min = np.nanmin(data)
        # valid_max = np.nanmax(data)
        # data = np.clip(data, valid_min, valid_max)

        # # 将数据转换为 8 位整数
        # data = (data - valid_min) / (valid_max - valid_min) * 255
        # data = data.astype(np.uint8)

        # 创建变换矩阵
        min_lon, max_lon = np.min(lons), np.max(lons)
        min_lat, max_lat = np.min(lats), np.max(lats)
        res_lon = (max_lon - min_lon) / (len(lons) - 1)
        res_lat = (max_lat - min_lat) / (len(lats) - 1)
        transform = from_origin(min_lon, max_lat, res_lon, res_lat)

        # 创建 TIF 文件的元数据
        profile = {
            'driver': 'GTiff',
            'height': len(lats),
            'width': len(lons),
            'count': 1,
            'dtype': 'uint8',
            'crs': 'EPSG:4326',  # WGS84
            'transform': transform,
            'compress': 'lzw',
            'nodata': 0
        }

        # 保存为 TIF 文件
        with rasterio.open(tif_file_path, 'w', **profile) as dst:
            dst.write(data, 1)

        print(f"已将 NetCDF 文件转换为 GeoTIFF 文件并保存到 {tif_file_path}")
        
    except Exception as e:
        print(f"转换过程中出错: {e}")

def process_directory(input_dir, output_dir, variable_name):
    """
    处理输入目录及其子目录中的所有 .nc 文件，并将结果保存到输出目录

    参数:
    input_dir (str): 输入目录路径
    output_dir (str): 输出目录路径
    variable_name (str): 要转换的变量名称
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 遍历输入目录及其子目录
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".nc"):
                nc_file_path = os.path.join(root, file)
                
                # 提取日期信息
                date_str = file.split("_")[3]  # 假设文件名格式为 CHAP_PM2.5_D1K_20240101_V4.nc
                date_str = date_str.split(".")[0]  # 去掉可能的文件扩展名部分
                
                # 生成输出文件名，格式为 2_sat_日期.tif
                tif_file_name = f"2_sat_{date_str}.tif"
                tif_file_path = os.path.join(output_dir, tif_file_name)
                
                # 转换为 TIF 文件
                nc_to_tif(nc_file_path, tif_file_path, variable_name)

if __name__ == "__main__":
    # 输入和输出目录
    input_dir = '/Users/xiangzai/Desktop/中科院/卫星数据/青藏pm2.5数据集/2019'
    output_dir = '/Users/xiangzai/Desktop/中科院'
    variable_name = 'PM2.5'  # 替换为您的变量名称

    # 处理目录中的所有 .nc 文件
    process_directory(input_dir, output_dir, variable_name)