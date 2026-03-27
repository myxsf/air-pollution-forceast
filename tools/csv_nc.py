# #PM2.5
# import pandas as pd
# import numpy as np
# import netCDF4
# # lat_col='latitude', lon_col='longitude', data_col='elevation'
# def csv_to_nc(csv_file_path, nc_file_path, lat_col='lat', lon_col='lon', data_col='PM2.5'):
#     """
#     将 CSV 文件转换为 NetCDF 文件（不考虑时间列）

#     参数:
#     csv_file_path (str): CSV 文件路径
#     nc_file_path (str): 输出 NetCDF 文件路径
#     lat_col (str): 纬度列名，默认为 'lat'
#     lon_col (str): 经度列名，默认为 'lon'
#     data_col (str): 数据列名，默认为 'PM2.5'
#     """
#     try:
#         # 读取 CSV 文件
#         df = pd.read_csv(csv_file_path)

#         # 提取经纬度范围
#         lats = np.sort(df[lat_col].unique())
#         lons = np.sort(df[lon_col].unique())
        
#         # 检查纬度顺序
#         if lats[0] < lats[-1]:
#             print("警告: 纬度数据是从南到北排列的，将反转纬度顺序")
#             lats = lats[::-1]
        
#         # 检查经度顺序
#         if lons[0] > lons[-1]:
#             print("警告: 经度数据是从东到西排列的，将反转经度顺序")
#             lons = lons[::-1]
        
#         print(f"纬度范围: {lats[0]} 到 {lats[-1]}")
#         print(f"经度范围: {lons[0]} 到 {lons[-1]}")

#         # 创建 NetCDF 文件
#         nc = netCDF4.Dataset(nc_file_path, 'w', format='NETCDF4')

#         # 创建维度
#         nc.createDimension('lat', len(lats))
#         nc.createDimension('lon', len(lons))

#         # 创建变量
#         lat_var = nc.createVariable('lat', np.float64, ('lat',))
#         lon_var = nc.createVariable('lon', np.float64, ('lon',))
#         data_var = nc.createVariable(data_col, np.float32, ('lat', 'lon'))

#         # 设置变量属性
#         lat_var.units = 'degrees_north'
#         lon_var.units = 'degrees_east'
#         data_var.units = 'μg/m³'
#         data_var.long_name = 'PM2.5 Concentration'

#         # 写入坐标数据
#         lat_var[:] = lats
#         lon_var[:] = lons

#         # 创建映射字典
#         lat_idx_map = {lat: idx for idx, lat in enumerate(lats)}
#         lon_idx_map = {lon: idx for idx, lon in enumerate(lons)}

#         # 创建一个空的二维数组
#         data_array = np.full((len(lats), len(lons)), np.nan, dtype=np.float32)

#         # 填充数据
#         for idx, row in df.iterrows():
#             try:
#                 lat = row[lat_col]
#                 lon = row[lon_col]

#                 if lat in lat_idx_map and lon in lon_idx_map:
#                     lat_idx = lat_idx_map[lat]
#                     lon_idx = lon_idx_map[lon]
#                     data_array[lat_idx, lon_idx] = row[data_col]
#                 else:
#                     print(f"跳过行 {idx}: 纬度或经度值未找到 ({lat}, {lon})")
#             except Exception as e:
#                 print(f"跳过行 {idx}: {e}")

#         data_var[:] = data_array

#         # 添加全局属性
#         nc.title = 'PM2.5 Data'
#         nc.institution = 'Your Institution'
#         nc.source = 'CSV to NetCDF Conversion'
#         nc.contact = 'Your Contact Information'

#         # 关闭 NetCDF 文件
#         nc.close()

#         print(f"已将 CSV 文件转换为 NetCDF 文件并保存到 {nc_file_path}")

#     except Exception as e:
#         print(f"转换过程中出错: {e}")

# if __name__ == "__main__":
#     # 指定文件路径
#     csv_file_path = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/satellite_dataset/satellite_shanghai_pm25_202301.csv'
#     nc_file_path = '/Volumes/Elements/AirQualityAnalysis/样例数据及说明/satellite_dataset/SHANGHAI_PM2.5_M1K_202301_V4.nc'

#     # 转换为 NetCDF 文件
#     csv_to_nc(csv_file_path, nc_file_path)




import pandas as pd
import numpy as np
import netCDF4

def csv_to_nc(csv_file_path, nc_file_path, lat_col='latitude', lon_col='longitude', data_col='elevation'):
    """
    将 CSV 文件转换为 NetCDF 文件（不考虑时间列）

    参数:
    csv_file_path (str): CSV 文件路径
    nc_file_path (str): 输出 NetCDF 文件路径
    lat_col (str): 纬度列名，默认为 'latitude'
    lon_col (str): 经度列名，默认为 'longitude'
    data_col (str): 数据列名，默认为 'elevation'
    """
    try:
        # 读取 CSV 文件
        df = pd.read_csv(csv_file_path)

        # 提取经纬度范围
        lats = np.sort(df[lat_col].unique())
        lons = np.sort(df[lon_col].unique())
        
        # 检查纬度顺序
        if lats[0] < lats[-1]:
            print("警告: 纬度数据是从南到北排列的，将反转纬度顺序")
            lats = lats[::-1]
        
        # 检查经度顺序
        if lons[0] > lons[-1]:
            print("警告: 经度数据是从东到西排列的，将反转经度顺序")
            lons = lons[::-1]
        
        print(f"纬度范围: {lats[0]} 到 {lats[-1]}")
        print(f"经度范围: {lons[0]} 到 {lons[-1]}")

        # 创建 NetCDF 文件
        nc = netCDF4.Dataset(nc_file_path, 'w', format='NETCDF4')

        # 创建维度
        nc.createDimension('lat', len(lats))
        nc.createDimension('lon', len(lons))

        # 创建变量
        lat_var = nc.createVariable('lat', np.float64, ('lat',))
        lon_var = nc.createVariable('lon', np.float64, ('lon',))
        data_var = nc.createVariable(data_col, np.float32, ('lat', 'lon'))

        # 设置变量属性
        lat_var.units = 'degrees_north'
        lon_var.units = 'degrees_east'
        data_var.units = 'meters'
        data_var.long_name = 'Elevation'

        # 写入坐标数据
        lat_var[:] = lats
        lon_var[:] = lons

        # 创建映射字典
        lat_idx_map = {lat: idx for idx, lat in enumerate(lats)}
        lon_idx_map = {lon: idx for idx, lon in enumerate(lons)}

        # 创建一个空的二维数组
        data_array = np.full((len(lats), len(lons)), np.nan, dtype=np.float32)

        # 填充数据
        for idx, row in df.iterrows():
            try:
                lat = row[lat_col]
                lon = row[lon_col]

                if lat in lat_idx_map and lon in lon_idx_map:
                    lat_idx = lat_idx_map[lat]
                    lon_idx = lon_idx_map[lon]
                    data_array[lat_idx, lon_idx] = row[data_col]
                else:
                    print(f"跳过行 {idx}: 纬度或经度值未找到 ({lat}, {lon})")
            except Exception as e:
                print(f"跳过行 {idx}: {e}")

        data_var[:] = data_array

        # 添加全局属性
        nc.title = 'Elevation Data'
        nc.institution = 'Your Institution'
        nc.source = 'CSV to NetCDF Conversion'
        nc.contact = 'Your Contact Information'

        # 关闭 NetCDF 文件
        nc.close()

        print(f"已将 CSV 文件转换为 NetCDF 文件并保存到 {nc_file_path}")

    except Exception as e:
        print(f"转换过程中出错: {e}")

if __name__ == "__main__":
    # 指定文件路径
    csv_file_path = '/Users/xiangzai/Desktop/中科院/final/data/卫星数据/乌鲁木齐pm2.5数据集/2013/CHAP_PM2.5_D1K_20130101_V4_乌鲁木齐.csv'
    nc_file_path = '/Users/xiangzai/Desktop/中科院/final/data/卫星数据/乌鲁木齐pm2.5数据集/nc文件'

    # 转换为 NetCDF 文件
    csv_to_nc(csv_file_path, nc_file_path)