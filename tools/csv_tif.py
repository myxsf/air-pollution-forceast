# from osgeo import gdal
# import pandas
# import numpy as np

# csv_data = pandas.read_csv(r'D:\MOD\breakpoint.csv')#CSV所在位置
# np_data = np.array(csv_data)
# print(np_data)
# np_data[np_data == -9999] = np.nan
# b4dataset = gdal.Open(r'/Volumes/Elements/AirQualityAnalysis/data/dem_dataset/全省范围的地形（范围和省份行政边界一致）/上海市.tif')#投影信息——将现有投影信息赋给将要生成的tif
# im_geotrans = b4dataset.GetGeoTransform()  # 获取仿射矩阵信息
# im_proj = b4dataset.GetProjection()  # 获取投影信息
# datatype = gdal.GDT_Float64
# driver = gdal.GetDriverByName("GTiff")
# dataset = driver.Create(r'/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/data/tmp_0328_test/alignment/final_results/satellite_premodel/biggestyear.tif', np_data.shape[1], np_data.shape[0], 1, datatype)
# #tif影像存放位置
# dataset.SetGeoTransform(im_geotrans)  # 写入仿射变换参数
# dataset.SetProjection(im_proj)  # 写入投影
# dataset.GetRasterBand(1).WriteArray(np_data)



# #缺失值全为0,黑色,其他数据归一化到1——255
# import pandas as pd
# import numpy as np
# import rasterio
# from rasterio.transform import Affine
# import matplotlib.pyplot as plt
# import os

# # # 输入输出路径
# # csv_path = "/Volumes/Elements/AirQualityAnalysis/result/alignment/final_results/satellite_premodel/satellite_monthly.csv"
# # output_dir = "/Volumes/Elements/AirQualityAnalysis/result/alignment/final_results/satellite_premodel/"

# # # 输入输出路径
# # csv_path = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/data/tmp_0328_test/alignment/final_results/satellite_premodel/satellite_monthly.csv"
# # output_dir = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/data/tmp_0328_test/alignment/final_results/satellite_premodel/"

# csv_path = '/Volumes/Elements/AirQualityAnalysis/data/chinavis_dataset_day_shanghai/satellite_with_interpolated_values_20140101.csv'
# output_dir = '/Volumes/Elements/AirQualityAnalysis/testdata/output'

# # 读取数据
# df = pd.read_csv(csv_path)

# for date, group in df.groupby('date'):
#     try:
#         # 构建规则网格
#         lons = np.sort(group['lon'].unique())
#         lats = np.sort(group['lat'].unique())[::-1]  # 纬度降序
#         # lats = np.sort(group['lat'].unique())

#         # 检查网格规则性
#         lon_diff = np.diff(lons)
#         lat_diff = np.diff(lats)
#         if not (np.allclose(lon_diff, lon_diff[0], atol=1e-4) and
#                 np.allclose(lat_diff, lat_diff[0], atol=1e-4)):
#             print(f"日期 {date}: 网格不规则，跳过")
#             continue

#         # 生成网格数据
#         grid = group.pivot(index='lat', columns='lon', values='PM2.5(微克每立方米)')
#         grid = grid.reindex(index=lats, columns=lons)
#         data = grid.values.astype(np.float32)

#         # 处理缺失值（用np.nan标记）
#         data_nodata = data.copy()
#         data_nodata[np.isnan(data_nodata)] = np.nan  # 保持为nan

#         # 归一化处理（仅对有效值）
#         valid_mask = ~np.isnan(data_nodata)
#         valid_data = data_nodata[valid_mask]
#         if len(valid_data) > 0:
#             vmin, vmax = valid_data.min(), valid_data.max()
#             print(f"日期 {date}: 原始范围 {vmin:.2f}-{vmax:.2f}")

#             # 归一化到1-255（保留0给NoData）
#             data_normalized = np.zeros_like(data_nodata, dtype=np.uint8)
#             data_normalized[valid_mask] = 1 + np.interp(
#                 valid_data,
#                 (vmin, vmax),
#                 (0, 254)  # 映射到1-255
#             ).astype(np.uint8)
#         else:
#             print(f"日期 {date}: 无有效数据，跳过")
#             continue

#         # 地理变换
#         transform = Affine(lon_diff[0], 0, lons[0],
#                           0, -abs(lat_diff[0]), lats[0])

#         # 输出路径
#         output_path = f"{output_dir}/PM2.5_2_daily_normalized_{date}.tif"

#         # 确保输出目录存在
#         os.makedirs(output_dir, exist_ok=True)  # 添加这行

#         # 写入TIFF（使用0表示NoData）
#         with rasterio.open(
#             output_path,
#             'w',
#             driver='GTiff',
#             height=data.shape[0],
#             width=data.shape[1],
#             count=1,
#             dtype=np.uint8,
#             crs='EPSG:4326',
#             transform=transform,
#             nodata=0  # uint8的NoData只能用0
#         ) as dst:
#             dst.write(data_normalized, 1)

#             # 添加色标（跳过0值）
#             colormap = {
#                 0: (0, 0, 0, 0),  # NoData透明
#                 **{i: tuple(int(c*255) for c in plt.cm.jet((i-1)/254)[:3])
#                    for i in range(1, 256)}
#             }
#             dst.write_colormap(1, colormap)

#         print(f"成功生成: {output_path}")

#     except Exception as e:
#         print(f"处理 {date} 出错: {str(e)}")

import pandas as pd
import numpy as np
import rasterio
from rasterio.transform import Affine
import matplotlib.pyplot as plt
import os

csv_path = '/Volumes/Elements/AirQualityAnalysis/data/chinavis_dataset_day_shanghai/satellite_with_interpolated_values_20140101.csv'
output_dir = '/Volumes/Elements/AirQualityAnalysis/testdata/output'
stats_output_path = f"{output_dir}/normalization_stats.csv"

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

# 要处理的参数列表
params = ['U(m/s)', 'V(m/s)', 'TEMP(K)', 'RH(%)', 'PSFC(Pa)', 'PM2.5(微克每立方米)']

# 读取数据
df = pd.read_csv(csv_path)

# 统计信息字典
stats_dict = {}

for date, group in df.groupby('date'):
    try:
        # 构建规则网格
        lons = np.sort(group['lon'].unique())
        lats = np.sort(group['lat'].unique())[::-1]  # 纬度降序

        # 检查网格规则性
        lon_diff = np.diff(lons)
        lat_diff = np.diff(lats)
        if not (np.allclose(lon_diff, lon_diff[0], atol=1e-4) and
                np.allclose(lat_diff, lat_diff[0], atol=1e-4)):
            print(f"日期 {date}: 网格不规则，跳过")
            continue

        # 地理变换
        transform = Affine(lon_diff[0], 0, lons[0],
                          0, -abs(lat_diff[0]), lats[0])

        # 对每个参数进行处理
        for param in params:
            # 生成网格数据
            grid = group.pivot(index='lat', columns='lon', values=param)
            grid = grid.reindex(index=lats, columns=lons)
            data = grid.values.astype(np.float32)

            # 处理缺失值（用np.nan标记）
            data_nodata = data.copy()
            data_nodata[np.isnan(data_nodata)] = np.nan  # 保持为nan

            # 统计有效数据
            valid_mask = ~np.isnan(data_nodata)
            valid_data = data_nodata[valid_mask]
            if len(valid_data) == 0:
                print(f"日期 {date}, 参数 {param}: 无有效数据，跳过")
                continue

            # 保存统计信息
            vmin, vmax = valid_data.min(), valid_data.max()
            stats_dict[f"{date}_{param}"] = [date, param, vmin, vmax]
            print(f"日期 {date}, 参数 {param}: 原始范围 {vmin:.2f}-{vmax:.2f}")

            # 归一化到1-255（保留0给NoData）
            data_normalized = np.zeros_like(data_nodata, dtype=np.uint8)
            data_normalized[valid_mask] = 1 + np.interp(
                valid_data,
                (vmin, vmax),
                (0, 254)
            ).astype(np.uint8)

            # 输出路径
            output_path = f"{output_dir}/{param.split('(')[0]}_daily_normalized_{date}.tif"

            # 写入TIFF（使用0表示NoData）
            with rasterio.open(
                output_path,
                'w',
                driver='GTiff',
                height=data.shape[0],
                width=data.shape[1],
                count=1,
                dtype=np.uint8,
                crs='EPSG:4326',
                transform=transform,
                nodata=0  # uint8的NoData只能用0
            ) as dst:
                dst.write(data_normalized, 1)

                # 添加色标（跳过0值）
                colormap = {
                    0: (0, 0, 0, 0),  # NoData透明
                    **{i: tuple(int(c*255) for c in plt.cm.jet((i-1)/254)[:3])
                       for i in range(1, 256)}
                }
                dst.write_colormap(1, colormap)

            print(f"成功生成: {output_path}")

    except Exception as e:
        print(f"处理 {date} 出错: {str(e)}")

# 将统计信息保存为CSV
stats_df = pd.DataFrame.from_dict(
    stats_dict,
    orient='index',
    columns=['date', 'param', 'min_value', 'max_value']
)
stats_df.to_csv(stats_output_path, index=False)
print(f"归一化统计信息已保存到: {stats_output_path}")