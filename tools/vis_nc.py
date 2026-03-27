# import xarray as xr
# import matplotlib.pyplot as plt
# import os

# def visualize_nc_file(file_path, output_dir):
#     # 确保输出目录存在
#     os.makedirs(output_dir, exist_ok=True)
    
#     # 打开 NetCDF 文件
#     ds = xr.open_dataset(file_path)
    
#     # 提取 lat、lon 和 PM2.5 数据
#     pm25 = ds['PM2.5']
    
#     # 绘图
#     plt.figure(figsize=(12, 8))
#     contourf = pm25.plot.contourf(x='lon', y='lat', levels=20, cmap='viridis', add_colorbar=False)
#     plt.colorbar(contourf, label='PM2.5 Concentration')
#     plt.title('PM2.5 Distribution')
#     plt.xlabel('Longitude')
#     plt.ylabel('Latitude')
    
#     # 保存图片
#     output_path = os.path.join(output_dir, f"pm25_distribution_{os.path.basename(file_path)}.png")
#     plt.savefig(output_path, dpi=300, bbox_inches='tight')
#     plt.close()
#     print(f"图片已保存到: {output_path}")


# if __name__ == "__main__":
#     # 文件路径
#     nc_file_path = "/Volumes/Elements/AirQualityAnalysis/data/satellite_dataset_day/2013/CHAP_PM2.5_D1K_20130101_V4.nc"  # 替换为你的文件路径
#     output_dir = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/data/vis"
    
#     # 可视化并保存
#     visualize_nc_file(nc_file_path, output_dir)

import os
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shapereader

def visualize_nc_file(file_path, output_dir):
    # 1. Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # 2. Open the NetCDF and select PM2.5
    ds = xr.open_dataset(file_path)
    pm25 = ds['PM2.5']

    # 3. Set up Cartopy GeoAxes (Plate Carrée)
    fig = plt.figure(figsize=(12, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())  # :contentReference[oaicite:2]{index=2}
    ax.set_global()

    # 4. 设置地图范围为指定经纬度框 [lon_min, lon_max, lat_min, lat_max]
    ax.set_extent([73, 136, 3, 54], crs=ccrs.PlateCarree())

    # 4. Draw base features
    ax.add_feature(cfeature.LAND.with_scale('10m'))
    ax.add_feature(cfeature.OCEAN.with_scale('10m'))
    ax.add_feature(cfeature.COASTLINE.with_scale('10m'))
    ax.add_feature(cfeature.BORDERS.with_scale('10m'), linestyle=':')
    
    # 5. Overlay China boundary (including islands)
    shp_fname = shapereader.natural_earth(
        resolution='10m',
        category='cultural',
        name='admin_0_countries'
    )
    reader = shapereader.Reader(shp_fname)
    for rec in reader.records():
        if rec.attributes['ADM0_A3'] == 'CHN':
            china_geom = rec.geometry
            break
    # plot just the outline
    ax.add_geometries(
        [china_geom],
        crs=ccrs.PlateCarree(),
        facecolor='none',
        edgecolor='black',
        linewidth=1.2
    )  # :contentReference[oaicite:3]{index=3}

    # 6. Plot PM2.5 contours
    contour = pm25.plot.contourf(
        ax=ax,
        transform=ccrs.PlateCarree(),
        x='lon', y='lat',
        levels=20,
        cmap='viridis',
        add_colorbar=False
    )
    cbar = fig.colorbar(contour, ax=ax, orientation='vertical', pad=0.02)
    cbar.set_label('PM2.5 Concentration')

    # 7. Titles and labels
    ax.set_title('PM2.5 Distribution')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')

    # 8. Save figure
    out_fn = os.path.basename(file_path).replace('.nc', '_1.png')
    output_path = os.path.join(output_dir, out_fn)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved map with full-China outline to: {output_path}")

if __name__ == "__main__":
    # 文件路径
    nc_file_path = "/Users/xiangzai/Desktop/中科院/pollution/data/卫星数据/青藏pm2.5数据集/2013/CHAP_PM2.5_D1K_20130101_V4.nc"  # 替换为你的文件路径
    output_dir = "/Users/xiangzai/Desktop/中科院"

    # 可视化并保存
    visualize_nc_file(nc_file_path, output_dir)

# import pandas as pd
# import geopandas as gpd
# import matplotlib.pyplot as plt
# import numpy as np
# from scipy.interpolate import griddata
# from shapely.geometry import Point
# import os

# def visualize_csv_grid(file_path, output_dir, geojson_path, method='scatter'):
#     """
#     可视化CSV网格数据并叠加上海市行政边界
#     :param file_path: 输入CSV文件路径
#     :param output_dir: 输出图片目录
#     :param geojson_path: GeoJSON边界文件路径
#     :param method: 绘图方法，可选'scatter'或'contour'
#     """
#     # 确保输出目录存在
#     os.makedirs(output_dir, exist_ok=True)
    
#     # 读取地理边界数据
#     shanghai_gdf = gpd.read_file(geojson_path)
#     shanghai_union = shanghai_gdf.unary_union  # 合并所有区域为一个几何
    
#     # 读取PM2.5数据并转换为地理数据框
#     df = pd.read_csv(file_path)
#     geometry = [Point(xy) for xy in zip(df['lon'], df['lat'])]
#     points_gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    
#     # 空间筛选：仅保留上海市范围内的点
#     mask = points_gdf.within(shanghai_union)
#     filtered_df = df[mask]
    
#     # 提取坐标和浓度数据
#     lon = filtered_df['lon'].values
#     lat = filtered_df['lat'].values
#     pm25 = filtered_df['PM2.5'].values
    
#     # 创建画布
#     plt.figure(figsize=(12, 8))
    
#     # 可视化方法选择
#     if method == 'scatter':
#         scatter = plt.scatter(lon, lat, c=pm25, cmap='viridis', s=20, 
#                             edgecolor='none', zorder=2)
#         plt.colorbar(scatter, label='PM2.5 Concentration (μg/m³)')
#     elif method == 'contour':
#         # 生成插值网格
#         xi = np.linspace(shanghai_union.bounds[0], shanghai_union.bounds[2], 500)
#         yi = np.linspace(shanghai_union.bounds[1], shanghai_union.bounds[3], 500)
#         xi, yi = np.meshgrid(xi, yi)
        
#         # 插值计算
#         zi = griddata((lon, lat), pm25, (xi, yi), method='linear')
        
#         # 创建掩膜：仅显示上海市范围内区域
#         mask_points = [Point(x, y).within(shanghai_union) for x, y in zip(xi.ravel(), yi.ravel())]
#         mask_grid = np.array(mask_points).reshape(xi.shape)
#         zi[~mask_grid] = np.nan  # 区域外设为NaN
        
#         # 绘制等高图
#         contourf = plt.contourf(xi, yi, zi, levels=20, cmap='viridis', zorder=1)
#         plt.colorbar(contourf, label='PM2.5 Concentration (μg/m³)')
    
#     # # 叠加行政边界
#     # for geom in shanghai_union.geoms:
#     #     if geom.geom_type == 'Polygon':
#     #         x, y = geom.exterior.xy
#     #         plt.plot(x, y, color='red', linewidth=1, zorder=3)
#     #     elif geom.geom_type == 'MultiPolygon':
#     #         for poly in geom.geoms:
#     #             x, y = poly.exterior.xy
#     #             plt.plot(x, y, color='red', linewidth=1, zorder=3)
    
#     # 设置地图范围
#     plt.xlim(shanghai_union.bounds[0]-0.05, shanghai_union.bounds[2]+0.05)
#     plt.ylim(shanghai_union.bounds[1]-0.05, shanghai_union.bounds[3]+0.05)
    
#     # 地图要素
#     plt.title('PM2.5 Spatial Distribution in Shanghai')
#     plt.xlabel('Longitude')
#     plt.ylabel('Latitude')
#     plt.grid(linestyle='--', alpha=0.5, zorder=0)
    
#     # 保存输出
#     output_path = os.path.join(output_dir, f"shanghai_pm25_{method}_{os.path.basename(file_path)}.png")
#     plt.savefig(output_path, dpi=300, bbox_inches='tight')
#     plt.close()
#     print(f"可视化结果已保存至: {output_path}")

# # if __name__ == "__main__":
# #     # 输入参数
# #     csv_path = "/Volumes/Elements/Air/data/satellite_shanghai_pm25_merged.csv"
# #     geojson_path = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/上海市.geoJson"
# #     output_dir = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/data/vis"
    
# #     # 执行可视化
# #     visualize_csv_grid(csv_path, output_dir, geojson_path, method='contour')
# if __name__ == "__main__":
#     # 输入参数设置
#     csv_path = "/Volumes/Elements/AirQualityAnalysis/data/satellite_dataset_day_shanghai/satellite_shanghai_pm25_20130101.csv"  # 替换为实际路径
#     output_dir = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/data/vis"
#     geojson_path = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/上海市.geoJson"

#     # 执行可视化（可选'scatter'或'contour'）
#     visualize_csv_grid(csv_path, output_dir, geojson_path, method='contour')



# import pandas as pd
# import geopandas as gpd
# import matplotlib.pyplot as plt
# import numpy as np
# from scipy.interpolate import griddata
# from shapely.geometry import Point
# import os

# def visualize_terrain_with_stations(terrain_path, station_path, output_dir, geojson_path):
#     """
#     可视化地形高程并叠加监测站点
#     :param terrain_path: 地形数据CSV路径
#     :param station_path: 站点数据Excel路径
#     :param output_dir: 输出目录
#     :param geojson_path: 地理边界文件路径
#     """
#     # 确保输出目录存在
#     os.makedirs(output_dir, exist_ok=True)
    
#     # 修正后的地理数据读取
#     shanghai_gdf = gpd.read_file(geojson_path, columns=["geometry"])  # 只读取几何字段
#     shanghai_union = shanghai_gdf.geometry.unary_union  # unary_union still used as it's the correct method
    
#     # 读取地形数据
#     terrain_df = pd.read_csv(terrain_path)
#     geometry = [Point(xy) for xy in zip(terrain_df['longitude'], terrain_df['latitude'])]
#     terrain_gdf = gpd.GeoDataFrame(terrain_df, geometry=geometry, crs="EPSG:4326")
    
#     # 空间筛选
#     mask = terrain_gdf.within(shanghai_union)
#     filtered_terrain = terrain_df[mask]
    
#     # 准备插值数据
#     lon = filtered_terrain['longitude'].values
#     lat = filtered_terrain['latitude'].values
#     elevation = filtered_terrain['elevation'].values
    
#     # 创建网格
#     xi = np.linspace(shanghai_union.bounds[0], shanghai_union.bounds[2], 500)
#     yi = np.linspace(shanghai_union.bounds[1], shanghai_union.bounds[3], 500)
#     xi, yi = np.meshgrid(xi, yi)
    
#     # 插值计算
#     zi = griddata((lon, lat), elevation, (xi, yi), method='linear')
    
#     # 创建地形掩膜
#     mask_points = [Point(x, y).within(shanghai_union) for x, y in zip(xi.ravel(), yi.ravel())]
#     mask_grid = np.array(mask_points).reshape(xi.shape)
#     zi[~mask_grid] = np.nan
    
#     # 绘制地形
#     plt.figure(figsize=(12, 8))
#     contourf = plt.contourf(xi, yi, zi, levels=20, cmap='terrain', zorder=1)
#     cbar = plt.colorbar(contourf, label='Elevation (m)')
#     cbar.outline.set_edgecolor('none')
    
#     # 读取并绘制站点
#     stations = pd.read_excel(station_path)
#     plt.scatter(stations['lon'], stations['lat'], 
#                 s=60, edgecolor='red', facecolor='none',
#                 linewidths=1.5, marker='*', label='Monitoring Stations', zorder=4)
    
#     # 设置地图属性
#     plt.title('Shanghai Terrain Elevation with Air Quality Monitoring Stations')
#     plt.xlabel('Longitude')
#     plt.ylabel('Latitude')
#     plt.xlim(shanghai_union.bounds[0]-0.05, shanghai_union.bounds[2]+0.05)
#     plt.ylim(shanghai_union.bounds[1]-0.05, shanghai_union.bounds[3]+0.05)
#     plt.legend(loc='upper right', framealpha=0.9)
#     plt.grid(linestyle=':', color='gray', alpha=0.5)
    
#     # 保存输出
#     output_path = os.path.join(output_dir, "shanghai_terrain_with_stations.png")
#     plt.savefig(output_path, dpi=300, bbox_inches='tight', transparent=True)
#     plt.close()
#     print(f"可视化结果已保存至: {output_path}")

# if __name__ == "__main__":
#     # 输入参数设置
#     terrain_csv = "/Volumes/Elements/AirQualityAnalysis/data/dem_dataset/全省范围的地形（范围和省份行政边界一致）/new_上海市.csv"
#     station_xlsx = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/shanghai_chinavis_station_info.xlsx"
#     output_dir = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/data/vis"
#     shanghai_geojson = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis/config/上海市.geoJson"
    
#     visualize_terrain_with_stations(
#         terrain_path=terrain_csv,
#         station_path=station_xlsx,
#         output_dir=output_dir,
#         geojson_path=shanghai_geojson
#     )