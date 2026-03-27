import os
import pandas as pd
import numpy as np
from netCDF4 import Dataset
import re
import geopandas as gpd
from shapely.geometry import Point
import time
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# 导入CuPy GPU加速库
try:
    import cupy as cp
    GPU_AVAILABLE = True
    print(f"✅ CuPy GPU加速可用 - 版本: {cp.__version__}")
except ImportError as e:
    GPU_AVAILABLE = False
    print(f"❌ CuPy不可用: {e}")

def load_urumqi_geojson(region_city_dir):
    """加载乌鲁木齐的GeoJSON边界数据"""
    geojson_file = '乌鲁木齐市.json'
    geojson_path = os.path.join(region_city_dir, geojson_file)

    if not os.path.exists(geojson_path):
        raise FileNotFoundError(f"❌ GeoJSON文件不存在: {geojson_path}")

    try:
        city_gdf = gpd.read_file(geojson_path)
        bounds = city_gdf.total_bounds
        print(f"✅ 成功加载乌鲁木齐GeoJSON边界")
        print(f"  GeoJSON范围 - 经度: [{bounds[0]:.3f}, {bounds[2]:.3f}], 纬度: [{bounds[1]:.3f}, {bounds[3]:.3f}]")
        return city_gdf
    except Exception as e:
        raise Exception(f"❌ 加载GeoJSON失败: {e}")

def point_in_urumqi_boundary(lat, lon, city_boundary):
    """检查点是否在乌鲁木齐边界内"""
    try:
        point = Point(lon, lat)
        return city_boundary.geometry.contains(point).any()
    except Exception as e:
        return False

def process_single_nc_file_gpu(filepath, city_boundary, filename, target_dir):
    """使用GPU加速处理单个NC文件（修复CSV保存问题）"""
    try:
        if not os.path.exists(filepath):
            print(f"❌ 文件不存在: {filepath}")
            return []

        # 从文件名提取日期
        date_match = re.search(r'CHAP_PM2\.5_D1K_(\d{8})_V4\.nc', filename)
        if not date_match:
            print(f"⚠️ 文件名格式不正确: {filename}")
            return []

        date_str = date_match.group(1)
        formatted_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"

        print(f"📖 读取文件: {filename} ({formatted_date})")

        # 打开NC文件
        nc = Dataset(filepath, 'r')

        # 提取数据
        lat_data = nc.variables['lat'][:]
        lon_data = nc.variables['lon'][:]
        PM25_data = nc.variables['PM2.5'][:]

        fill_value = getattr(nc.variables['PM2.5'], '_FillValue', 9.96921e+36)

        data = []

        # 处理2维数据
        if len(PM25_data.shape) == 2:
            # 获取GeoJSON边界范围（用于初步筛选）
            bounds = city_boundary.total_bounds
            lat_min, lat_max = bounds[1], bounds[3]
            lon_min, lon_max = bounds[0], bounds[2]

            print(f"  📊 数据维度: {PM25_data.shape}")
            print(f"  🗺️  边界范围: 经度[{lon_min:.3f}-{lon_max:.3f}], 纬度[{lat_min:.3f}-{lat_max:.3f}]")

            # 将数据转移到GPU
            lat_gpu = cp.asarray(lat_data)
            lon_gpu = cp.asarray(lon_data)
            pm25_gpu = cp.asarray(PM25_data)

            # 创建网格
            lat_grid, lon_grid = cp.meshgrid(lat_gpu, lon_gpu, indexing='ij')

            # 第一步：粗略筛选（基于边界矩形，提高效率）
            range_mask = (
                (lat_grid >= lat_min) & (lat_grid <= lat_max) &
                (lon_grid >= lon_min) & (lon_grid <= lon_max) &
                (~cp.isnan(pm25_gpu)) &
                (pm25_gpu != fill_value) &
                (cp.abs(pm25_gpu) < 1000)
            )

            valid_indices = cp.where(range_mask)

            if len(valid_indices[0]) > 0:
                valid_lats = lat_grid[valid_indices].get()
                valid_lons = lon_grid[valid_indices].get()
                valid_pm25 = pm25_gpu[valid_indices].get()

                print(f"  📍 初步筛选到 {len(valid_lats)} 个点，进行精确边界检查...")

                valid_count = 0
                for i in tqdm(range(len(valid_lats)), desc="精确边界检查", unit="点", leave=False):
                    if point_in_urumqi_boundary(valid_lats[i], valid_lons[i], city_boundary):
                        data.append({
                            'PM2.5': float(valid_pm25[i]),
                            'lat': float(valid_lats[i]),
                            'lon': float(valid_lons[i]),
                            'date': formatted_date
                        })
                        valid_count += 1

                print(f"  ✅ 精确边界检查完成: {valid_count}/{len(valid_lats)} 个点在乌鲁木齐范围内")
            else:
                print(f"  ⚠️ 初步筛选未找到任何有效点")

        nc.close()

        # 保存结果 - 修复CSV保存问题
        if data:
            df = pd.DataFrame(data)
            csv_filename = filename.replace('.nc', '_乌鲁木齐.csv')
            csv_path = os.path.join(target_dir, csv_filename)

            # 修复CSV保存：确保使用正确的编码和格式
            try:
                # 方法1：使用UTF-8编码，确保中文字符正确
                df.to_csv(csv_path, index=False, encoding='utf-8-sig')
                print(f"  💾 保存 {len(data)} 条数据到 {csv_filename} (UTF-8编码)")
            except Exception as e:
                # 方法2：如果UTF-8失败，尝试其他编码
                try:
                    df.to_csv(csv_path, index=False, encoding='gbk')
                    print(f"  💾 保存 {len(data)} 条数据到 {csv_filename} (GBK编码)")
                except Exception as e2:
                    # 方法3：最后尝试不带BOM的UTF-8
                    df.to_csv(csv_path, index=False, encoding='utf-8')
                    print(f"  💾 保存 {len(data)} 条数据到 {csv_filename} (UTF-8无BOM)")

            # 验证文件是否成功创建且有内容
            if os.path.exists(csv_path):
                file_size = os.path.getsize(csv_path)
                if file_size > 100:  # 文件大小应该大于100字节
                    print(f"  ✅ 文件验证: {csv_filename} 大小 {file_size} 字节")

                    # 读取前几行验证数据
                    try:
                        test_df = pd.read_csv(csv_path, nrows=3)
                        print(f"  📋 数据预览 (前3行):")
                        print(test_df.to_string(index=False))
                    except Exception as e:
                        print(f"  ⚠️ 数据预览失败: {e}")
                else:
                    print(f"  ❌ 文件可能为空: {csv_filename} 大小仅 {file_size} 字节")
            else:
                print(f"  ❌ 文件创建失败: {csv_path}")

        return data

    except Exception as e:
        print(f"❌ GPU处理失败 {filename}: {e}")
        import traceback
        traceback.print_exc()
        return []

def process_year_data(year_source_dir, year_target_dir, city_boundary, year):
    """处理单个年份的数据"""
    if not os.path.exists(year_source_dir):
        return []

    nc_files = [f for f in os.listdir(year_source_dir) if f.endswith('.nc') and 'CHAP_PM2.5' in f]
    if not nc_files:
        return []

    year_data = []
    files_pbar = tqdm(nc_files, desc=f"{year}年GPU处理", unit="file")

    for filename in files_pbar:
        filepath = os.path.join(year_source_dir, filename)
        data = process_single_nc_file_gpu(filepath, city_boundary, filename, year_target_dir)

        if data:
            year_data.extend(data)
            files_pbar.set_postfix({'当前文件': len(data), '累计': len(year_data)})
        else:
            files_pbar.set_postfix({'当前文件': 0, '累计': len(year_data)})

    return year_data

def main():
    """主函数"""
    # 目录设置
    source_dir = "/tmp/pycharm_project_525/data/卫星数据/青藏pm2.5数据集"
    target_base_dir = "/tmp/pycharm_project_525/data/卫星数据"
    region_city_dir = "/tmp/pycharm_project_525/data"

    years_to_process = ['2018']

    print("🚀 " + "=" * 60)
    print("乌鲁木齐卫星数据处理 - CSV保存修复版")
    print("=" * 60)

    if not GPU_AVAILABLE:
        print("❌ GPU不可用，请检查CuPy安装")
        return

    try:
        # 加载乌鲁木齐边界
        city_boundary = load_urumqi_geojson(region_city_dir)

        # 创建输出目录
        urumqi_target_dir = os.path.join(target_base_dir, "乌鲁木齐卫星数据_修复版")
        os.makedirs(urumqi_target_dir, exist_ok=True)

        all_data = []
        total_start = time.time()

        # 只处理2013年进行测试
        for year in years_to_process:
            year_source = os.path.join(source_dir, year)
            year_target = os.path.join(urumqi_target_dir, year)

            if not os.path.exists(year_source):
                print(f"⚠️ 跳过{year}年: 目录不存在")
                continue

            os.makedirs(year_target, exist_ok=True)

            print(f"\n📅 处理{year}年数据...")
            year_start = time.time()
            year_data = process_year_data(year_source, year_target, city_boundary, year)
            year_time = time.time() - year_start

            if year_data:
                # 保存年份汇总（同样修复编码问题）
                year_df = pd.DataFrame(year_data)
                year_summary_path = os.path.join(year_target, f"{year}年乌鲁木齐PM25数据汇总.csv")

                # 尝试多种编码保存
                try:
                    year_df.to_csv(year_summary_path, index=False, encoding='utf-8-sig')
                except:
                    try:
                        year_df.to_csv(year_summary_path, index=False, encoding='gbk')
                    except:
                        year_df.to_csv(year_summary_path, index=False, encoding='utf-8')

                all_data.extend(year_data)
                print(f"✅ {year}年完成: {len(year_data)}行, 耗时: {year_time:.1f}秒")
            else:
                print(f"⚠️ {year}年无数据")

        # 保存总汇总
        if all_data:
            total_time = time.time() - total_start
            all_df = pd.DataFrame(all_data)
            all_summary_path = os.path.join(urumqi_target_dir, "乌鲁木齐PM25数据汇总.csv")

            # 汇总文件也修复编码
            try:
                all_df.to_csv(all_summary_path, index=False, encoding='utf-8-sig')
            except:
                try:
                    all_df.to_csv(all_summary_path, index=False, encoding='gbk')
                except:
                    all_df.to_csv(all_summary_path, index=False, encoding='utf-8')

            print(f"\n🎉 处理完成!")
            print(f"📊 总数据行数: {len(all_df)}")
            print(f"⏱️ 总耗时: {total_time:.1f}秒")
            print(f"📁 输出路径: {urumqi_target_dir}")

            # 显示数据统计
            print(f"\n📋 数据统计:")
            print(f"  日期范围: {all_df['date'].min()} 至 {all_df['date'].max()}")
            print(f"  PM2.5范围: {all_df['PM2.5'].min():.2f} - {all_df['PM2.5'].max():.2f}")
            print(f"  纬度范围: {all_df['lat'].min():.3f} - {all_df['lat'].max():.3f}")
            print(f"  经度范围: {all_df['lon'].min():.3f} - {all_df['lon'].max():.3f}")

    except Exception as e:
        print(f"❌ 处理失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()