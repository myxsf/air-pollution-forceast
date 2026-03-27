from netCDF4 import Dataset
import numpy as np

# 打开.nc文件
dataset = Dataset('/Users/xiangzai/Desktop/中科院/pollution/data/卫星数据/青藏pm2.5数据集/2013/CHAP_PM2.5_D1K_20130101_V4.nc')

# 查看文件中的变量
print("\n变量列表：")
print(dataset.variables.keys())

# 查看变量 'lon' 的属性
variable_name = 'lon'
variable = dataset.variables[variable_name]
print(f"\n变量 {variable_name} 的属性：")
for attr in variable.ncattrs():
    print(f"{attr}: {getattr(variable, attr)}")

# 查看变量 'lat' 的属性
variable_name = 'lat'
variable = dataset.variables[variable_name]
print(f"\n变量 {variable_name} 的属性：")
for attr in variable.ncattrs():
    print(f"{attr}: {getattr(variable, attr)}")

# 查看变量 'win' 的属性
variable_name = 'win'
variable = dataset.variables[variable_name]
print(f"\n变量 {variable_name} 的属性：")
for attr in variable.ncattrs():
    print(f"{attr}: {getattr(variable, attr)}")

# 查看变量 'time' 的数据
print("\n变量 'time' 的数据：")
time_data = dataset.variables['time'][:]
print(time_data)

# 计算数据总量
print(f"\n{'='*50}")
print("数据统计信息：")
print(f"{'='*50}")

# 获取各维度大小
lon_size = len(dataset.variables['lon'][:])
lat_size = len(dataset.variables['lat'][:])
time_size = len(dataset.variables['time'][:])

print(f"经度维度大小: {lon_size}")
print(f"纬度维度大小: {lat_size}")
print(f"时间维度大小: {time_size}")

# 计算总数据点数
total_points = lon_size * lat_size * time_size
print(f"总数据点数: {total_points:,}")

# 获取win变量的实际数据
win_data = dataset.variables['win'][:]
print(f"win数据形状: {win_data.shape}")

# 计算有效数据量（非填充值）
fill_value = getattr(dataset.variables['win'], '_FillValue', -32767.0)
scale_factor = getattr(dataset.variables['win'], 'scale_factor', 0.002)
add_offset = getattr(dataset.variables['win'], 'add_offset', 40.0)

# 统计有效数据
valid_mask = win_data != fill_value
valid_count = np.sum(valid_mask)
invalid_count = np.sum(win_data == fill_value)

print(f"有效数据点数: {valid_count:,}")
print(f"无效数据点数: {invalid_count:,}")
print(f"数据有效率: {valid_count/total_points*100:.2f}%")

# 计算实际风速值范围
if valid_count > 0:
    valid_values = win_data[valid_mask] * scale_factor + add_offset
    print(f"风速最小值: {np.min(valid_values):.3f} m/s")
    print(f"风速最大值: {np.max(valid_values):.3f} m/s")
    print(f"风速平均值: {np.mean(valid_values):.3f} m/s")

# 查看数据范围
lon_data = dataset.variables['lon'][:]
lat_data = dataset.variables['lat'][:]
print(f"\n经度范围: [{np.min(lon_data):.3f}, {np.max(lon_data):.3f}]")
print(f"纬度范围: [{np.min(lat_data):.3f}, {np.max(lat_data):.3f}]")

# 查看时间信息（假设是日数据）
print(f"时间范围: 第{time_data[0]:.0f}天 到 第{time_data[-1]:.0f}天")

# 检查是否有乌鲁木齐范围内的数据
# 乌鲁木齐大致范围：经度87.3-88.0，纬度43.4-44.1
urumqi_lon_mask = (lon_data >= 87.3) & (lon_data <= 88.0)
urumqi_lat_mask = (lat_data >= 43.4) & (lat_data <= 44.1)

urumqi_lon_count = np.sum(urumqi_lon_mask)
urumqi_lat_count = np.sum(urumqi_lat_mask)

print(f"\n乌鲁木齐范围内经度点数: {urumqi_lon_count}")
print(f"乌鲁木齐范围内纬度点数: {urumqi_lat_count}")

if urumqi_lon_count > 0 and urumqi_lat_count > 0:
    # 计算乌鲁木齐区域内的数据量
    urumqi_win_data = win_data[:, urumqi_lat_mask, :][:, :, urumqi_lon_mask]
    urumqi_valid_mask = urumqi_win_data != fill_value
    urumqi_valid_count = np.sum(urumqi_valid_mask)

    print(f"乌鲁木齐区域内总数据点数: {urumqi_lon_count * urumqi_lat_count * time_size:,}")
    print(f"乌鲁木齐区域内有效数据点数: {urumqi_valid_count:,}")
    print(f"乌鲁木齐数据有效率: {urumqi_valid_count/(urumqi_lon_count * urumqi_lat_count * time_size)*100:.2f}%")
else:
    print("⚠️ 该文件不包含乌鲁木齐范围内的数据")

dataset.close()

print(f"\n{'='*50}")
print("数据文件信息汇总：")
print(f"{'='*50}")
print(f"文件: CHAP_PM2.5_D1K_20130101_V4.nc")
print(f"总数据容量: {total_points:,} 个点")
print(f"有效风速数据: {valid_count:,} 个点")
print(f"数据覆盖率: {valid_count/total_points*100:.2f}%")
if urumqi_lon_count > 0 and urumqi_lat_count > 0:
    print(f"乌鲁木齐区域数据: {urumqi_valid_count:,} 个点")
else:
    print(f"乌鲁木齐区域数据: 0 个点（不在范围内）")