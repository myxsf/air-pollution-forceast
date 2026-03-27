import netCDF4

nc_file_path = '/Users/xiangzai/Desktop/中科院/卫星数据/青藏pm2.5数据集/2019/CHAP_PM2.5_D1K_20190101_V4.nc'

# 打开 NetCDF 文件
nc = netCDF4.Dataset(nc_file_path, 'r')

# 检查维度
print(nc.dimensions)

# 检查变量
print(nc.variables)

# 检查数据变量的内容
print(nc.variables['PM2.5'][:])