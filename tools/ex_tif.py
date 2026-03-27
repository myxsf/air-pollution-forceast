import rasterio
import numpy as np

# 打开 TIF 文件
with rasterio.open('/Volumes/Elements/AirQualityAnalysis/归一化植被指数数据集/2014/HXPT_NDVI_MONTH_MAX_250m_201401_全国_20230228155053.tif') as src:
    # 获取 TIF 文件的基本信息
    print(f"Width: {src.width}, Height: {src.height}")
    print(f"Number of bands: {src.count}")
    print(f"Coordinate Reference System (CRS): {src.crs}")
    print(f"Bounds: {src.bounds}")
    print(f"Transform: {src.transform}")
    print(f"Dtype: {src.dtypes}")
    print(f"Driver: {src.driver}")
    print(f"Count: {src.count}")
    print(f"Description: {src.descriptions}")

    # 读取每个波段的元数据和数据值
    for i in range(1, src.count + 1):
        band = src.read(i)
        print(f"\nBand {i} metadata:")
        print(src.meta)
        print(f"Band {i} data type: {band.dtype}, shape: {band.shape}")
        print(f"Band {i} min value: {np.min(band)}, max value: {np.max(band)}")
        print(f"Band {i} mean value: {np.mean(band)}")

    # 打印 TIF 文件的其他属性
    print("\nOther properties:")
    print(f"Band names: {src.descriptions}")
    print(f"Band indexes: {src.indexes}")
    print(f"Block window: {src.block_window(1, 0, 0)}")
    print(f"Block shape: {src.block_shapes[0]}")
    print(f"Band width: {src.width}")
    print(f"Band height: {src.height}")
    print(f"Band count: {src.count}")
    print(f"Band data types: {src.dtypes}")
    print(f"Band indexes: {src.indexes}")
    print(f"Band block shape: {src.block_shapes}")
    print(f"Band block window: {src.block_windows(1)}")
    print(f"Band block window shape: {next(src.block_windows(1))[1].shape}")
    print(f"Band block window transform: {next(src.block_windows(1))[1].transform}")
    print(f"Band block window indexes: {next(src.block_windows(1))[1].indexes}")