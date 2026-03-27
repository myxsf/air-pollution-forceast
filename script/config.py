# config.py
import os


class Config:
    """全局配置类"""

    # 基础路径
    BASE_PATH = "/data"

    # 输入输出路径（根据图片结构）
    ALIGN_DATA_PATH = os.path.join(BASE_PATH, "align_data")  # 对齐后数据
    EXP_DATA_PATH = os.path.join(BASE_PATH, "exp_data")  # 划分后数据

    # 划分比例
    TRAIN_RATIO = 0.7  # 训练集比例
    VAL_RATIO = 0.15  # 验证集比例
    TEST_RATIO = 0.15  # 测试集比例

    # 年份范围
    YEARS = [2013, 2014, 2015, 2016, 2017, 2018]

    # 输出目录结构
    TRAIN_PATH = os.path.join(EXP_DATA_PATH, "train")
    VAL_PATH = os.path.join(EXP_DATA_PATH, "val")
    TEST_PATH = os.path.join(EXP_DATA_PATH, "test")

    @classmethod
    def create_directories(cls):
        """创建输出目录"""
        directories = [cls.TRAIN_PATH, cls.VAL_PATH, cls.TEST_PATH]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            print(f"创建目录: {directory}")

    @classmethod
    def validate_paths(cls):
        """验证路径是否存在"""
        if not os.path.exists(cls.ALIGN_DATA_PATH):
            print(f"错误: 对齐数据路径不存在 - {cls.ALIGN_DATA_PATH}")
            return False
        return True