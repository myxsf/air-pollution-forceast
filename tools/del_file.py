import os

def delete_hidden_csv_files(target_folder):
    """
    删除指定文件夹及其子文件夹下所有以 ._. 开头的 CSV 文件
    """
    for root, dirs, files in os.walk(target_folder):
        for file in files:
            # if file.startswith('._') and file.endswith('.csv'):
            if file.startswith('._'):
                file_path = os.path.join(root, file)
                try:
                    os.remove(file_path)
                    print(f"已删除文件: {file_path}")
                except Exception as e:
                    print(f"删除文件 {file_path} 时出错: {str(e)}")

if __name__ == "__main__":
    # 目标文件夹路径
    target_folder = "/Volumes/Elements"
    # target_folder = "/Users/Iris/Desktop/biyesheji/AirQualityAnalysis"
    
    # 执行删除操作
    delete_hidden_csv_files(target_folder)
    print("删除操作完成")