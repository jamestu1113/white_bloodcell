import os
import shutil

# 設定根路徑
root_dir = r"E:\20250723_bloodcell"
train_dir = os.path.join(root_dir, "merged")
val_dir = os.path.join(root_dir, "blood")
merged_dir = os.path.join(root_dir, "20250723_bloodcell")

# 建立 merged 資料夾
os.makedirs(merged_dir, exist_ok=True)

# 定義一個函數處理合併
def merge_class_folders(source_dir, target_dir):
    for class_name in os.listdir(source_dir):
        class_path = os.path.join(source_dir, class_name)
        if os.path.isdir(class_path):
            target_class_path = os.path.join(target_dir, class_name)
            os.makedirs(target_class_path, exist_ok=True)
            for filename in os.listdir(class_path):
                src_file = os.path.join(class_path, filename)
                dst_file = os.path.join(target_class_path, filename)
                
                # 如果目標檔案已存在就重新命名避免覆蓋
                if os.path.exists(dst_file):
                    name, ext = os.path.splitext(filename)
                    counter = 1
                    while os.path.exists(dst_file):
                        dst_file = os.path.join(target_class_path, f"{name}_{counter}{ext}")
                        counter += 1

                shutil.copy2(src_file, dst_file)

# 合併 train 和 val
merge_class_folders(train_dir, merged_dir)
merge_class_folders(val_dir, merged_dir)

print("資料夾合併完成 ✅")
