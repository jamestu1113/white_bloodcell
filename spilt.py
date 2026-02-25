import os
import shutil
import random

# 原始資料集路徑與目標輸出路徑
src_dir = r"E:\20250723_bloodcell\20250723_bloodcell"
dst_dir = r"E:\20250723_bloodcell_split"

# 設定比例
train_ratio = 0.8
val_ratio = 0.2  # 可省略，為 1 - train_ratio

# 建立輸出資料夾
for split in ['train', 'val']:
    for class_name in os.listdir(src_dir):
        os.makedirs(os.path.join(dst_dir, split, class_name), exist_ok=True)

# 依照類別進行資料分割
for class_name in os.listdir(src_dir):
    class_path = os.path.join(src_dir, class_name)
    if not os.path.isdir(class_path):
        continue

    files = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
    random.shuffle(files)

    train_count = int(len(files) * train_ratio)

    train_files = files[:train_count]
    val_files = files[train_count:]

    # 複製到訓練集
    for f in train_files:
        shutil.copy2(os.path.join(class_path, f), os.path.join(dst_dir, 'train', class_name, f))

    # 複製到驗證集
    for f in val_files:
        shutil.copy2(os.path.join(class_path, f), os.path.join(dst_dir, 'val', class_name, f))

print("資料切分完成。")
