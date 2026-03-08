import os
import shutil
import random

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"
SPLIT_RATIO = 0.1  # 10% for validation

os.makedirs(VAL_DIR, exist_ok=True)

for cls in os.listdir(TRAIN_DIR):
    cls_train_path = os.path.join(TRAIN_DIR, cls)
    cls_val_path = os.path.join(VAL_DIR, cls)

    if not os.path.isdir(cls_train_path):
        continue

    os.makedirs(cls_val_path, exist_ok=True)

    images = os.listdir(cls_train_path)
    random.shuffle(images)

    split_size = int(len(images) * SPLIT_RATIO)
    val_images = images[:split_size]

    for img in val_images:
        shutil.move(
            os.path.join(cls_train_path, img),
            os.path.join(cls_val_path, img)
        )

print("✅ Dataset split completed successfully.")
