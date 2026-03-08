import os

train_path = "dataset/train"
image_ext = (".jpg", ".jpeg", ".png")

classes = sorted(os.listdir(train_path))

print("Number of classes:", len(classes))
print("Classes:", classes)

for cls in classes[:3]:
    cls_path = os.path.join(train_path, cls)
    images = [
        f for f in os.listdir(cls_path)
        if f.lower().endswith(image_ext)
    ]
    print(f"{cls}: {len(images)} images")
