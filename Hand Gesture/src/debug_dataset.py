import os

base = "dataset/train/A"

print("Contents of dataset/train/A:")
for item in os.listdir(base):
    path = os.path.join(base, item)
    print(item, "->", "DIR" if os.path.isdir(path) else "FILE")
