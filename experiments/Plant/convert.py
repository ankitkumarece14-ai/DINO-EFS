import os
import shutil
import pandas as pd

# 📂 Paths
csv_path = r"C:\Users\nielitpatna\Desktop\plant\plant\new data\train.csv"            # tera CSV file
image_folder = r"C:\Users\nielitpatna\Desktop\plant\plant\new data\images"         # jahan images hain
output_folder = r"C:\Users\nielitpatna\Desktop\plant\plant\new data\PlantDoc"        # new folders yahan banenge

# 📊 Load CSV
df = pd.read_csv(csv_path)

# 🔁 Loop through CSV
for index, row in df.iterrows():
    img_name = row['image']   # column name change kar sakta hai
    label = row['labels']

    # 📁 Source image path
    src_path = os.path.join(image_folder, img_name)

    # 📁 Destination folder (label wise)
    dest_folder = os.path.join(output_folder, label)
    os.makedirs(dest_folder, exist_ok=True)

    # 📁 Destination image path
    dest_path = os.path.join(dest_folder, img_name)

    # 📦 Copy image
    if os.path.exists(src_path):
        shutil.copy(src_path, dest_path)
    else:
        print(f"❌ Image not found: {img_name}")

print("✅ Done! Images sorted successfully.")