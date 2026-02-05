# import os
# import shutil
# import pandas as pd

# IMG_DIR_1 = r"C:\Users\pripa\Downloads\archive\HAM10000_images_part_1"
# IMG_DIR_2 = r"C:\Users\pripa\Downloads\archive\HAM10000_images_part_2"
# CSV_PATH = r"C:\Users\pripa\Downloads\archive\HAM10000_metadata.csv"

# OUT_DIR = "dataset"
# MEL_DIR = os.path.join(OUT_DIR, "melanoma")
# BEN_DIR = os.path.join(OUT_DIR, "benign")

# os.makedirs(MEL_DIR, exist_ok=True)
# os.makedirs(BEN_DIR, exist_ok=True)

# df = pd.read_csv(CSV_PATH)

# for _, row in df.iterrows():
#     img_name = row["image_id"] + ".jpg"
#     label = row["dx"]

#     src = os.path.join(IMG_DIR_1, img_name)
#     if not os.path.exists(src):
#         src = os.path.join(IMG_DIR_2, img_name)

#     if label == "mel":
#         dst = os.path.join(MEL_DIR, img_name)
#     else:
#         dst = os.path.join(BEN_DIR, img_name)

#     if os.path.exists(src):     # safety check
#         shutil.copy(src, dst)

# print(" Dataset prepared successfully")
# print(len(os.listdir("dataset/melanoma")))
# print(len(os.listdir("dataset/benign")))
import os
import shutil
import pandas as pd

# ================= PATHS =================
HAM_CSV = r"C:\Users\pripa\Downloads\archive\HAM10000_metadata.csv"
HAM_IMG_DIRS = [
    r"C:\Users\pripa\Downloads\archive\HAM10000_images\HAM10000_images_part_1",
    r"C:\Users\pripa\Downloads\archive\HAM10000_images\HAM10000_images_part_2"
]

ISIC2019_CSV = r"C:\Users\pripa\Downloads\archive (1)\ISIC_2019_Training_GroundTruth.csv"
ISIC2019_IMG_DIR = r"C:\Users\pripa\Downloads\archive (1)\ISIC_2019_Training_Input\ISIC_2019_Training_Input"

OUTPUT_DIR = "dataset_final"
BENIGN_DIR = os.path.join(OUTPUT_DIR, "benign")
MEL_DIR = os.path.join(OUTPUT_DIR, "melanoma")

os.makedirs(BENIGN_DIR, exist_ok=True)
os.makedirs(MEL_DIR, exist_ok=True)

# ================= HAM10000 =================
ham_df = pd.read_csv(HAM_CSV)

ham_found = 0

for _, row in ham_df.iterrows():
    img_name = row["image_id"] + ".jpg"
    label = row["dx"]

    src = None
    for img_dir in HAM_IMG_DIRS:
        temp_path = os.path.join(img_dir, img_name)
        if os.path.exists(temp_path):
            src = temp_path
            break

    if src is None:
        continue

    if label == "mel":
        shutil.copy(src, MEL_DIR)
    else:
        shutil.copy(src, BENIGN_DIR)

    ham_found += 1

print(f"HAM10000 processed ({ham_found} images found)")

# ================= ISIC 2019 =================
isic_df = pd.read_csv(ISIC2019_CSV)

isic_found = 0

for _, row in isic_df.iterrows():
    if row["MEL"] == 1:
        img_name = row["image"] + ".jpg"
        src = os.path.join(ISIC2019_IMG_DIR, img_name)

        if os.path.exists(src):
            shutil.copy(src, MEL_DIR)
            isic_found += 1

print(f"ISIC 2019 melanoma added ({isic_found} images)")

print("Dataset preparation complete")


import os
print("Benign:", len(os.listdir("dataset_final/benign")))
print("Melanoma:", len(os.listdir("dataset_final/melanoma")))
