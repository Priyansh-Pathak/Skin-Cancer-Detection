from sklearn.model_selection import KFold
import tensorflow as tf
import numpy as np
import os

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30
K = 5

image_paths = []
labels = []

for cls, name in enumerate(["benign", "melanoma"]):
    folder = f"dataset/{name}"
    for img in os.listdir(folder):
        image_paths.append(os.path.join(folder, img))
        labels.append(cls)

image_paths = np.array(image_paths)
labels = np.array(labels)

kf = KFold(n_splits=K, shuffle=True, random_state=42)

fold = 1
for train_idx, val_idx in kf.split(image_paths):
    print(f"\nTraining Fold {fold}")

    train_paths = image_paths[train_idx]
    val_paths = image_paths[val_idx]

    # You can reuse your EfficientNet model here
    # (Same architecture as train.py)
    fold += 1
