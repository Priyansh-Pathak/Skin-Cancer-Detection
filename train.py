
# import numpy as np
# import tensorflow as tf
# import matplotlib.pyplot as plt

# from tensorflow.keras.applications import EfficientNetB0
# from tensorflow.keras import layers, models
# from sklearn.metrics import (
#     classification_report,
#     confusion_matrix,
#     roc_curve,
#     auc,
#     precision_recall_curve
# )

# # ================= CONFIG =================
# IMG_SIZE = 224
# BATCH_SIZE = 32
# SEED = 42
# DATASET_PATH = "dataset_final"
# MODEL_DIR = "model"
# MIN_RECALL = 0.85  # medical safety constraint

# os.makedirs(MODEL_DIR, exist_ok=True)
# tf.random.set_seed(SEED)
# np.random.seed(SEED)

# # ================= DATA =================
# train_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     DATASET_PATH,
#     validation_split=0.2,
#     subset="training",
#     seed=SEED,
#     image_size=(IMG_SIZE, IMG_SIZE),
#     batch_size=BATCH_SIZE
# )

# val_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     DATASET_PATH,
#     validation_split=0.2,
#     subset="validation",
#     seed=SEED,
#     image_size=(IMG_SIZE, IMG_SIZE),
#     batch_size=BATCH_SIZE
# )

# class_names = train_ds.class_names
# print("Classes:", class_names)

# # ================= NORMALIZATION =================
# norm = layers.Rescaling(1. / 255)
# train_ds = train_ds.map(lambda x, y: (norm(x), y))
# val_ds = val_ds.map(lambda x, y: (norm(x), y))

# train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
# val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# # ================= CLASS WEIGHTS (FIXED) =================
# mel_count = len(os.listdir(os.path.join(DATASET_PATH, "melanoma")))
# ben_count = len(os.listdir(os.path.join(DATASET_PATH, "benign")))

# class_weight = {
#     0: mel_count / ben_count,  # benign
#     1: 1.0                     # melanoma (positive class)
# }

# print("Class weights:", class_weight)

# # ================= DATA AUGMENTATION =================
# augmentation = tf.keras.Sequential([
#     layers.RandomFlip("horizontal"),
#     layers.RandomRotation(0.2),
#     layers.RandomZoom(0.2),
#     layers.RandomContrast(0.2)
# ])

# # ================= FOCAL LOSS =================
# def focal_loss(alpha=0.75, gamma=2.0):
#     def loss(y_true, y_pred):
#         y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
#         ce = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
#         weight = alpha * y_true * tf.pow(1 - y_pred, gamma) + \
#                  (1 - alpha) * (1 - y_true) * tf.pow(y_pred, gamma)
#         return tf.reduce_mean(weight * ce)
#     return loss

# # ================= MODEL =================
# base_model = EfficientNetB0(
#     weights="imagenet",
#     include_top=False,
#     input_shape=(IMG_SIZE, IMG_SIZE, 3)
# )
# base_model.trainable = False

# model = models.Sequential([
#     augmentation,
#     base_model,
#     layers.GlobalAveragePooling2D(),
#     layers.BatchNormalization(),
#     layers.Dense(256, activation="relu"),
#     layers.Dropout(0.5),
#     layers.Dense(1, activation="sigmoid")
# ])

# model.compile(
#     optimizer=tf.keras.optimizers.Adam(1e-3),
#     loss=focal_loss(),
#     metrics=[
#         tf.keras.metrics.AUC(name="auc"),
#         tf.keras.metrics.Precision(name="precision"),
#         tf.keras.metrics.Recall(name="recall")
#     ]
# )

# model.summary()

# # ================= CALLBACKS =================
# callbacks = [
#     tf.keras.callbacks.EarlyStopping(
#         monitor="val_auc",
#         mode="max",
#         patience=8,
#         restore_best_weights=True
#     ),
#     tf.keras.callbacks.ReduceLROnPlateau(
#         monitor="val_loss",
#         factor=0.3,
#         patience=4,
#         min_lr=1e-7
#     )
# ]

# # ================= TRAINING =================
# history1 = model.fit(
#     train_ds,
#     validation_data=val_ds,
#     epochs=30,
#     class_weight=class_weight,
#     callbacks=callbacks
# )

# # ================= FINE-TUNING =================
# base_model.trainable = True
# for layer in base_model.layers[:-40]:
#     layer.trainable = False

# model.compile(
#     optimizer=tf.keras.optimizers.Adam(1e-5),
#     loss=focal_loss(),
#     metrics=[
#         tf.keras.metrics.AUC(name="auc"),
#         tf.keras.metrics.Precision(name="precision"),
#         tf.keras.metrics.Recall(name="recall")
#     ]
# )

# history2 = model.fit(
#     train_ds,
#     validation_data=val_ds,
#     epochs=30,
#     class_weight=class_weight,
#     callbacks=callbacks
# )

# # ================= SAVE MODEL =================
# model.save(os.path.join(MODEL_DIR, "skin_cancer_model.h5"))
# print("Model saved")

# # ================= EVALUATION =================
# y_true, y_prob = [], []

# for images, labels in val_ds:
#     preds = model.predict(images).ravel()
#     y_true.extend(labels.numpy())
#     y_prob.extend(preds)

# y_true = np.array(y_true)
# y_prob = np.array(y_prob)

# # ================= THRESHOLD OPTIMIZATION =================
# precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
# f1 = 2 * precision * recall / (precision + recall + 1e-8)

# valid = np.where(recall >= MIN_RECALL)[0]
# best_idx = valid[np.argmax(f1[valid])] if len(valid) else np.argmax(f1)

# best_threshold = thresholds[best_idx]
# np.save(os.path.join(MODEL_DIR, "best_threshold.npy"), best_threshold)

# print("\nBest Threshold:", best_threshold)
# print("Recall:", recall[best_idx])
# print("Precision:", precision[best_idx])
# print("F1:", f1[best_idx])

# # ================= REPORT =================
# y_pred = (y_prob >= best_threshold).astype(int)

# print("\nClassification Report")
# print(classification_report(y_true, y_pred, target_names=class_names))

# cm = confusion_matrix(y_true, y_pred)

# # ================= PLOTS =================
# def plot_confusion_matrix(cm):
#     plt.figure(figsize=(6, 5))
#     plt.imshow(cm, cmap="Blues")
#     plt.title("Confusion Matrix")
#     plt.xlabel("Predicted")
#     plt.ylabel("Actual")
#     plt.xticks([0, 1], class_names)
#     plt.yticks([0, 1], class_names)
#     for i in range(2):
#         for j in range(2):
#             plt.text(j, i, cm[i, j], ha="center", va="center")
#     plt.colorbar()
#     plt.show()

# def plot_training(metric):
#     values = history1.history[metric] + history2.history[metric]
#     val = history1.history[f"val_{metric}"] + history2.history[f"val_{metric}"]
#     plt.plot(values, label="Train")
#     plt.plot(val, label="Val")
#     plt.title(metric.upper())
#     plt.legend()
#     plt.grid()
#     plt.show()

# # ROC
# fpr, tpr, _ = roc_curve(y_true, y_prob)
# roc_auc = auc(fpr, tpr)

# plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
# plt.plot([0, 1], [0, 1], "--")
# plt.xlabel("FPR")
# plt.ylabel("TPR")
# plt.title("ROC Curve")
# plt.legend()
# plt.show()

# # PR Curve
# plt.plot(recall, precision)
# plt.xlabel("Recall")
# plt.ylabel("Precision")
# plt.title("Precision–Recall Curve")
# plt.show()

# plot_confusion_matrix(cm)
# plot_training("auc")
# plot_training("precision")
# plot_training("recall")
# plot_training("loss")
# import os
# import numpy as np
# import tensorflow as tf
# import matplotlib.pyplot as plt

# from tensorflow.keras.applications import EfficientNetB0
# from tensorflow.keras import layers, models, regularizers
# from sklearn.metrics import (
#     classification_report,
#     confusion_matrix,
#     roc_curve,
#     auc,
#     precision_recall_curve
# )

# # ================= CONFIG =================
# IMG_SIZE = 224
# BATCH_SIZE = 32
# SEED = 42
# DATASET_PATH = "dataset_final"
# MODEL_DIR = "model"
# MIN_RECALL = 0.85

# os.makedirs(MODEL_DIR, exist_ok=True)
# tf.random.set_seed(SEED)
# np.random.seed(SEED)

# # ================= DATA LOADING =================
# train_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     DATASET_PATH,
#     validation_split=0.2,
#     subset="training",
#     seed=SEED,
#     image_size=(IMG_SIZE, IMG_SIZE),
#     batch_size=BATCH_SIZE,
#     label_mode='binary'  # Explicit binary mode
# )

# val_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     DATASET_PATH,
#     validation_split=0.2,
#     subset="validation",
#     seed=SEED,
#     image_size=(IMG_SIZE, IMG_SIZE),
#     batch_size=BATCH_SIZE,
#     label_mode='binary'
# )

# class_names = train_ds.class_names
# print("Classes:", class_names)
# print("Verify: class_names[0] should be 'benign', class_names[1] should be 'melanoma'")

# # ================= CLASS WEIGHTS =================
# ben_count = len(os.listdir(os.path.join(DATASET_PATH, "benign")))
# mel_count = len(os.listdir(os.path.join(DATASET_PATH, "melanoma")))

# print(f"\nDataset composition:")
# print(f"  Benign: {ben_count}")
# print(f"  Melanoma: {mel_count}")
# print(f"  Ratio: {mel_count/ben_count:.2f}:1 (melanoma:benign)")

# # Calculate balanced class weights
# total = ben_count + mel_count
# weight_for_benign = total / (2.0 * ben_count)
# weight_for_melanoma = total / (2.0 * mel_count)

# class_weight = {
#     0: weight_for_benign,    # benign
#     1: weight_for_melanoma   # melanoma
# }

# print(f"\nClass weights: benign={weight_for_benign:.3f}, melanoma={weight_for_melanoma:.3f}")

# # ================= NORMALIZATION =================
# normalization_layer = layers.Rescaling(1./255)

# def prepare_dataset(ds, augment=False):
#     """Prepare dataset with normalization and optional augmentation"""
#     if augment:
#         augmentation = tf.keras.Sequential([
#             layers.RandomFlip("horizontal_and_vertical"),
#             layers.RandomRotation(0.3),
#             layers.RandomZoom(0.2),
#             layers.RandomContrast(0.2),
#             layers.RandomBrightness(0.2),
#         ])
#         ds = ds.map(lambda x, y: (augmentation(x, training=True), y), 
#                     num_parallel_calls=tf.data.AUTOTUNE)
    
#     ds = ds.map(lambda x, y: (normalization_layer(x), y),
#                 num_parallel_calls=tf.data.AUTOTUNE)
#     return ds

# train_ds_prepared = prepare_dataset(train_ds, augment=True)
# val_ds_prepared = prepare_dataset(val_ds, augment=False)

# # Optimize data loading
# train_ds_prepared = train_ds_prepared.cache().shuffle(1000, seed=SEED).prefetch(tf.data.AUTOTUNE)
# val_ds_prepared = val_ds_prepared.cache().prefetch(tf.data.AUTOTUNE)

# # ================= FOCAL LOSS =================
# def focal_loss(alpha=0.25, gamma=2.0):
#     """
#     Focal Loss for addressing class imbalance
#     alpha: weight for positive class (melanoma in your case)
#     gamma: focusing parameter
#     """
#     def loss_fn(y_true, y_pred):
#         # Clip predictions to prevent log(0)
#         y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        
#         # Calculate cross entropy
#         cross_entropy = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
        
#         # Calculate focal weight
#         weight = alpha * y_true * tf.pow(1 - y_pred, gamma) + \
#                  (1 - alpha) * (1 - y_true) * tf.pow(y_pred, gamma)
        
#         focal_loss_value = weight * cross_entropy
#         return tf.reduce_mean(focal_loss_value)
    
#     return loss_fn

# # ================= MODEL ARCHITECTURE =================
# def create_model(trainable_base=False):
#     """Create model with EfficientNetB0 backbone"""
    
#     # Load base model
#     base_model = EfficientNetB0(
#         weights="imagenet",
#         include_top=False,
#         input_shape=(IMG_SIZE, IMG_SIZE, 3)
#     )
#     base_model.trainable = trainable_base
    
#     # Build model
#     inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name='input_layer')
    
#     # Base model
#     x = base_model(inputs, training=False)
    
#     # Classification head with strong regularization
#     x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
#     x = layers.BatchNormalization(name='bn1')(x)
#     x = layers.Dropout(0.5, name='dropout1')(x)
    
#     x = layers.Dense(
#         512, 
#         activation='relu',
#         kernel_regularizer=regularizers.l2(0.001),
#         name='dense1'
#     )(x)
#     x = layers.BatchNormalization(name='bn2')(x)
#     x = layers.Dropout(0.5, name='dropout2')(x)
    
#     x = layers.Dense(
#         128,
#         activation='relu', 
#         kernel_regularizer=regularizers.l2(0.001),
#         name='dense2'
#     )(x)
#     x = layers.BatchNormalization(name='bn3')(x)
#     x = layers.Dropout(0.3, name='dropout3')(x)
    
#     # Output layer
#     outputs = layers.Dense(1, activation='sigmoid', name='output')(x)
    
#     model = models.Model(inputs, outputs, name='skin_cancer_detector')
#     return model, base_model

# # ================= STAGE 1: FROZEN BASE =================
# print("\n" + "="*60)
# print("STAGE 1: Training with frozen base model")
# print("="*60)

# model, base_model = create_model(trainable_base=False)

# # Compile with binary crossentropy for stability
# model.compile(
#     optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
#     loss='binary_crossentropy',
#     metrics=[
#         'accuracy',
#         tf.keras.metrics.AUC(name='auc'),
#         tf.keras.metrics.Precision(name='precision'),
#         tf.keras.metrics.Recall(name='recall'),
#     ]
# )

# model.summary()

# # Callbacks for stage 1
# checkpoint_path_stage1 = os.path.join(MODEL_DIR, "stage1_best.keras")

# callbacks_stage1 = [
#     tf.keras.callbacks.ModelCheckpoint(
#         checkpoint_path_stage1,
#         monitor='val_auc',
#         mode='max',
#         save_best_only=True,
#         verbose=1
#     ),
#     tf.keras.callbacks.EarlyStopping(
#         monitor='val_auc',
#         mode='max',
#         patience=10,
#         restore_best_weights=True,
#         verbose=1
#     ),
#     tf.keras.callbacks.ReduceLROnPlateau(
#         monitor='val_loss',
#         factor=0.5,
#         patience=3,
#         min_lr=1e-7,
#         verbose=1
#     )
# ]

# # Train stage 1
# history1 = model.fit(
#     train_ds_prepared,
#     validation_data=val_ds_prepared,
#     epochs=25,
#     class_weight=class_weight,
#     callbacks=callbacks_stage1,
#     verbose=1
# )

# # ================= STAGE 2: PARTIAL UNFREEZING =================
# print("\n" + "="*60)
# print("STAGE 2: Fine-tuning top layers")
# print("="*60)

# # Load best weights from stage 1
# model.load_weights(checkpoint_path_stage1)

# # Unfreeze top layers only (last 50 layers)
# base_model.trainable = True

# # Freeze bottom layers
# for layer in base_model.layers[:-50]:
#     layer.trainable = False

# print(f"Trainable layers: {sum([1 for layer in model.layers if layer.trainable])}")
# print(f"Total layers: {len(model.layers)}")

# # Compile with focal loss and lower learning rate
# model.compile(
#     optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
#     loss=focal_loss(alpha=0.25, gamma=2.0),
#     metrics=[
#         'accuracy',
#         tf.keras.metrics.AUC(name='auc'),
#         tf.keras.metrics.Precision(name='precision'),
#         tf.keras.metrics.Recall(name='recall'),
#     ]
# )

# checkpoint_path_stage2 = os.path.join(MODEL_DIR, "stage2_best.keras")

# callbacks_stage2 = [
#     tf.keras.callbacks.ModelCheckpoint(
#         checkpoint_path_stage2,
#         monitor='val_auc',
#         mode='max',
#         save_best_only=True,
#         verbose=1
#     ),
#     tf.keras.callbacks.EarlyStopping(
#         monitor='val_auc',
#         mode='max',
#         patience=8,
#         restore_best_weights=True,
#         verbose=1
#     ),
#     tf.keras.callbacks.ReduceLROnPlateau(
#         monitor='val_loss',
#         factor=0.5,
#         patience=3,
#         min_lr=1e-8,
#         verbose=1
#     )
# ]

# # Train stage 2
# history2 = model.fit(
#     train_ds_prepared,
#     validation_data=val_ds_prepared,
#     epochs=20,
#     class_weight=class_weight,
#     callbacks=callbacks_stage2,
#     verbose=1
# )

# # ================= STAGE 3: FULL FINE-TUNING (OPTIONAL) =================
# print("\n" + "="*60)
# print("STAGE 3: Full fine-tuning (very low LR)")
# print("="*60)

# # Load best from stage 2
# model.load_weights(checkpoint_path_stage2)

# # Unfreeze all layers
# for layer in base_model.layers:
#     layer.trainable = True

# # Very low learning rate
# model.compile(
#     optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
#     loss=focal_loss(alpha=0.25, gamma=2.0),
#     metrics=[
#         'accuracy',
#         tf.keras.metrics.AUC(name='auc'),
#         tf.keras.metrics.Precision(name='precision'),
#         tf.keras.metrics.Recall(name='recall'),
#     ]
# )

# checkpoint_path_final = os.path.join(MODEL_DIR, "final_best.keras")

# callbacks_stage3 = [
#     tf.keras.callbacks.ModelCheckpoint(
#         checkpoint_path_final,
#         monitor='val_auc',
#         mode='max',
#         save_best_only=True,
#         verbose=1
#     ),
#     tf.keras.callbacks.EarlyStopping(
#         monitor='val_auc',
#         mode='max',
#         patience=5,
#         restore_best_weights=True,
#         verbose=1
#     ),
#     tf.keras.callbacks.ReduceLROnPlateau(
#         monitor='val_loss',
#         factor=0.5,
#         patience=2,
#         min_lr=1e-9,
#         verbose=1
#     )
# ]

# history3 = model.fit(
#     train_ds_prepared,
#     validation_data=val_ds_prepared,
#     epochs=15,
#     class_weight=class_weight,
#     callbacks=callbacks_stage3,
#     verbose=1
# )

# # Load best model
# model.load_weights(checkpoint_path_final)

# # ================= SAVE FINAL MODEL =================
# final_model_path = os.path.join(MODEL_DIR, "skin_cancer_model_final.keras")
# model.save(final_model_path)
# print(f"\n✓ Final model saved to: {final_model_path}")

# # ================= EVALUATION =================
# print("\n" + "="*60)
# print("EVALUATION ON VALIDATION SET")
# print("="*60)

# y_true, y_prob = [], []

# for images, labels in val_ds_prepared:
#     preds = model.predict(images, verbose=0).ravel()
#     y_true.extend(labels.numpy())
#     y_prob.extend(preds)

# y_true = np.array(y_true).astype(int)
# y_prob = np.array(y_prob)

# # ================= THRESHOLD OPTIMIZATION =================
# precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
# f1 = 2 * precision * recall / (precision + recall + 1e-8)

# # Find best threshold with minimum recall constraint
# valid_indices = np.where(recall >= MIN_RECALL)[0]

# if len(valid_indices) > 0:
#     best_idx = valid_indices[np.argmax(f1[valid_indices])]
# else:
#     # If no threshold meets recall requirement, pick best F1
#     best_idx = np.argmax(f1)
#     print(f"\n⚠️  Warning: No threshold achieves {MIN_RECALL} recall")

# best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

# # Save threshold
# np.save(os.path.join(MODEL_DIR, "best_threshold.npy"), best_threshold)

# print(f"\n✓ Optimal Threshold: {best_threshold:.4f}")
# print(f"  Precision: {precision[best_idx]:.4f}")
# print(f"  Recall: {recall[best_idx]:.4f}")
# print(f"  F1-Score: {f1[best_idx]:.4f}")

# # ================= CLASSIFICATION REPORT =================
# y_pred = (y_prob >= best_threshold).astype(int)

# print("\n" + "="*60)
# print("CLASSIFICATION REPORT")
# print("="*60)
# print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# cm = confusion_matrix(y_true, y_pred)
# print("\nConfusion Matrix:")
# print(cm)
# print(f"\nTrue Negatives (Benign correctly classified): {cm[0,0]}")
# print(f"False Positives (Benign classified as Melanoma): {cm[0,1]}")
# print(f"False Negatives (Melanoma classified as Benign): {cm[1,0]}")
# print(f"True Positives (Melanoma correctly classified): {cm[1,1]}")

# # ================= VISUALIZATION =================
# print("\nGenerating visualizations...")

# # Combine all histories
# all_history = {}
# for key in history1.history.keys():
#     all_history[key] = (history1.history.get(key, []) + 
#                         history2.history.get(key, []) + 
#                         history3.history.get(key, []))

# def plot_metric(metric, save_path):
#     """Plot training metric"""
#     train_values = all_history.get(metric, [])
#     val_values = all_history.get(f'val_{metric}', [])
    
#     if not train_values or not val_values:
#         print(f"Metric '{metric}' not found")
#         return
    
#     plt.figure(figsize=(10, 6))
#     epochs = range(1, len(train_values) + 1)
    
#     plt.plot(epochs, train_values, 'b-', label=f'Training {metric}', linewidth=2)
#     plt.plot(epochs, val_values, 'r-', label=f'Validation {metric}', linewidth=2)
    
#     # Add stage markers
#     stage1_end = len(history1.history[metric])
#     stage2_end = stage1_end + len(history2.history[metric])
    
#     plt.axvline(x=stage1_end, color='gray', linestyle='--', alpha=0.5, label='Stage 1→2')
#     plt.axvline(x=stage2_end, color='gray', linestyle=':', alpha=0.5, label='Stage 2→3')
    
#     plt.title(f'Training History - {metric.upper()}', fontsize=14, fontweight='bold')
#     plt.xlabel('Epoch', fontsize=12)
#     plt.ylabel(metric.capitalize(), fontsize=12)
#     plt.legend(loc='best')
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close()

# # Plot metrics
# metrics_to_plot = ['loss', 'accuracy', 'auc', 'precision', 'recall']
# for metric in metrics_to_plot:
#     plot_metric(metric, os.path.join(MODEL_DIR, f'training_{metric}.png'))

# # ROC Curve
# fpr, tpr, _ = roc_curve(y_true, y_prob)
# roc_auc = auc(fpr, tpr)

# plt.figure(figsize=(8, 8))
# plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.3f})')
# plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
# plt.xlim([0.0, 1.0])
# plt.ylim([0.0, 1.05])
# plt.xlabel('False Positive Rate', fontsize=12)
# plt.ylabel('True Positive Rate', fontsize=12)
# plt.title('ROC Curve - Melanoma Detection', fontsize=14, fontweight='bold')
# plt.legend(loc='lower right')
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig(os.path.join(MODEL_DIR, 'roc_curve.png'), dpi=300, bbox_inches='tight')
# plt.close()

# # Precision-Recall Curve
# plt.figure(figsize=(8, 8))
# plt.plot(recall, precision, 'b-', linewidth=2)
# plt.scatter(recall[best_idx], precision[best_idx], color='red', s=100, 
#             label=f'Optimal (Threshold={best_threshold:.3f})', zorder=5)
# plt.xlabel('Recall', fontsize=12)
# plt.ylabel('Precision', fontsize=12)
# plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig(os.path.join(MODEL_DIR, 'precision_recall_curve.png'), dpi=300, bbox_inches='tight')
# plt.close()

# # Confusion Matrix
# plt.figure(figsize=(8, 6))
# plt.imshow(cm, interpolation='nearest', cmap='Blues')
# plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
# plt.colorbar()
# tick_marks = np.arange(len(class_names))
# plt.xticks(tick_marks, class_names, rotation=45)
# plt.yticks(tick_marks, class_names)

# # Add text annotations
# thresh = cm.max() / 2.
# for i in range(cm.shape[0]):
#     for j in range(cm.shape[1]):
#         plt.text(j, i, format(cm[i, j], 'd'),
#                 ha="center", va="center",
#                 color="white" if cm[i, j] > thresh else "black",
#                 fontsize=14, fontweight='bold')

# plt.ylabel('True Label', fontsize=12)
# plt.xlabel('Predicted Label', fontsize=12)
# plt.tight_layout()
# plt.savefig(os.path.join(MODEL_DIR, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
# plt.close()

# print(f"\n✓ All visualizations saved to {MODEL_DIR}/")

# print("\n" + "="*60)
# print("TRAINING COMPLETE!")
# print("="*60)
# print(f"Final Model: {final_model_path}")
# print(f"Best Threshold: {best_threshold:.4f}")
# print(f"Validation AUC: {roc_auc:.4f}")
# print("="*60)
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import gc

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models, regularizers
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)

# ================= MEMORY OPTIMIZATION =================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✓ GPU memory growth enabled for {len(gpus)} GPU(s)")
    except RuntimeError as e:
        print(f"GPU config error: {e}")

# DON'T use mixed precision - it causes shape mismatch errors when loading weights
print("✓ Using float32 precision (stable)")

# ================= CONFIG =================
IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42
DATASET_PATH = "dataset_final"
MODEL_DIR = "model"
MIN_RECALL = 0.85

os.makedirs(MODEL_DIR, exist_ok=True)
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ================= DATA LOADING =================
print("\nLoading datasets...")

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

class_names = train_ds.class_names
print("Classes:", class_names)

# ================= CLASS WEIGHTS =================
ben_count = len(os.listdir(os.path.join(DATASET_PATH, "benign")))
mel_count = len(os.listdir(os.path.join(DATASET_PATH, "melanoma")))

print(f"\nDataset composition:")
print(f"  Benign: {ben_count}")
print(f"  Melanoma: {mel_count}")
print(f"  Ratio: {mel_count/ben_count:.2f}:1")

total = ben_count + mel_count
weight_for_benign = total / (2.0 * ben_count)
weight_for_melanoma = total / (2.0 * mel_count)

class_weight = {
    0: weight_for_benign,
    1: weight_for_melanoma
}

print(f"Class weights: benign={weight_for_benign:.3f}, melanoma={weight_for_melanoma:.3f}")

# ================= NORMALIZATION & AUGMENTATION =================
normalization_layer = layers.Rescaling(1./255)

# Conservative augmentation
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
])

def prepare_dataset(ds, augment=False):
    if augment:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), 
                    num_parallel_calls=tf.data.AUTOTUNE)
    
    ds = ds.map(lambda x, y: (normalization_layer(x), y),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds

train_ds_prepared = prepare_dataset(train_ds, augment=True)
val_ds_prepared = prepare_dataset(val_ds, augment=False)

train_ds_prepared = train_ds_prepared.prefetch(tf.data.AUTOTUNE)
val_ds_prepared = val_ds_prepared.cache().prefetch(tf.data.AUTOTUNE)

# ================= FOCAL LOSS =================
def focal_loss(alpha=0.25, gamma=2.0):
    def loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        cross_entropy = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
        weight = alpha * y_true * tf.pow(1 - y_pred, gamma) + \
                 (1 - alpha) * (1 - y_true) * tf.pow(y_pred, gamma)
        return tf.reduce_mean(weight * cross_entropy)
    return loss_fn

# ================= MODEL ARCHITECTURE =================
def create_model():
    """Create model - simpler to avoid overfitting"""
    
    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base_model.trainable = False  # Always start frozen
    
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    
    x = layers.Dense(
        128,  # Smaller to prevent overfitting
        activation='relu',
        kernel_regularizer=regularizers.l2(0.01)  # Stronger regularization
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs, outputs)
    return model, base_model

# ================= STAGE 1: FROZEN BASE =================
print("\n" + "="*60)
print("STAGE 1: Training with frozen base model")
print("="*60)

model, base_model = create_model()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
    ]
)

model.summary()

checkpoint_path_stage1 = os.path.join(MODEL_DIR, "stage1_best.keras")

callbacks_stage1 = [
    tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path_stage1,
        monitor='val_auc',
        mode='max',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor='val_auc',
        mode='max',
        patience=15,  # More patience
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
]

print("\nStarting Stage 1 training...")
history1 = model.fit(
    train_ds_prepared,
    validation_data=val_ds_prepared,
    epochs=30,
    class_weight=class_weight,
    callbacks=callbacks_stage1,
    verbose=1
)

# Save history
import pickle
with open(os.path.join(MODEL_DIR, 'history_stage1.pkl'), 'wb') as f:
    pickle.dump(history1.history, f)

print("✓ Stage 1 complete")

# Evaluate Stage 1
print("\nStage 1 Evaluation:")
stage1_results = model.evaluate(val_ds_prepared, verbose=0)
for metric, value in zip(model.metrics_names, stage1_results):
    print(f"  {metric}: {value:.4f}")

# Check if Stage 1 is good enough
if stage1_results[2] < 0.70:  # AUC index
    print("\n⚠️  WARNING: Stage 1 AUC < 0.70. Training may have issues.")
    print("Consider:")
    print("  1. Checking your dataset (correct labels?)")
    print("  2. Increasing epochs")
    print("  3. Adjusting learning rate")
    response = input("\nContinue to Stage 2? (y/n): ")
    if response.lower() != 'y':
        print("Training stopped. Use Stage 1 model.")
        exit(0)

# ================= STAGE 2: VERY CONSERVATIVE FINE-TUNING =================
print("\n" + "="*60)
print("STAGE 2: Conservative fine-tuning")
print("="*60)

# Unfreeze only top 30 layers (very conservative)
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Freeze all batch norm layers to prevent instability
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

print(f"Trainable layers: {sum([layer.trainable for layer in model.layers])}")

# Recompile with VERY low learning rate and focal loss
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # Lower LR
    loss=focal_loss(alpha=0.25, gamma=2.0),
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
    ]
)

checkpoint_path_stage2 = os.path.join(MODEL_DIR, "stage2_best.keras")

callbacks_stage2 = [
    tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path_stage2,
        monitor='val_auc',
        mode='max',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor='val_auc',
        mode='max',
        patience=10,
        restore_best_weights=True,
        verbose=1,
        min_delta=0.001  # Require meaningful improvement
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-8,
        verbose=1
    )
]

print("\nStarting Stage 2 training...")
history2 = model.fit(
    train_ds_prepared,
    validation_data=val_ds_prepared,
    epochs=25,
    class_weight=class_weight,
    callbacks=callbacks_stage2,
    verbose=1
)

# Save history
with open(os.path.join(MODEL_DIR, 'history_stage2.pkl'), 'wb') as f:
    pickle.dump(history2.history, f)

print("✓ Stage 2 complete")

# Evaluate Stage 2
print("\nStage 2 Evaluation:")
stage2_results = model.evaluate(val_ds_prepared, verbose=0)
for metric, value in zip(model.metrics_names, stage2_results):
    print(f"  {metric}: {value:.4f}")

# Compare Stage 1 vs Stage 2
stage1_auc = stage1_results[2]
stage2_auc = stage2_results[2]

if stage2_auc < stage1_auc:
    print(f"\n⚠️  Stage 2 AUC ({stage2_auc:.4f}) is worse than Stage 1 ({stage1_auc:.4f})")
    print("Using Stage 1 model as final model")
    model.load_weights(checkpoint_path_stage1)
    final_checkpoint = checkpoint_path_stage1
    all_history = history1.history
else:
    print(f"\n✓ Stage 2 improved: {stage1_auc:.4f} → {stage2_auc:.4f}")
    final_checkpoint = checkpoint_path_stage2
    all_history = {}
    for key in history1.history.keys():
        all_history[key] = history1.history[key] + history2.history.get(key, [])

# ================= SAVE FINAL MODEL =================
final_model_path = os.path.join(MODEL_DIR, "skin_cancer_model_final.keras")
model.save(final_model_path)
print(f"\n✓ Final model saved to: {final_model_path}")

# ================= EVALUATION =================
print("\n" + "="*60)
print("FINAL EVALUATION ON VALIDATION SET")
print("="*60)

y_true, y_prob = [], []

for images, labels in val_ds_prepared:
    preds = model.predict(images, verbose=0).ravel()
    y_true.extend(labels.numpy())
    y_prob.extend(preds)

y_true = np.array(y_true).astype(int)
y_prob = np.array(y_prob)

# ================= THRESHOLD OPTIMIZATION =================
precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
f1 = 2 * precision * recall / (precision + recall + 1e-8)

valid_indices = np.where(recall >= MIN_RECALL)[0]

if len(valid_indices) > 0:
    best_idx = valid_indices[np.argmax(f1[valid_indices])]
    print(f"\n✓ Found threshold meeting {MIN_RECALL} recall requirement")
else:
    best_idx = np.argmax(f1)
    print(f"\n⚠️  No threshold achieves {MIN_RECALL} recall")
    print(f"   Using best F1 threshold instead (recall={recall[best_idx]:.4f})")

best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
np.save(os.path.join(MODEL_DIR, "best_threshold.npy"), best_threshold)

print(f"\nOptimal Threshold: {best_threshold:.4f}")
print(f"  Precision: {precision[best_idx]:.4f}")
print(f"  Recall: {recall[best_idx]:.4f}")
print(f"  F1-Score: {f1[best_idx]:.4f}")

# ================= CLASSIFICATION REPORT =================
y_pred = (y_prob >= best_threshold).astype(int)

print("\n" + "="*60)
print("CLASSIFICATION REPORT")
print("="*60)
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:")
print(cm)
print(f"\nTrue Negatives (Benign→Benign): {cm[0,0]}")
print(f"False Positives (Benign→Melanoma): {cm[0,1]}")
print(f"False Negatives (Melanoma→Benign): {cm[1,0]} ⚠️  DANGEROUS")
print(f"True Positives (Melanoma→Melanoma): {cm[1,1]}")

# Calculate additional metrics
sensitivity = cm[1,1] / (cm[1,1] + cm[1,0])  # Recall for melanoma
specificity = cm[0,0] / (cm[0,0] + cm[0,1])  # Recall for benign

print(f"\nSensitivity (Melanoma detection): {sensitivity:.4f}")
print(f"Specificity (Benign detection): {specificity:.4f}")

# ================= VISUALIZATION =================
print("\nGenerating visualizations...")

def plot_metric(metric, save_path):
    train_values = all_history.get(metric, [])
    val_values = all_history.get(f'val_{metric}', [])
    
    if not train_values or not val_values:
        return
    
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_values) + 1)
    
    plt.plot(epochs, train_values, 'b-', label='Training', linewidth=2)
    plt.plot(epochs, val_values, 'r-', label='Validation', linewidth=2)
    
    if len(history2.history) > 0 and stage2_auc >= stage1_auc:
        stage1_end = len(history1.history[metric])
        plt.axvline(x=stage1_end, color='gray', linestyle='--', alpha=0.5, 
                   label='Stage 1→2')
    
    plt.title(f'{metric.upper()}', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel(metric.capitalize(), fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

metrics_to_plot = ['loss', 'accuracy', 'auc', 'precision', 'recall']
for metric in metrics_to_plot:
    plot_metric(metric, os.path.join(MODEL_DIR, f'final_training_{metric}.png'))

# ROC Curve
fpr, tpr, _ = roc_curve(y_true, y_prob)
roc_auc_value = auc(fpr, tpr)

plt.figure(figsize=(8, 8))
plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc_value:.3f})')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve - Melanoma Detection', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'final_roc_curve.png'), dpi=150, bbox_inches='tight')
plt.close()

# Precision-Recall Curve
plt.figure(figsize=(8, 8))
plt.plot(recall, precision, 'b-', linewidth=2)
plt.scatter(recall[best_idx], precision[best_idx], color='red', s=150, 
            label=f'Optimal (T={best_threshold:.3f})', zorder=5, marker='*')
plt.axhline(y=MIN_RECALL, color='green', linestyle='--', alpha=0.5, 
            label=f'Min Recall={MIN_RECALL}')
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'final_pr_curve.png'), dpi=150, bbox_inches='tight')
plt.close()

# Confusion Matrix
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
ax.figure.colorbar(im, ax=ax)

ax.set(xticks=np.arange(cm.shape[1]),
       yticks=np.arange(cm.shape[0]),
       xticklabels=class_names,
       yticklabels=class_names,
       title='Confusion Matrix',
       ylabel='True Label',
       xlabel='Predicted Label')

plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'final_confusion_matrix.png'), dpi=150, bbox_inches='tight')
plt.close()

print(f"✓ All visualizations saved to {MODEL_DIR}/")

# ================= FINAL SUMMARY =================
print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"Model: {final_model_path}")
print(f"Threshold: {best_threshold:.4f}")
print(f"Validation AUC: {roc_auc_value:.4f}")
print(f"Sensitivity (Melanoma): {sensitivity:.4f}")
print(f"Specificity (Benign): {specificity:.4f}")
print(f"F1-Score: {f1[best_idx]:.4f}")
print("="*60)

if sensitivity < MIN_RECALL:
    print(f"\n⚠️  WARNING: Sensitivity ({sensitivity:.4f}) is below target ({MIN_RECALL})")
    print("Consider:")
    print("  - Lowering classification threshold")
    print("  - Adding more melanoma samples to dataset")
    print("  - Increasing focal loss alpha parameter")

if specificity < 0.60:
    print(f"\n⚠️  WARNING: Specificity ({specificity:.4f}) is low")
    print("Many benign cases will be flagged as melanoma (false positives)")
    print("This is acceptable for medical screening (better safe than sorry)")

print("\n✓ Training artifacts saved:")
print(f"  - Model: {final_model_path}")
print(f"  - Threshold: {MODEL_DIR}/best_threshold.npy")
print(f"  - Plots: {MODEL_DIR}/final_*.png")
print(f"  - History: {MODEL_DIR}/history_*.pkl") 