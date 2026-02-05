# import tensorflow as tf
# import numpy as np
# import cv2
# import matplotlib.pyplot as plt
# from gradcam import generate_gradcam

# # Load model
# model = tf.keras.models.load_model(r"C:\Users\pripa\OneDrive\Desktop\VS Code\skin_cancer_detection\model\skin_cancer_model.h5")

# # Load and preprocess image
# img = cv2.imread("sample.jpg")
# img = cv2.resize(img, (224, 224))
# img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# img_norm = img_rgb / 255.0
# img_array = np.expand_dims(img_norm, axis=0)

# # Generate Grad-CAM
# heatmap = generate_gradcam(model, img_array)

# # Resize heatmap
# heatmap = cv2.resize(heatmap, (224, 224))
# heatmap = np.uint8(255 * heatmap)
# heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

# # Overlay
# superimposed = cv2.addWeighted(img_rgb, 0.6, heatmap, 0.4, 0)

# plt.imshow(superimposed)
# plt.axis("off")
# plt.title("Grad-CAM – Melanoma Attention")
# plt.show()
import cv2
import numpy as np
import tensorflow as tf
from gradcam import make_gradcam_heatmap, overlay_gradcam

# ================= CONFIG =================
MODEL_PATH = r"C:\Users\pripa\OneDrive\Desktop\VS Code\skin_cancer_detection\model\skin_cancer_model.h5"
IMAGE_PATH = r"C:\Users\pripa\OneDrive\Desktop\VS Code\skin_cancer_detection\test_image.jpg"
IMG_SIZE = 224

# ================= LOAD MODEL =================
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully")

# ================= LOAD IMAGE =================
original_img = cv2.imread(IMAGE_PATH)
if original_img is None:
    raise ValueError("Image not found. Check IMAGE_PATH")

# BGR → RGB
original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

# Resize
img = cv2.resize(original_img, (IMG_SIZE, IMG_SIZE))

# Normalize (same as training)
img_norm = img.astype(np.float32) / 255.0

# Batch dimension
img_array = np.expand_dims(img_norm, axis=0)

# ================= MODEL PREDICTION =================
pred = model.predict(img_array, verbose=0)[0][0]
print(f"Raw model output: {pred:.6f}")

# ================= GRAD-CAM =================
# IMPORTANT: do NOT wrap img_array here
heatmap = make_gradcam_heatmap(img_array, model)
gradcam_img = overlay_gradcam(img, heatmap)

# ================= DISPLAY =================
gradcam_img = cv2.cvtColor(gradcam_img, cv2.COLOR_RGB2BGR)

cv2.imshow("Grad-CAM Result", gradcam_img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ================= SAVE OUTPUT =================
cv2.imwrite("gradcam_result.jpg", gradcam_img)
print("Grad-CAM image saved as gradcam_result.jpg")
