import tensorflow as tf

OLD_MODEL_PATH = r"C:\Users\pripa\OneDrive\Desktop\VS Code\skin_cancer_detection\model\skin_cancer_model.h5"
NEW_MODEL_PATH = r"C:\Users\pripa\OneDrive\Desktop\VS Code\skin_cancer_detection\model\skin_cancer_model.tf213.h5"

# Load without compiling (important)
model = tf.keras.models.load_model(
    OLD_MODEL_PATH,
    compile=False
)

print("Model loaded successfully (compile=False)")

# Re-save using TF 2.13 compatible format
model.save(NEW_MODEL_PATH)

print("Model re-saved as:", NEW_MODEL_PATH)
