import tensorflow as tf

model = tf.keras.models.load_model("model/skin_cancer_model.h5")
model.summary()
