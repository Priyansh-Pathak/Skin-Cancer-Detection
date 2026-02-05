# import tensorflow as tf
# import numpy as np
# import cv2

# def generate_gradcam(
#     model,
#     img_array,
#     layer_name="top_conv"  # EfficientNet last conv layer
# ):
#     """
#     Generates Grad-CAM heatmap for a given image and model.

#     Args:
#         model: Trained Keras model
#         img_array: Preprocessed image array of shape (1, 224, 224, 3)
#         layer_name: Name of last convolutional layer

#     Returns:
#         heatmap: Normalized Grad-CAM heatmap (H x W)
#     """

#     # Create a model that maps input to activations + predictions
#     grad_model = tf.keras.models.Model(
#         inputs=model.inputs,
#         outputs=[model.get_layer(layer_name).output, model.output]
#     )

#     # Record gradients
#     with tf.GradientTape() as tape:
#         conv_outputs, predictions = grad_model(img_array)
#         loss = predictions[:, 0]

#     # Compute gradients of loss w.r.t conv outputs
#     grads = tape.gradient(loss, conv_outputs)

#     # Global average pooling of gradients
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

#     # Weight feature maps
#     conv_outputs = conv_outputs[0]
#     heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

#     # Apply ReLU
#     heatmap = tf.maximum(heatmap, 0)

#     # Normalize safely
#     max_val = tf.reduce_max(heatmap)
#     if max_val == 0:
#         return heatmap.numpy()

#     heatmap /= max_val

#     return heatmap.numpy()
import tensorflow as tf
import numpy as np
import cv2


def make_gradcam_heatmap(img_array, model):
    """
    FINAL, STABLE Grad-CAM using Functional wrapper
    Works reliably with Keras 3 + Sequential models
    """

    # 🔹 Wrap Sequential model into Functional
    functional_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=model.outputs
    )

    # Get EfficientNet backbone
    effnet = functional_model.get_layer("efficientnetb0")

    # Last conv layer of EfficientNet
    last_conv_layer = effnet.get_layer("top_conv")

    # Build Grad-CAM model
    grad_model = tf.keras.Model(
        inputs=functional_model.inputs,
        outputs=[last_conv_layer.output, functional_model.outputs[0]]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        loss = predictions[:, 0]

    # Gradients
    grads = tape.gradient(loss, conv_outputs)

    # Channel-wise mean
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()


def overlay_gradcam(original_img, heatmap, alpha=0.4):
    heatmap = cv2.resize(
        heatmap,
        (original_img.shape[1], original_img.shape[0])
    )
    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_img, 1 - alpha, heatmap, alpha, 0)

    return overlay
