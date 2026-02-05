import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image

# ================= CONFIG =================
MODEL_PATH = "model/skin_cancer_model_final.keras"
THRESHOLD_PATH = "model/best_threshold.npy"
IMG_SIZE = 224

# ================= LOAD MODEL =================
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
threshold = np.load(THRESHOLD_PATH)

print(f"✓ Model loaded successfully")
print(f"✓ Classification threshold: {threshold:.4f}")

# ================= PREPROCESSING =================
def preprocess_image(image_path):
    """
    Load and preprocess a single image for prediction
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Preprocessed image tensor, original image
    """
    # Load image
    img = Image.open(image_path).convert('RGB')
    original_img = img.copy()
    
    # Resize
    img = img.resize((IMG_SIZE, IMG_SIZE))
    
    # Convert to array and normalize
    img_array = np.array(img) / 255.0
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array, original_img

# ================= PREDICTION =================
def predict_single_image(image_path, show_plot=True):
    """
    Predict whether a skin lesion is benign or melanoma
    
    Args:
        image_path: Path to the image
        show_plot: Whether to display the result
        
    Returns:
        Dictionary with prediction results
    """
    # Preprocess
    img_array, original_img = preprocess_image(image_path)
    
    # Predict
    prediction = model.predict(img_array, verbose=0)[0][0]
    
    # Classify using threshold
    is_melanoma = prediction >= threshold
    class_name = "Melanoma" if is_melanoma else "Benign"
    confidence = prediction if is_melanoma else (1 - prediction)
    
    result = {
        'class': class_name,
        'confidence': confidence,
        'raw_probability': prediction,
        'is_melanoma': is_melanoma
    }
    
    # Display
    if show_plot:
        plt.figure(figsize=(10, 6))
        plt.imshow(original_img)
        plt.axis('off')
        
        # Color based on prediction
        color = 'red' if is_melanoma else 'green'
        
        title = f"Prediction: {class_name}\n"
        title += f"Confidence: {confidence*100:.2f}%\n"
        title += f"Raw Probability: {prediction:.4f} (Threshold: {threshold:.4f})"
        
        plt.title(title, fontsize=14, fontweight='bold', color=color)
        plt.tight_layout()
        plt.show()
    
    return result

# ================= BATCH PREDICTION =================
def predict_directory(directory_path, output_csv=None):
    """
    Predict all images in a directory
    
    Args:
        directory_path: Path to directory containing images
        output_csv: Optional path to save results as CSV
        
    Returns:
        List of prediction results
    """
    results = []
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = [f for f in os.listdir(directory_path) 
                   if os.path.splitext(f)[1].lower() in image_extensions]
    
    print(f"\nProcessing {len(image_files)} images...")
    
    for idx, filename in enumerate(image_files, 1):
        image_path = os.path.join(directory_path, filename)
        
        try:
            result = predict_single_image(image_path, show_plot=False)
            result['filename'] = filename
            results.append(result)
            
            print(f"[{idx}/{len(image_files)}] {filename}: {result['class']} "
                  f"({result['confidence']*100:.1f}% confidence)")
            
        except Exception as e:
            print(f"[{idx}/{len(image_files)}] {filename}: ERROR - {str(e)}")
    
    # Save to CSV if requested
    if output_csv:
        import pandas as pd
        df = pd.DataFrame(results)
        df.to_csv(output_csv, index=False)
        print(f"\n✓ Results saved to {output_csv}")
    
    return results

# ================= STATISTICS =================
def print_statistics(results):
    """Print summary statistics from batch predictions"""
    if not results:
        print("No results to display")
        return
    
    melanoma_count = sum(1 for r in results if r['is_melanoma'])
    benign_count = len(results) - melanoma_count
    
    avg_confidence = np.mean([r['confidence'] for r in results])
    
    print("\n" + "="*60)
    print("PREDICTION SUMMARY")
    print("="*60)
    print(f"Total images: {len(results)}")
    print(f"Melanoma detected: {melanoma_count} ({melanoma_count/len(results)*100:.1f}%)")
    print(f"Benign detected: {benign_count} ({benign_count/len(results)*100:.1f}%)")
    print(f"Average confidence: {avg_confidence*100:.2f}%")
    print("="*60)

# ================= EXAMPLE USAGE =================
if __name__ == "__main__":
    import sys
    
    # Example 1: Single image prediction
    print("\n" + "="*60)
    print("SINGLE IMAGE PREDICTION")
    print("="*60)
    
    # Check if image path provided as argument
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        
        if os.path.isfile(image_path):
            result = predict_single_image(image_path)
            print(f"\n{'⚠️  MELANOMA DETECTED' if result['is_melanoma'] else '✓ BENIGN'}")
            print(f"Confidence: {result['confidence']*100:.2f}%")
            
        elif os.path.isdir(image_path):
            # Batch prediction
            print(f"\nProcessing directory: {image_path}")
            results = predict_directory(image_path, output_csv="predictions.csv")
            print_statistics(results)
            
        else:
            print(f"Error: {image_path} not found")
    
    else:
        print("\nUsage:")
        print("  Single image:  python inference.py path/to/image.jpg")
        print("  Directory:     python inference.py path/to/image_folder/")
        print("\nExample with test image:")
        
        # Try to predict the test image if it exists
        test_image = "test_image.jpg"
        if os.path.exists(test_image):
            result = predict_single_image(test_image)
            print(f"\n{'⚠️  MELANOMA DETECTED' if result['is_melanoma'] else '✓ BENIGN'}")
            print(f"Confidence: {result['confidence']*100:.2f}%")
        else:
            print(f"\nNo test image found. Please provide an image path as argument.")

# ================= UTILITY FUNCTIONS =================
def predict_with_gradcam(image_path, layer_name='top_conv'):
    """
    Generate prediction with GradCAM visualization (advanced)
    Shows which parts of the image the model focuses on
    """
    # This is a placeholder for GradCAM implementation
    # Would require additional setup to visualize attention
    print("GradCAM visualization not implemented yet")
    print("For now, use: predict_single_image(image_path)")

def batch_predict_with_uncertainty(image_path, n_iterations=10):
    """
    Multiple predictions with dropout to estimate uncertainty
    Useful for identifying ambiguous cases
    """
    img_array, _ = preprocess_image(image_path)
    
    predictions = []
    for _ in range(n_iterations):
        pred = model(img_array, training=True)[0][0].numpy()  # Keep dropout active
        predictions.append(pred)
    
    mean_pred = np.mean(predictions)
    std_pred = np.std(predictions)
    
    return {
        'mean_probability': mean_pred,
        'uncertainty': std_pred,
        'predictions': predictions
    }