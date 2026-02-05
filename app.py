import os
import sys

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import tensorflow as tf
import cv2
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

# ================= CONFIG =================
IMG_SIZE = 224
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}

# Get base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Configure paths
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "skin_cancer_model_final.keras")
THRESHOLD_PATH = os.path.join(BASE_DIR, "..", "model", "best_threshold.npy")

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "templates"), exist_ok=True)

# ================= LOAD MODEL =================
print("\n" + "="*60)
print("SKIN CANCER DETECTION - INITIALIZING")
print("="*60)
print(f"Python version: {sys.version.split()[0]}")
print(f"TensorFlow version: {tf.__version__}")
print(f"Base directory: {BASE_DIR}")
print("="*60)

print("\nLoading model...")
print(f"Model path: {MODEL_PATH}")
print(f"Threshold path: {THRESHOLD_PATH}")

model = None
THRESHOLD = 0.5

try:
    if not os.path.exists(MODEL_PATH):
        print(f"❌ ERROR: Model file not found at: {MODEL_PATH}")
        print("\nPlease ensure:")
        print("  1. The model file 'skin_cancer_model_final.keras' exists")
        print("  2. It is located in the 'model' folder")
        print("  3. The folder structure is correct:")
        print("     project/")
        print("     ├── model/")
        print("     │   └── skin_cancer_model_final.keras")
        print("     └── app/")
        print("         └── app.py")
    else:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("\nTroubleshooting:")
    print("  - Check if the file exists")
    print("  - Verify file permissions")
    print("  - Ensure TensorFlow is installed correctly")

try:
    if not os.path.exists(THRESHOLD_PATH):
        print(f"⚠️  Threshold file not found at: {THRESHOLD_PATH}")
        print(f"   Using default threshold: {THRESHOLD}")
    else:
        THRESHOLD = float(np.load(THRESHOLD_PATH))
        print(f"✅ Threshold loaded: {THRESHOLD:.4f} ({THRESHOLD*100:.2f}%)")
except Exception as e:
    print(f"⚠️  Error loading threshold: {e}")
    print(f"   Using default threshold: {THRESHOLD}")

# ================= CLASS NAMES =================
CLASS_NAMES = ["benign", "melanoma"]

# ================= FLASK APP =================
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max

# ================= HELPER FUNCTIONS =================
def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    """Preprocess image for model prediction"""
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image at {image_path}")
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to model input size
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
        # Normalize to [0, 1]
        img = img.astype("float32") / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        return img
    except Exception as e:
        raise ValueError(f"Error preprocessing image: {str(e)}")

def get_prediction_details(probability, threshold):
    """Generate prediction details based on probability and threshold"""
    melanoma_conf = round(probability * 100, 2)
    benign_conf = round((1 - probability) * 100, 2)
    
    # Determine risk level and styling
    if probability >= threshold:
        prediction = "High Risk (Melanoma Detected)"
        color = "#e74c3c"  # Red
        risk_level = "high"
        recommendation = "⚠️ URGENT: Please consult a dermatologist immediately for professional evaluation."
        icon = "⚠️"
    elif probability >= 0.3:
        prediction = "Moderate Risk (Uncertain)"
        color = "#f39c12"  # Orange
        risk_level = "moderate"
        recommendation = "⚡ RECOMMENDED: Schedule an appointment with a dermatologist for examination."
        icon = "⚡"
    else:
        prediction = "Low Risk (Likely Benign)"
        color = "#27ae60"  # Green
        risk_level = "low"
        recommendation = "✓ Continue regular skin monitoring. Consult a doctor if you notice changes."
        icon = "✓"
    
    return {
        'prediction': prediction,
        'melanoma_conf': melanoma_conf,
        'benign_conf': benign_conf,
        'color': color,
        'risk_level': risk_level,
        'recommendation': recommendation,
        'icon': icon,
        'threshold': round(threshold * 100, 2)
    }

# ================= ROUTES =================
@app.route("/", methods=["GET"])
def index():
    """Main page"""
    try:
        return render_template("index.html")
    except Exception as e:
        return f"""
        <html>
        <body style="font-family: Arial; padding: 50px;">
            <h1 style="color: red;">Template Error</h1>
            <p>Could not find index.html template.</p>
            <p>Error: {str(e)}</p>
            <hr>
            <h3>To fix this:</h3>
            <ol>
                <li>Create a folder called 'templates' in the same directory as app.py</li>
                <li>Place index.html inside the templates folder</li>
                <li>Restart the server</li>
            </ol>
            <p><strong>Expected structure:</strong></p>
            <pre>
app/
├── app.py
└── templates/
    └── index.html
            </pre>
        </body>
        </html>
        """, 500

@app.route("/predict", methods=["POST"])
def predict():
    """Handle image upload and prediction"""
    
    # Check if model is loaded
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please check server logs and restart.'
        }), 500
    
    # Check if file was uploaded
    if 'file' not in request.files:
        return jsonify({
            'error': 'No file uploaded. Please select an image.'
        }), 400
    
    file = request.files['file']
    
    # Check if file was selected
    if file.filename == '':
        return jsonify({
            'error': 'No file selected. Please choose an image.'
        }), 400
    
    # Check if file type is allowed
    if not allowed_file(file.filename):
        return jsonify({
            'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'
        }), 400
    
    try:
        # Secure the filename and save
        filename = secure_filename(file.filename)
        
        # Add timestamp to prevent overwrites
        import time
        timestamp = str(int(time.time()))
        name, ext = os.path.splitext(filename)
        filename = f"{name}_{timestamp}{ext}"
        
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)
        
        print(f"\n📸 Processing image: {filename}")
        
        # Preprocess image
        img_array = preprocess_image(filepath)
        
        # Make prediction
        raw_prob = model.predict(img_array, verbose=0)[0][0]
        melanoma_prob = float(raw_prob)
        
        print(f"🔍 Prediction: {melanoma_prob*100:.2f}% melanoma")
        print(f"📊 Threshold: {THRESHOLD*100:.2f}%")
        
        # Get prediction details
        details = get_prediction_details(melanoma_prob, THRESHOLD)
        
        # Add image path
        details['image_path'] = f"/static/uploads/{filename}"
        
        print(f"✅ Result: {details['prediction']}")
        print(f"{'='*60}\n")
        
        return jsonify(details)
    
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': f'Error processing image: {str(e)}'
        }), 500

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if model is not None else 'unhealthy',
        'model_loaded': model is not None,
        'threshold': float(THRESHOLD),
        'tensorflow_version': tf.__version__
    })

@app.route("/test", methods=["GET"])
def test():
    """Test page to verify server is running"""
    return """
    <html>
    <head>
        <title>Server Test</title>
        <style>
            body { font-family: Arial; padding: 50px; background: #f5f5f5; }
            .success { color: green; font-size: 24px; font-weight: bold; }
            .info { background: white; padding: 20px; border-radius: 10px; margin: 20px 0; }
        </style>
    </head>
    <body>
        <div class="success">✓ Flask Server is Running!</div>
        <div class="info">
            <h3>Server Information:</h3>
            <p><strong>Model loaded:</strong> {}</p>
            <p><strong>Threshold:</strong> {:.4f}</p>
            <p><strong>TensorFlow:</strong> {}</p>
        </div>
        <div class="info">
            <p>Go to <a href="/">Home Page</a> to use the app</p>
        </div>
    </body>
    </html>
    """.format(
        "✓ Yes" if model is not None else "✗ No",
        THRESHOLD,
        tf.__version__
    )

# ================= ERROR HANDLERS =================
@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({
        'error': 'File too large. Maximum size is 16MB.'
    }), 413

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    try:
        return render_template("index.html"), 404
    except:
        return "Page not found. Please check that index.html is in the templates folder.", 404

@app.errorhandler(500)
def internal_error(e):
    """Handle 500 errors"""
    return jsonify({
        'error': 'Internal server error. Check server logs for details.'
    }), 500

# ================= RUN =================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("STARTING FLASK WEB SERVER")
    print("="*60)
    
    if model is None:
        print("⚠️  WARNING: Model not loaded!")
        print("   The server will start, but predictions won't work.")
        print("   Please fix the model loading issue and restart.")
    else:
        print("✅ Model ready for predictions")
    
    print(f"\n📁 Upload folder: {UPLOAD_FOLDER}")
    print(f"🎯 Classification threshold: {THRESHOLD*100:.2f}%")
    print("="*60)
    print("\n🌐 Access the application at:")
    print("   → http://localhost:5000")
    print("   → http://127.0.0.1:5000")
    print("\n📊 Health check:")
    print("   → http://localhost:5000/health")
    print("\n🧪 Server test:")
    print("   → http://localhost:5000/test")
    print("\n" + "="*60)
    print("Press Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)