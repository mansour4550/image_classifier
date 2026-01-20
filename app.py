from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
import tensorflow as tf
from PIL import Image
import numpy as np
import os

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_UPLOAD_SIZE', 5242880))
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load MobileNetV2 model (downloads on first run)
print("Loading MobileNetV2 model...")
model = tf.keras.applications.MobileNetV2(weights='imagenet')
print("Model loaded successfully!")

def preprocess_image(image_path):
    """Preprocess image for MobileNetV2"""
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))
    image_array = np.array(image)
    # MobileNetV2 preprocessing
    image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)
    image_tensor = tf.expand_dims(image_array, axis=0)
    return image_tensor

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Save uploaded file
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)
    
    try:
        # Preprocess and predict
        processed_image = preprocess_image(filepath)
        predictions = model.predict(processed_image)
        decoded = tf.keras.applications.mobilenet_v2.decode_predictions(
            predictions, top=5
        )[0]
        
        # Format results
        results = [
            {
                'class': label.replace('_', ' ').title(),
                'confidence': f'{float(score) * 100:.2f}%'
            } 
            for (_, label, score) in decoded
        ]
        
        return jsonify({
            'success': True,
            'predictions': results,
            'filename': file.filename
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
    finally:
        # Cleanup uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model': 'MobileNetV2'})

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    debug_mode = os.getenv('FLASK_ENV') == 'development'
    app.run(host='0.0.0.0', port=port, debug=debug_mode)
