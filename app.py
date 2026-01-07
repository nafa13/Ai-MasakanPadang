from flask import Flask, render_template, request, url_for
import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array
import os

app = Flask(__name__)

# --- KONFIGURASI ---
MODEL_PATH = 'model_masakan_padang.h5'
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
IMG_SIZE = (224, 224)
CLASS_NAMES = ['ayam_pop', 'daging_rendang', 'dendeng_batokok', 'gulai_tambusu', 'gulai_tunjang']

# Pastikan folder upload ada
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- FUNGSI LOAD MODEL (Solusi Error batch_shape) ---
def create_model():
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False
    
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES))(x)
    
    model = tf.keras.Model(inputs, outputs)
    return model

# Load model sekali saja saat aplikasi start agar cepat
print("Sedang memuat model...")
global_model = create_model()
try:
    global_model.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
    print("Model berhasil dimuat!")
except Exception as e:
    print(f"Error load weights: {e}")

def predict_process(image_path):
    try:
        img = load_img(image_path, target_size=IMG_SIZE)
        img_array = img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)

        predictions = global_model.predict(img_array)
        score = tf.nn.softmax(predictions[0])
        
        class_idx = np.argmax(score)
        label = CLASS_NAMES[class_idx].replace('_', ' ').title() # Rapikan teks
        confidence = round(100 * np.max(score), 2)
        
        return label, confidence
    except Exception as e:
        return "Error", 0

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    img_url = None
    
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', msg="Tidak ada file")
        
        file = request.files['file']
        
        if file.filename == '':
            return render_template('index.html', msg="Tidak ada file yang dipilih")

        if file:
            # Simpan file ke folder static/uploads
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            # Prediksi
            prediction, confidence = predict_process(filepath)
            
            # Buat URL untuk ditampilkan di HTML
            img_url = url_for('static', filename=f'uploads/{file.filename}')

    return render_template('index.html', prediction=prediction, confidence=confidence, img_url=img_url)

if __name__ == '__main__':
    app.run(debug=True)