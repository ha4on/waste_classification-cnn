"""
app.py  –  Waste Classification Demo Server

사용법:
    pip install flask tensorflow pillow numpy
    python3 app.py

    브라우저에서 http://localhost:3000 접속
"""

import os
import io
import base64
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import tensorflow as tf

app = Flask(__name__, static_folder='static')

# ── 설정 ──────────────────────────────────────────────────────
# preprocess 종류:
#   normalize    → 0~1 (baseline, v1)
#   efficientnet → 0~255 그대로 (v2, v3, v3_ls)
#   resnet       → resnet50.preprocess_input (-1~1)

MODELS_CONFIG = {
    'baseline': {
        'name':       'Baseline CNN',
        'path':       'checkpoints/baseline/baseline_model.keras',
        'desc':       'Conv 3블록, No Augmentation',
        'color':      '#6B7280',
        'size':       128,
        'preprocess': 'normalize',
    },
    'v1': {
        'name':       'Improved v1',
        'path':       'checkpoints/improved_v1/best_model.keras',
        'desc':       'Conv 4블록, GAP, Augmentation',
        'color':      '#3B82F6',
        'size':       128,
        'preprocess': 'normalize',
    },
    'v2': {
        'name':       'Improved v2',
        'path':       'checkpoints/improved_v2/best_model.keras',
        'desc':       'EfficientNetB0, Fine-tuning',
        'color':      '#10B981',
        'size':       224,
        'preprocess': 'efficientnet',
    },
    'v3': {
        'name':       'Improved v3',
        'path':       'checkpoints/improved_v3/best_model.keras',
        'desc':       'EfficientNetB0 + Strong Aug',
        'color':      '#F59E0B',
        'size':       224,
        'preprocess': 'efficientnet',
    },
    'v3_ls': {
        'name':       'Improved v3 + Label Smoothing',
        'path':       'checkpoints/improved_v3_ls/best_model.keras',
        'desc':       'EfficientNetB0 + Strong Aug + Label Smoothing',
        'color':      '#8B5CF6',
        'size':       224,
        'preprocess': 'efficientnet',
    },
    'resnet50': {
        'name':       'ResNet50',
        'path':       'checkpoints/resnet50/best_model.keras',
        'desc':       'ResNet50, Fine-tuning',
        'color':      '#EF4444',
        'size':       224,
        'preprocess': 'resnet',
    },
}

CLASS_NAMES = [
    'aerosol_cans', 'aluminum_food_cans', 'aluminum_soda_cans',
    'cardboard_boxes', 'cardboard_packaging', 'clothing', 'coffee_grounds',
    'disposable_plastic_cutlery', 'eggshells', 'food_waste',
    'glass_beverage_bottles', 'glass_cosmetic_containers', 'glass_food_jars',
    'magazines', 'newspaper', 'office_paper', 'paper_cups',
    'plastic_cup_lids', 'plastic_detergent_bottles', 'plastic_food_containers',
    'plastic_shopping_bags', 'plastic_soda_bottles', 'plastic_straws',
    'plastic_trash_bags', 'plastic_water_bottles', 'shoes',
    'steel_food_cans', 'styrofoam_cups', 'styrofoam_food_containers', 'tea_bags'
]

# ── 모델 로드 ─────────────────────────────────────────────────
loaded_models = {}

def load_models():
    for key, cfg in MODELS_CONFIG.items():
        path = cfg['path']
        if os.path.exists(path):
            try:
                loaded_models[key] = tf.keras.models.load_model(path)
                print(f"[✓] {cfg['name']} loaded")
            except Exception as e:
                print(f"[✗] {cfg['name']} failed: {e}")
        else:
            print(f"[–] {cfg['name']} not found: {path}")


# ── 이미지 전처리 ─────────────────────────────────────────────

def preprocess_image(pil_image, model_key):
    cfg  = MODELS_CONFIG[model_key]
    size = cfg['size']
    mode = cfg['preprocess']

    img = pil_image.convert('RGB').resize((size, size))
    arr = np.array(img).astype('float32')

    if mode == 'normalize':
        arr = arr / 255.0
    elif mode == 'efficientnet':
        pass  # 0~255 그대로
    elif mode == 'resnet':
        arr = tf.keras.applications.resnet50.preprocess_input(arr)

    return np.expand_dims(arr, axis=0)


# ── API 라우트 ────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/api/models')
def get_models():
    result = {}
    for key, cfg in MODELS_CONFIG.items():
        result[key] = {
            'name':      cfg['name'],
            'desc':      cfg['desc'],
            'color':     cfg['color'],
            'available': key in loaded_models,
        }
    return jsonify(result)


@app.route('/api/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file      = request.files['image']
    pil_image = Image.open(io.BytesIO(file.read()))

    buf = io.BytesIO()
    pil_image.convert('RGB').resize((300, 300)).save(buf, format='JPEG')
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    results = {}
    for key, model in loaded_models.items():
        inp      = preprocess_image(pil_image, key)
        probs    = model.predict(inp, verbose=0)[0]
        top5_idx = probs.argsort()[-5:][::-1]
        results[key] = {
            'top5': [
                {
                    'class': CLASS_NAMES[i].replace('_', ' '),
                    'prob':  float(f'{probs[i]:.4f}'),
                }
                for i in top5_idx
            ],
            'predicted':  CLASS_NAMES[top5_idx[0]].replace('_', ' '),
            'confidence': float(f'{probs[top5_idx[0]]:.4f}'),
        }

    return jsonify({'image': img_b64, 'results': results})


if __name__ == '__main__':
    print("Loading models...")
    load_models()
    print(f"\nLoaded {len(loaded_models)}/{len(MODELS_CONFIG)} models")
    print("Starting server at http://localhost:3000\n")
    app.run(host='0.0.0.0', port=3000, debug=False)