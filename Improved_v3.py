"""
improved_v3.py  –  Improved CNN v3 (EfficientNetB0 + 강한 Augmentation)

v2 대비 변경사항:
  - Augmentation 강화 (RandomRotation, RandomZoom, RandomTranslation 추가)
  - Keras 내장 augmentation 레이어 사용 (모델 내부에 포함)
  - unfreeze 레이어 수 확대 (30 → 50)

사용법:
    python improved_v3.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ══════════════════════════════════════════════════════════════
# 0. 설정
# ══════════════════════════════════════════════════════════════

IMAGE_SIZE  = 224
BATCH_SIZE  = 32
EPOCHS_HEAD = 10
EPOCHS_FINE = 30
LR_HEAD     = 1e-3
LR_FINE     = 5e-5  # v2보다 더 낮은 LR
SEED        = 42

current_dir = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT   = os.path.abspath(os.path.join(current_dir, "../data/Waste/images/images"))
SAVE_DIR    = os.path.join(current_dir, "checkpoints/improved_v3")
os.makedirs(SAVE_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# 1. 데이터 로드
# ══════════════════════════════════════════════════════════════

def load_paths_and_labels(data_root):
    class_names = sorted([
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d))
    ])
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
    paths, labels = [], []
    valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

    for cls_name in class_names:
        cls_path = os.path.join(data_root, cls_name)
        for sub in os.listdir(cls_path):
            sub_path = os.path.join(cls_path, sub)
            if not os.path.isdir(sub_path):
                continue
            for fname in os.listdir(sub_path):
                if os.path.splitext(fname)[1].lower() in valid_ext:
                    paths.append(os.path.join(sub_path, fname))
                    labels.append(class_to_idx[cls_name])

    print(f"[Dataset] 클래스 수: {len(class_names)}")
    print(f"[Dataset] 전체 이미지: {len(paths)}")
    return paths, labels, class_names


def load_and_preprocess(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMAGE_SIZE, IMAGE_SIZE])
    img = tf.cast(img, tf.float32)   # EfficientNet은 0~255 입력
    return img, label


def make_dataset(paths, labels, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# ══════════════════════════════════════════════════════════════
# 2. 모델
# ══════════════════════════════════════════════════════════════

def build_augmentation_layer():
    """
    v2 대비 추가된 augmentation:
      - RandomRotation (±15도)
      - RandomZoom (±10%)
      - RandomTranslation (±10%)
    """
    return models.Sequential([
        layers.RandomFlip('horizontal_and_vertical'),
        layers.RandomRotation(0.1),           # ±36도
        layers.RandomZoom(0.1),               # ±10%
        layers.RandomTranslation(0.1, 0.1),   # ±10%
        layers.RandomBrightness(0.2),
        layers.RandomContrast(0.2),
    ], name='augmentation')


def build_model(num_classes):
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )
    base.trainable = False

    inp     = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x       = build_augmentation_layer()(inp, training=True)  # 학습 시에만 적용
    x       = base(x, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dense(512, activation='relu')(x)
    x       = layers.Dropout(0.5)(x)
    out     = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inp, out)
    return model, base


# ══════════════════════════════════════════════════════════════
# 3. 플롯 / 평가
# ══════════════════════════════════════════════════════════════

def plot_curves_two_phase(hist1, hist2, save_path, title=''):
    acc  = hist1.history['accuracy']     + hist2.history['accuracy']
    vacc = hist1.history['val_accuracy'] + hist2.history['val_accuracy']
    loss = hist1.history['loss']         + hist2.history['loss']
    vloss= hist1.history['val_loss']     + hist2.history['val_loss']
    ep   = range(1, len(acc) + 1)
    split= len(hist1.history['accuracy'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(ep, acc,  'b-o', ms=3, label='Train')
    ax1.plot(ep, vacc, 'r-o', ms=3, label='Val')
    ax1.axvline(split, color='gray', linestyle='--', label='Fine-tune start')
    ax1.set(xlabel='Epoch', ylabel='Accuracy', title='Accuracy Curve', ylim=(0,1))
    ax1.legend(); ax1.grid(alpha=0.4)

    ax2.plot(ep, loss,  'b-o', ms=3, label='Train')
    ax2.plot(ep, vloss, 'r-o', ms=3, label='Val')
    ax2.axvline(split, color='gray', linestyle='--', label='Fine-tune start')
    ax2.set(xlabel='Epoch', ylabel='Loss', title='Loss Curve')
    ax2.legend(); ax2.grid(alpha=0.4)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Saved] {save_path}")


def run_evaluation(model, test_ds, class_names, save_dir, title=''):
    all_preds, all_labels = [], []
    for imgs, labels in test_ds:
        preds = np.argmax(model.predict(imgs, verbose=0), axis=1)
        all_preds.extend(preds); all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds); all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean()
    print(f"\n{'='*55}\n  Test Accuracy : {acc*100:.2f}%\n{'='*55}\n")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(18, 16))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, xticks_rotation=90, cmap='Blues')
    ax.set_title(f'Confusion Matrix – {title}', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=150)
    plt.close()

    per_acc = cm.diagonal() / cm.sum(axis=1)
    sorted_idx = np.argsort(per_acc)
    colors = ['#d73027' if a < 0.5 else '#fc8d59' if a < 0.7
              else '#91bfdb' if a < 0.85 else '#4575b4'
              for a in per_acc[sorted_idx]]
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.barh([class_names[i] for i in sorted_idx], per_acc[sorted_idx], color=colors)
    ax.axvline(per_acc.mean(), color='black', linewidth=2, label=f'Mean {per_acc.mean():.2f}')
    ax.set(xlabel='Accuracy', title=f'Per-Class Accuracy – {title}', xlim=(0, 1.05))
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'per_class_accuracy.png'), dpi=150)
    plt.close()
    print(f"[Saved] confusion_matrix.png, per_class_accuracy.png")
    return acc


# ══════════════════════════════════════════════════════════════
# 4. MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    paths, labels, class_names = load_paths_and_labels(DATA_ROOT)
    num_classes = len(class_names)

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        paths, labels, test_size=0.30, random_state=SEED, stratify=labels)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=SEED, stratify=y_tmp)

    print(f"[Split] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    train_ds = make_dataset(X_train, y_train, shuffle=True)
    val_ds   = make_dataset(X_val,   y_val)
    test_ds  = make_dataset(X_test,  y_test)

    model, base = build_model(num_classes)
    model.summary()

    # ── Phase 1: Feature Extraction ──────────────────────────
    print("\n[Phase 1] Feature Extraction...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR_HEAD),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    cb_phase1 = [
        callbacks.ModelCheckpoint(
            os.path.join(SAVE_DIR, 'best_model.keras'),
            monitor='val_accuracy', save_best_only=True, verbose=1),
        callbacks.EarlyStopping(
            monitor='val_accuracy', patience=5,
            restore_best_weights=True, verbose=1),
    ]
    hist1 = model.fit(train_ds, epochs=EPOCHS_HEAD,
                      validation_data=val_ds, callbacks=cb_phase1)

    # ── Phase 2: Fine-tuning (상위 50개 레이어) ───────────────
    print("\n[Phase 2] Fine-tuning (top 50 layers unfrozen)...")
    base.trainable = True
    for layer in base.layers[:-50]:   # v2는 30, v3는 50
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR_FINE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    cb_phase2 = [
        callbacks.ModelCheckpoint(
            os.path.join(SAVE_DIR, 'best_model.keras'),
            monitor='val_accuracy', save_best_only=True, verbose=1),
        callbacks.EarlyStopping(
            monitor='val_accuracy', patience=10,
            restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.1,
            patience=5, min_lr=1e-8, verbose=1),
    ]
    hist2 = model.fit(train_ds, epochs=EPOCHS_FINE,
                      validation_data=val_ds, callbacks=cb_phase2)

    # ── 저장 및 평가 ──────────────────────────────────────────
    plot_curves_two_phase(hist1, hist2,
                          os.path.join(SAVE_DIR, 'learning_curves.png'),
                          title='Improved v3 (EfficientNetB0 + Strong Aug) – Learning Curves')
    run_evaluation(model, test_ds, class_names, SAVE_DIR,
                   title='Improved v3 (EfficientNetB0 + Strong Aug)')