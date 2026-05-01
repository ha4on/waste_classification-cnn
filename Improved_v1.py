"""
improved_v1.py  –  Improved CNN v1 (직접 구현 CNN 개선)

Baseline 대비 변경사항:
  - Conv 블록 3개 → 4개
  - Flatten → GlobalAveragePooling
  - Augmentation 추가
  - LR Scheduler (ReduceLROnPlateau) 추가
  - EarlyStopping 추가

사용법:
    python improved_v1.py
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

IMAGE_SIZE  = 128
BATCH_SIZE  = 32
EPOCHS      = 50
LR          = 1e-3
SEED        = 42

current_dir = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT   = os.path.abspath(os.path.join(current_dir, "../data/Waste/images/images"))
SAVE_DIR    = os.path.join(current_dir, "checkpoints/improved_v1")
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


def load_and_preprocess(path, label, augment=False):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMAGE_SIZE, IMAGE_SIZE])
    img = tf.cast(img, tf.float32) / 255.0
    if augment:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, 0.2)
        img = tf.image.random_contrast(img, 0.8, 1.2)
        img = tf.image.random_saturation(img, 0.8, 1.2)
        img = tf.clip_by_value(img, 0.0, 1.0)
    return img, label


def make_dataset(paths, labels, augment=False, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(lambda p, l: load_and_preprocess(p, l, augment),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# ══════════════════════════════════════════════════════════════
# 2. 모델
# ══════════════════════════════════════════════════════════════

def build_model(num_classes):
    """
    Baseline 대비:
      - Conv 블록 4개 (3→4)
      - GlobalAveragePooling (Flatten 대신)
      - FC 512 (256→512)
    """
    inp = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))

    # Block 1
    x = layers.Conv2D(32, (3,3), padding='same', use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    # Block 2
    x = layers.Conv2D(64, (3,3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    # Block 3
    x = layers.Conv2D(128, (3,3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    # Block 4 (new)
    x = layers.Conv2D(256, (3,3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    # Classifier
    x   = layers.GlobalAveragePooling2D()(x)   # Flatten 대신 GAP
    x   = layers.Dense(512, activation='relu')(x)
    x   = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ══════════════════════════════════════════════════════════════
# 3. 플롯 / 평가
# ══════════════════════════════════════════════════════════════

def plot_curves(history, save_path, title=''):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history.history['accuracy'],     'b-o', ms=3, label='Train')
    ax1.plot(history.history['val_accuracy'], 'r-o', ms=3, label='Val')
    ax1.set(xlabel='Epoch', ylabel='Accuracy', title='Accuracy Curve', ylim=(0,1))
    ax1.legend(); ax1.grid(alpha=0.4)
    ax2.plot(history.history['loss'],     'b-o', ms=3, label='Train')
    ax2.plot(history.history['val_loss'], 'r-o', ms=3, label='Val')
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

    train_ds = make_dataset(X_train, y_train, augment=True,  shuffle=True)
    val_ds   = make_dataset(X_val,   y_val,   augment=False, shuffle=False)
    test_ds  = make_dataset(X_test,  y_test,  augment=False, shuffle=False)

    model = build_model(num_classes)
    model.summary()

    cb_list = [
        callbacks.ModelCheckpoint(
            os.path.join(SAVE_DIR, 'best_model.keras'),
            monitor='val_accuracy', save_best_only=True, verbose=1),
        callbacks.EarlyStopping(
            monitor='val_accuracy', patience=15,
            restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.1,
            patience=8, min_lr=1e-6, verbose=1),
    ]

    print("\n[Train] 학습 시작...")
    history = model.fit(train_ds, epochs=EPOCHS, validation_data=val_ds, callbacks=cb_list)

    plot_curves(history, os.path.join(SAVE_DIR, 'learning_curves.png'),
                title='Improved v1 – Learning Curves')
    run_evaluation(model, test_ds, class_names, SAVE_DIR, title='Improved v1')