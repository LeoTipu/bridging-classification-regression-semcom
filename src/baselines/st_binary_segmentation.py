import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplot2tikz import save as tikz_save
# Configuration
IMG_H, IMG_W = 256, 512
BATCH_SIZE = 4
EPOCHS = 120

IGNORE_LABEL = 255

TRAIN_SNR_DB = 0.0
EVAL_SNRS = [5.0, 0.0, -5.0]
EVAL_SEEDS = [101, 102, 103, 104, 105]
tf.random.set_seed(42)
np.random.seed(42)

# Dataset paths
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
from paths import load_paths

_paths = load_paths()
PATH_TRAIN_IMG = _paths["train_img"]
PATH_VAL_IMG   = _paths["val_img"]

PATH_TRAIN_LBL = _paths["train_seg"]
PATH_VAL_LBL   = _paths["val_seg"]

RGB_SUFFIX = "_leftImg8bit.png"
LBL_SUFFIX = "_gtFine_labelIds.png"

# Label mapping
LABEL_MAP = {7: 1, 8: 2, 11: 3, 26: 4}

def remap_labels(lbl):
    out = tf.zeros_like(lbl, tf.int32)
    out = tf.where(lbl == IGNORE_LABEL, IGNORE_LABEL, out)

    for k, v in LABEL_MAP.items():
        out = tf.where(lbl == k, v, out)

    return out

# Building target
def building_binary_mask(seg):
    building = tf.cast(seg == 3, tf.int32)
    building = tf.where(seg == IGNORE_LABEL, IGNORE_LABEL, building)
    return building

# Dataset
def collect_pairs(img_root, lbl_root):
    pairs = []

    for city in sorted(os.listdir(img_root)):
        img_dir = os.path.join(img_root, city)
        lbl_dir = os.path.join(lbl_root, city)

        if not os.path.isdir(img_dir):
            continue

        for f in os.listdir(img_dir):
            if f.endswith(RGB_SUFFIX):
                img = os.path.join(img_dir, f)
                lbl = os.path.join(lbl_dir, f.replace(RGB_SUFFIX, LBL_SUFFIX))

                if os.path.exists(lbl):
                    pairs.append((img, lbl))

    return pairs


def load_sample(img_p, lbl_p):
    img = tf.image.resize(
        tf.image.decode_png(tf.io.read_file(img_p), 3),
        (IMG_H, IMG_W)
    )
    img = tf.cast(img, tf.float32) / 255.0

    lbl = tf.image.resize(
        tf.image.decode_png(tf.io.read_file(lbl_p), 1),
        (IMG_H, IMG_W),
        method="nearest"
    )

    lbl = tf.squeeze(tf.cast(lbl, tf.int32), -1)

    seg = remap_labels(lbl)
    building = building_binary_mask(seg)

    return img, building


def make_dataset(pairs, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices(pairs)

    if shuffle:
        ds = ds.shuffle(len(pairs), reshuffle_each_iteration=True)

    ds = ds.map(
        lambda p: load_sample(p[0], p[1]),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_pairs = collect_pairs(PATH_TRAIN_IMG, PATH_TRAIN_LBL)
val_pairs = collect_pairs(PATH_VAL_IMG, PATH_VAL_LBL)

train_ds = make_dataset(train_pairs, shuffle=True)
val_ds   = make_dataset(val_pairs, shuffle=False)
# Channel model
class PowerNormalization(tf.keras.layers.Layer):
    def call(self, x):
        p = tf.reduce_mean(tf.square(x), axis=1, keepdims=True)
        return x / tf.sqrt(p + 1e-8)


class AWGN(tf.keras.layers.Layer):
    def call(self, x, snr_db):
        snr = tf.pow(10.0, snr_db / 10.0)
        std = tf.sqrt(1.0 / snr)
        std = tf.reshape(std, (-1, 1))
        noise = tf.random.normal(tf.shape(x), stddev=std)
        return x + noise
# Residual block
def residual_block(x, filters, stride=1):
    shortcut = x

    x = tf.keras.layers.Conv2D(filters, 3, strides=stride, padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Conv2D(filters, 3, padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)

    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = tf.keras.layers.Conv2D(filters, 1, strides=stride, padding="same")(shortcut)
        shortcut = tf.keras.layers.BatchNormalization()(shortcut)

    x = tf.keras.layers.Add()([x, shortcut])
    x = tf.keras.layers.ReLU()(x)

    return x

# Model definition
rgb_input = tf.keras.Input((IMG_H, IMG_W, 3))
snr_input = tf.keras.Input(())

# Encoder
x = tf.keras.layers.Conv2D(60, 3, strides=2, padding="same")(rgb_input)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.ReLU()(x)

x = residual_block(x, 51)               # Block 1

x = residual_block(x, 50, stride=2)     # Block 2
x = residual_block(x, 50)               # Block 3

x = residual_block(x, 47, stride=2)     # Block 4
x = residual_block(x, 47)               # Block 5

x = residual_block(x, 41, stride=2)     # Block 6
x = residual_block(x, 41)               # Block 7

x = residual_block(x, 32, stride=2)     # Block 8
x = residual_block(x, 32)               # Block 9
# Semantic bottleneck.


x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dense(100)(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.ReLU()(x)

x = tf.keras.layers.Dense(128, activation="relu")(x)


# Channel
x = PowerNormalization()(x)
x = AWGN()(x, snr_input)

# Decoder
x = tf.keras.layers.Dense((IMG_H // 8) * (IMG_W // 8) * 64, activation="relu")(x)
x = tf.keras.layers.Reshape((IMG_H // 8, IMG_W // 8, 64))(x)

x = tf.keras.layers.Conv2DTranspose(64, 3, 2, "same", activation="relu")(x)
x = tf.keras.layers.Conv2DTranspose(32, 3, 2, "same", activation="relu")(x)
x = tf.keras.layers.Conv2DTranspose(16, 3, 2, "same", activation="relu")(x)

logits = tf.keras.layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x)

model = tf.keras.Model([rgb_input, snr_input], logits)
optimizer = tf.keras.optimizers.Adam(1e-4)

# Loss function
def building_loss(y_true, y_pred):
    y_pred = tf.squeeze(y_pred, -1)

    mask = tf.cast(y_true != IGNORE_LABEL, tf.float32)
    y_true = tf.cast(y_true, tf.float32)

    bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
    bce = tf.reshape(bce, tf.shape(mask))

    return tf.reduce_sum(bce * mask) / (tf.reduce_sum(mask) + 1e-6)

# Evaluation metrics
def pixel_accuracy(y_true, y_pred):
    mask = y_true != IGNORE_LABEL
    correct = tf.cast((y_true == y_pred) & mask, tf.float32)
    return tf.reduce_sum(correct) / tf.reduce_sum(tf.cast(mask, tf.float32))


def building_iou(y_true, y_pred):
    mask = y_true != IGNORE_LABEL

    y_true = tf.boolean_mask(y_true, mask)
    y_pred = tf.boolean_mask(y_pred, mask)

    inter = tf.reduce_sum(tf.cast((y_true == 1) & (y_pred == 1), tf.float32))
    union = tf.reduce_sum(tf.cast((y_true == 1) | (y_pred == 1), tf.float32)) + 1e-8

    return inter / union

# Training step
@tf.function
def train_step(x, y):
    snr = tf.fill([tf.shape(x)[0]], TRAIN_SNR_DB)

    with tf.GradientTape() as tape:
        pred = model([x, snr], training=True)
        loss = building_loss(y, pred)

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    pred_bin = tf.cast(pred[..., 0] > 0.5, tf.int32)
    return pred_bin

# Evaluation
def evaluate(ds, snr_db):
    accs = []
    ious = []

    for x, y in ds:
        snr = tf.fill([tf.shape(x)[0]], snr_db)
        pred = model([x, snr], training=False)
        pred_bin = tf.cast(pred[..., 0] > 0.5, tf.int32)

        accs.append(pixel_accuracy(tf.cast(y, tf.int32), pred_bin))
        ious.append(building_iou(tf.cast(y, tf.int32), pred_bin))

    return tf.reduce_mean(accs), tf.reduce_mean(ious)

# Learning rate schedule.
def get_lr(epoch):
    if epoch <= 90:
        return 1e-4
    elif epoch <= 110:
        return 1e-5
    else:
        return 1e-6
# Training
history = {
    "train_acc": [],
    "val_acc": [],
    "train_iou": [],
    "val_iou": []
}

for epoch in range(1, EPOCHS + 1):
    current_lr = get_lr(epoch)
    optimizer.learning_rate.assign(current_lr)
    acc_list = []
    iou_list = []

    for x, y in train_ds:
        pred = train_step(x, y)

        acc_list.append(pixel_accuracy(tf.cast(y, tf.int32), pred))
        iou_list.append(building_iou(tf.cast(y, tf.int32), pred))

    train_acc = tf.reduce_mean(acc_list)
    train_iou = tf.reduce_mean(iou_list)

    val_acc, val_iou = evaluate(val_ds, 0.0)

    history["train_acc"].append(train_acc.numpy())
    history["val_acc"].append(val_acc.numpy())
    history["train_iou"].append(train_iou.numpy())
    history["val_iou"].append(val_iou.numpy())

    print(
        f"Epoch {epoch:02d} | "
        f"Acc {train_acc:.4f}/{val_acc:.4f} | "
        f"IoU {train_iou:.4f}/{val_iou:.4f}"
    )

# Final evaluation
print("\n=== Final Evaluation at Different SNRs  ===")

final_results = {
    "snr": [],
    "pixel_acc": [],
    "iou": []
}

for snr_test in EVAL_SNRS:
    results = []

    for seed in EVAL_SEEDS:
        tf.keras.utils.set_random_seed(seed)
        acc, iou = evaluate(val_ds, snr_test)

        results.append([
            float(acc.numpy()),
            float(iou.numpy())
        ])

    results = np.array(results)
    mean_result = results.mean(axis=0)

    final_results["snr"].append(snr_test)
    final_results["pixel_acc"].append(mean_result[0])
    final_results["iou"].append(mean_result[1])

    print(
        f"SNR = {snr_test:+.1f} dB | "
        f"Acc = {mean_result[0]:.4f} | "
        f"IoU = {mean_result[1]:.4f}"
    )

# Results
out_dir = "results_tikz_build"
os.makedirs(out_dir, exist_ok=True)

epochs_range = range(1, EPOCHS + 1)

def plot_metric(train_key, val_key, title, ylabel, name):
    plt.figure()

    plt.plot(epochs_range, history[train_key], label="Train")
    plt.plot(epochs_range, history[val_key], label="Validation")

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)

    tikz_save(os.path.join(out_dir, f"{name}.tikz"))
    plt.close()


def plot_final_snr_metric(x, y, title, ylabel, name):
    plt.figure()

    plt.plot(x, y, marker="o")
    plt.title(title)
    plt.xlabel("SNR (dB)")
    plt.ylabel(ylabel)
    plt.grid(True)

    tikz_save(os.path.join(out_dir, f"{name}.tikz"))
    plt.close()


plot_metric(
    "train_acc",
    "val_acc",
    "Building Pixel Accuracy",
    "Accuracy",
    "building_acc"
)

plot_metric(
    "train_iou",
    "val_iou",
    "Building IoU",
    "IoU",
    "building_iou"
)

plot_final_snr_metric(
    final_results["snr"],
    final_results["pixel_acc"],
    "Final Averaged Building Pixel Accuracy vs SNR",
    "Pixel Accuracy",
    "final_build_acc_vs_snr"
)

plot_final_snr_metric(
    final_results["snr"],
    final_results["iou"],
    "Final Averaged Building IoU vs SNR",
    "IoU",
    "final_build_iou_vs_snr"
)
