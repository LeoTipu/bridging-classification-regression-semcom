import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplot2tikz import save as tikz_save

# Configuration
MAX_DISP = 126.00391

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
from paths import load_paths

_paths = load_paths()
PATH_TRAIN_IMG = _paths["train_img"]
PATH_VAL_IMG   = _paths["val_img"]

PATH_TRAIN_LBL = _paths["train_depth"]
PATH_VAL_LBL   = _paths["val_depth"]

IMG_H, IMG_W = 256, 512
BATCH_SIZE = 4
EPOCHS = 120

TRAIN_SNR_DB = 0.0
EVAL_SNRS = [5.0, 0.0, -5.0]
EVAL_SEEDS = [101, 102, 103, 104, 105]
tf.random.set_seed(42)
np.random.seed(42)

# Dataset
def load_depth_sample(img_p, lbl_p):
    img = tf.io.read_file(img_p)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, (IMG_H, IMG_W))
    img = tf.cast(img, tf.float32) / 255.0

    disp = tf.io.read_file(lbl_p)
    disp = tf.image.decode_png(disp, channels=1, dtype=tf.uint16)
    disp = tf.cast(disp, tf.float32)

    disp = disp / 256.0
    disp = disp / MAX_DISP
    disp = tf.image.resize(disp, (IMG_H, IMG_W), method="nearest")

    mask = tf.cast(disp > 0.0, tf.float32)

    return img, disp, mask


def collect_pairs(img_root, lbl_root):
    pairs = []

    for city in sorted(os.listdir(img_root)):
        img_dir = os.path.join(img_root, city)
        lbl_dir = os.path.join(lbl_root, city)

        if not os.path.isdir(img_dir):
            continue

        for f in os.listdir(img_dir):
            if f.endswith("_leftImg8bit.png"):
                img_p = os.path.join(img_dir, f)
                lbl_p = os.path.join(
                    lbl_dir,
                    f.replace("_leftImg8bit.png", "_disparity.png")
                )

                if os.path.exists(lbl_p):
                    pairs.append((img_p, lbl_p))

    return pairs


def make_depth_dataset(pairs, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices(pairs)

    if shuffle:
        ds = ds.shuffle(len(pairs), reshuffle_each_iteration=True)

    ds = ds.map(
        lambda p: load_depth_sample(p[0], p[1]),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_pairs = collect_pairs(PATH_TRAIN_IMG, PATH_TRAIN_LBL)
val_pairs = collect_pairs(PATH_VAL_IMG, PATH_VAL_LBL)

train_ds = make_depth_dataset(train_pairs, shuffle=True)
val_ds   = make_depth_dataset(val_pairs, shuffle=False)

# Channel model LAYERS
class PowerNormalization(tf.keras.layers.Layer):
    def call(self, x):
        power = tf.reduce_mean(tf.square(x), axis=1, keepdims=True)
        return x / tf.sqrt(power + 1e-8)


class AWGN(tf.keras.layers.Layer):
    def call(self, x, snr_db):
        snr = tf.pow(10.0, snr_db / 10.0)
        std = tf.sqrt(1.0 / snr)
        std = tf.reshape(std, (-1, 1))
        noise = tf.random.normal(tf.shape(x), stddev=std)
        return x + noise

# Model definition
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

disp_pred = tf.keras.layers.Conv2D(
    1,
    3,
    padding="same",
    activation="relu"
)(x)

model = tf.keras.Model([rgb_input, snr_input], disp_pred)
optimizer = tf.keras.optimizers.Adam(1e-4)

# Loss function & METRICS
def masked_mse(y_true, y_pred, mask):
    mse = tf.square(y_true - y_pred)
    return tf.reduce_sum(mse * mask) / (tf.reduce_sum(mask) + 1e-6)


def delta1_accuracy(y_true, y_pred, mask):
    eps = 1e-6

    y_true = tf.boolean_mask(y_true, mask > 0)
    y_pred = tf.boolean_mask(y_pred, mask > 0)

    ratio = tf.maximum(
        y_true / (y_pred + eps),
        y_pred / (y_true + eps)
    )

    return tf.reduce_mean(tf.cast(ratio < 1.25, tf.float32))


def evaluate(ds, snr):
    losses, d1s = [], []

    for x, y, mask in ds:
        s = tf.fill([tf.shape(x)[0]], snr)
        pred = model([x, s], training=False)

        losses.append(masked_mse(y, pred, mask))
        d1s.append(delta1_accuracy(y, pred, mask))

    return tf.reduce_mean(losses), tf.reduce_mean(d1s)

# Training step
@tf.function
def train_step(x, y, mask):
    snr = tf.fill([tf.shape(x)[0]], TRAIN_SNR_DB)

    with tf.GradientTape() as tape:
        pred = model([x, snr], training=True)
        loss = masked_mse(y, pred, mask)

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    return pred

# Learning rate schedule.
def get_lr(epoch):
    if epoch <= 90:
        return 1e-4
    elif epoch <= 110:
        return 1e-5
    else:
        return 1e-6

history = {
    "train_mse": [],
    "val_mse": [],
    "train_d1": [],
    "val_d1": []
}

for epoch in range(1, EPOCHS + 1):
    current_lr = get_lr(epoch)
    optimizer.learning_rate.assign(current_lr)
    train_mse, train_d1 = [], []

    for x, y, mask in train_ds:
        pred = train_step(x, y, mask)
        train_mse.append(masked_mse(y, pred, mask))
        train_d1.append(delta1_accuracy(y, pred, mask))

    tr_mse = tf.reduce_mean(train_mse)
    tr_d1 = tf.reduce_mean(train_d1)

    val_mse, val_d1 = evaluate(val_ds, 0.0)

    history["train_mse"].append(tr_mse.numpy())
    history["val_mse"].append(val_mse.numpy())
    history["train_d1"].append(tr_d1.numpy())
    history["val_d1"].append(val_d1.numpy())

    print(
        f"Epoch {epoch:02d} | "
        f"MSE {tr_mse:.4f}/{val_mse:.4f} | "
        f"δ1 {tr_d1:.4f}/{val_d1:.4f}"
    )
# Final evaluation
print("\n=== Final Evaluation at Different SNRs ===")

final_results = {
    "snr": [],
    "delta1": [],
    "mse": []
}

for snr_test in EVAL_SNRS:
    results = []

    for seed in EVAL_SEEDS:
        tf.keras.utils.set_random_seed(seed)
        mse, d1 = evaluate(val_ds, snr_test)

        results.append([
            float(d1.numpy()),
            float(mse.numpy())
        ])

    results = np.array(results)
    mean_result = results.mean(axis=0)

    final_results["snr"].append(snr_test)
    final_results["delta1"].append(mean_result[0])
    final_results["mse"].append(mean_result[1])

    print(
        f"SNR = {snr_test:+.1f} dB | "
        f"δ1 = {mean_result[0]:.4f} | "
        f"MSE = {mean_result[1]:.5f}"
    )
# Results
out_dir = "results_tikz_depth"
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


plot_metric("train_d1", "val_d1", "Depth δ1", "δ1", "depth_delta1")
plot_metric("train_mse", "val_mse", "Depth MSE", "MSE", "depth_mse")

plot_final_snr_metric(
    final_results["snr"],
    final_results["delta1"],
    "Final Averaged Depth δ1 vs SNR",
    "δ1",
    "final_delta1_vs_snr"
)

plot_final_snr_metric(
    final_results["snr"],
    final_results["mse"],
    "Final Averaged Depth MSE vs SNR",
    "MSE",
    "final_mse_vs_snr"
)
