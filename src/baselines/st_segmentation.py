import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplot2tikz import save as tikz_save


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


# Configuration


IMG_H, IMG_W = 256, 512
BATCH_SIZE = 4
EPOCHS = 120

IGNORE_LABEL = 255
NUM_CLASSES = 5   # background + 4 classes

TRAIN_SNR_DB = 0.0
EVAL_SNRS = [5.0, 0.0, -5.0]

EVAL_SEEDS = [101, 102, 103, 104, 105]
tf.random.set_seed(42)
np.random.seed(42)


# Label mapping


LABEL_MAP = {
    7: 1,   # road
    8:  2,  # sidewalk
    11: 3,  # building
    26: 4   # car
}


def remap_labels(lbl):

    new_lbl = tf.zeros_like(lbl, dtype=tf.int32)

    new_lbl = tf.where(lbl == IGNORE_LABEL, IGNORE_LABEL, new_lbl)

    for old_id, new_id in LABEL_MAP.items():
        new_lbl = tf.where(lbl == old_id, new_id, new_lbl)

    return new_lbl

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
                img_p = os.path.join(img_dir, f)
                lbl_p = os.path.join(lbl_dir, f.replace(RGB_SUFFIX, LBL_SUFFIX))
                if os.path.exists(lbl_p):
                    pairs.append((img_p, lbl_p))
    return pairs


def load_sample(img_p, lbl_p):
    img = tf.io.read_file(img_p)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, (IMG_H, IMG_W))
    img = tf.cast(img, tf.float32) / 255.0

    lbl = tf.io.read_file(lbl_p)
    lbl = tf.image.decode_png(lbl, channels=1)
    lbl = tf.image.resize(lbl, (IMG_H, IMG_W), method="nearest")
    lbl = tf.squeeze(tf.cast(lbl, tf.int32), axis=-1)
    lbl = remap_labels(lbl)

    return img, lbl


def make_dataset(pairs, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices(pairs)

    if shuffle:
        ds = ds.shuffle(len(pairs), reshuffle_each_iteration=True)

    ds = ds.map(
        lambda p: load_sample(p[0], p[1]),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_ds = make_dataset(collect_pairs(PATH_TRAIN_IMG, PATH_TRAIN_LBL), True)
val_ds   = make_dataset(collect_pairs(PATH_VAL_IMG, PATH_VAL_LBL), False)



# Model definition


class PowerNormalization(tf.keras.layers.Layer):
    def call(self, x):
        power = tf.reduce_mean(tf.square(x), axis=1, keepdims=True)
        return x / tf.sqrt(power + 1e-8)

class AWGN(tf.keras.layers.Layer):
    def call(self, x, snr_db):
        # Input shape: (B, 128).
        snr = tf.pow(10.0, snr_db / 10.0)
        std = tf.sqrt(1.0 / snr)
        std = tf.reshape(std, (-1, 1))  # Broadcast across 128 symbols.
        noise = tf.random.normal(tf.shape(x), stddev=std)
        return x + noise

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
# Semantic bottleneck.
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(100)(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.ReLU()(x)
x = tf.keras.layers.Dense(128, activation="relu")(x)

x = PowerNormalization()(x)
x = AWGN()(x, snr_input)


# Decoder


x = tf.keras.layers.Dense((IMG_H // 8) * (IMG_W // 8) * 64,
                          activation="relu")(x)

x = tf.keras.layers.Reshape((IMG_H // 8, IMG_W // 8, 64))(x)

x = tf.keras.layers.Conv2DTranspose(64, 3, 2, "same", activation="relu")(x)
x = tf.keras.layers.Conv2DTranspose(32, 3, 2, "same", activation="relu")(x)
x = tf.keras.layers.Conv2DTranspose(16, 3, 2, "same", activation="relu")(x)

logits = tf.keras.layers.Conv2D(
    NUM_CLASSES,
    3,
    padding="same"
)(x)

model = tf.keras.Model([rgb_input, snr_input], logits)
optimizer = tf.keras.optimizers.Adam(1e-4)


# Loss and metrics


def masked_ce_loss(y, logits):
    mask = tf.cast(y != IGNORE_LABEL, tf.float32)
    safe_y = tf.where(y == IGNORE_LABEL, tf.zeros_like(y), y)

    loss = tf.keras.losses.sparse_categorical_crossentropy(
        safe_y,
        logits,
        from_logits=True
    )

    return tf.reduce_sum(loss * mask) / (
        tf.reduce_sum(mask) + 1e-6
    )

def pixel_accuracy(y, p):
    mask = y != IGNORE_LABEL
    return tf.reduce_sum(tf.cast((y == p) & mask, tf.float32)) / tf.reduce_sum(tf.cast(mask, tf.float32))


def mean_iou(y_true, y_pred):
    y_true = tf.cast(y_true, tf.int32)
    y_pred = tf.cast(y_pred, tf.int32)

    mask = y_true != IGNORE_LABEL
    y_true = tf.boolean_mask(y_true, mask)
    y_pred = tf.boolean_mask(y_pred, mask)

    iou_per_class = []
    for c in range(NUM_CLASSES):
        gt = (y_true == c)
        pr = (y_pred == c)
        inter = tf.reduce_sum(tf.cast(gt & pr, tf.float32))
        union = tf.reduce_sum(tf.cast(gt | pr, tf.float32)) + 1e-8
        iou_per_class.append(inter / union)

    return tf.reduce_mean(iou_per_class)

# Training and evaluation


@tf.function
def train_step(x, y):
    snr = tf.fill([tf.shape(x)[0]], TRAIN_SNR_DB)
    with tf.GradientTape() as tape:
        logits = model([x, snr], training=True)
        loss = masked_ce_loss(y, logits)
    optimizer.apply_gradients(zip(tape.gradient(loss, model.trainable_variables),
                                  model.trainable_variables))
    return tf.cast(tf.argmax(logits, -1), tf.int32)

def evaluate(ds, snr):
    accs, mious = [], []


    for x, y in ds:
        s = tf.fill([tf.shape(x)[0]], snr)
        logits = model([x, s], training=False)
        p = tf.cast(tf.argmax(logits, axis=-1), tf.int32)

        accs.append(pixel_accuracy(y, p))
        mious.append(mean_iou(y, p))

    return tf.reduce_mean(accs), tf.reduce_mean(mious)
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
    "train_miou": [],
    "val_acc": [],
    "val_miou": []
}

for epoch in range(1, EPOCHS + 1):
    current_lr = get_lr(epoch)
    optimizer.learning_rate.assign(current_lr)
    train_accs, train_mious = [], []

    for x, y in train_ds:
        preds = train_step(x, y)
        train_accs.append(pixel_accuracy(y, preds))
        train_mious.append(mean_iou(y, preds))

    train_acc = tf.reduce_mean(train_accs)
    train_miou = tf.reduce_mean(train_mious)

    val_acc, val_miou = evaluate(val_ds, 0.0)

    history["train_acc"].append(train_acc)
    history["train_miou"].append(train_miou)
    history["val_acc"].append(val_acc)
    history["val_miou"].append(val_miou)

    print(
        f"Epoch {epoch:02d} | "
        f"Train Acc {train_acc:.4f} mIoU {train_miou:.4f} | "
        f"Val Acc {val_acc:.4f} mIoU {val_miou:.4f}"
    )


# Final evaluation
print("\n=== Final Evaluation at Different SNRs ===")

final_results = {
    "snr": [],
    "pixel_acc": [],
    "miou": []
}

for snr_test in EVAL_SNRS:
    results = []

    for seed in EVAL_SEEDS:
        tf.keras.utils.set_random_seed(seed)
        acc, miou = evaluate(val_ds, snr_test)

        results.append([
            float(acc.numpy()),
            float(miou.numpy())
        ])

    results = np.array(results)
    mean_result = results.mean(axis=0)

    final_results["snr"].append(snr_test)
    final_results["pixel_acc"].append(mean_result[0])
    final_results["miou"].append(mean_result[1])

    print(
        f"SNR = {snr_test:+.1f} dB | "
        f"Pixel Acc = {mean_result[0]:.4f} | "
        f"mIoU = {mean_result[1]:.4f}"
    )
# Results
out_dir = "results_tikz_seg"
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
    "Segmentation Pixel Accuracy",
    "Accuracy",
    "seg_pixel_acc"
)

plot_metric(
    "train_miou",
    "val_miou",
    "Segmentation mIoU",
    "mIoU",
    "seg_miou"
)

plot_final_snr_metric(
    final_results["snr"],
    final_results["pixel_acc"],
    "Final Averaged Segmentation Pixel Accuracy vs SNR",
    "Pixel Accuracy",
    "final_seg_acc_vs_snr"
)

plot_final_snr_metric(
    final_results["snr"],
    final_results["miou"],
    "Final Averaged mIoU vs SNR",
    "mIoU",
    "final_miou_vs_snr"
)
