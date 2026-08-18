import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplot2tikz import save as tikz_save


# CONFIG

IMG_H, IMG_W = 256, 512
BATCH_SIZE = 4
EPOCHS = 120

TRAIN_SNR_DB = 0.0
EVAL_SNRS = [5.0, 0.0, -5.0]
EVAL_SEEDS = [101, 102, 103, 104, 105]

NUM_CLASSES = 5
IGNORE_LABEL = 255
MAX_DISP = 126.00391

BE_DIM = 100
CHANNEL_DIM = 128
NUM_TASKS = 3
TOTAL_CHANNEL_DIM = NUM_TASKS * CHANNEL_DIM  # 384 total encoder output symbols

tf.random.set_seed(42)
np.random.seed(42)


# PATHS

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
from paths import load_paths

_paths = load_paths()
PATH_TRAIN_IMG = _paths["train_img"]
PATH_VAL_IMG   = _paths["val_img"]

PATH_SEG_TRAIN_LBL = _paths["train_seg"]
PATH_SEG_VAL_LBL   = _paths["val_seg"]

PATH_DEP_TRAIN_LBL = _paths["train_depth"]
PATH_DEP_VAL_LBL   = _paths["val_depth"]


# LABEL MAP

LABEL_MAP = {7: 1, 8: 2, 11: 3, 26: 4}

def remap_labels(lbl):
    out = tf.zeros_like(lbl, tf.int32)
    out = tf.where(lbl == IGNORE_LABEL, IGNORE_LABEL, out)

    for k, v in LABEL_MAP.items():
        out = tf.where(lbl == k, v, out)

    return out


# BUILDING BINARY MASK

def building_binary_mask(seg):
    building = tf.cast(seg == 3, tf.float32)

    building = tf.where(
        seg == IGNORE_LABEL,
        tf.cast(IGNORE_LABEL, tf.float32),
        building
    )

    return building


# DATASET

def collect_pairs(img_root, seg_root, dep_root):
    pairs = []

    for city in sorted(os.listdir(img_root)):
        img_dir = os.path.join(img_root, city)
        seg_dir = os.path.join(seg_root, city)
        dep_dir = os.path.join(dep_root, city)

        if not os.path.isdir(img_dir):
            continue

        for f in os.listdir(img_dir):
            if f.endswith("_leftImg8bit.png"):
                img = os.path.join(img_dir, f)
                seg = os.path.join(seg_dir, f.replace("_leftImg8bit.png", "_gtFine_labelIds.png"))
                dep = os.path.join(dep_dir, f.replace("_leftImg8bit.png", "_disparity.png"))

                if os.path.exists(seg) and os.path.exists(dep):
                    pairs.append((img, seg, dep))

    return pairs


def load_sample(img_p, seg_p, dep_p):
    img = tf.image.resize(
        tf.image.decode_png(tf.io.read_file(img_p), 3),
        (IMG_H, IMG_W)
    )
    img = tf.cast(img, tf.float32) / 255.0

    seg = tf.image.resize(
        tf.image.decode_png(tf.io.read_file(seg_p), 1),
        (IMG_H, IMG_W),
        method="nearest"
    )

    seg = remap_labels(tf.squeeze(tf.cast(seg, tf.int32), -1))
    building = building_binary_mask(seg)

    dep = tf.image.decode_png(
        tf.io.read_file(dep_p), 1, dtype=tf.uint16
    )

    dep = tf.cast(dep, tf.float32) / 256.0 / MAX_DISP
    dep = tf.image.resize(dep, (IMG_H, IMG_W), method="nearest")

    mask = tf.cast(dep > 0, tf.float32)

    return img, seg, building, dep, mask


def make_dataset(pairs, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices(pairs)

    if shuffle:
        ds = ds.shuffle(len(pairs), reshuffle_each_iteration=True)

    ds = ds.map(
        lambda p: load_sample(p[0], p[1], p[2]),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_ds = make_dataset(
    collect_pairs(PATH_TRAIN_IMG, PATH_SEG_TRAIN_LBL, PATH_DEP_TRAIN_LBL), True
)

val_ds = make_dataset(
    collect_pairs(PATH_VAL_IMG, PATH_SEG_VAL_LBL, PATH_DEP_VAL_LBL), False
)


# CHANNEL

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


class SplitChannels(tf.keras.layers.Layer):

    def __init__(self, num_splits, axis=1, **kwargs):
        super().__init__(**kwargs)
        self.num_splits = num_splits
        self.axis = axis

    def call(self, x):
        return tf.split(x, self.num_splits, axis=self.axis)

    def compute_output_shape(self, input_shape):
        input_shape = list(input_shape)
        split_size = input_shape[self.axis] // self.num_splits
        out_shape = list(input_shape)
        out_shape[self.axis] = split_size
        return [tuple(out_shape) for _ in range(self.num_splits)]



# RESIDUAL BLOCK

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


# SHARED ENCODER
# Output: one shared 384-symbol vector, later split into 3 x 128

def shared_encoder(x):

    # Initial convolution
    x = tf.keras.layers.Conv2D(85, 3, strides=2, padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    # Nine shared residual blocks
    x = residual_block(x, 122)             # Block 1
    x = residual_block(x, 99, stride=2)    # Block 2
    x = residual_block(x, 73, stride=2)    # Block 3
    x = residual_block(x, 69)              # Block 4
    x = residual_block(x, 90, stride=2)    # Block 5
    x = residual_block(x, 38, stride=2)    # Block 6
    x = residual_block(x, 52)              # Block 7
    x = residual_block(x, 56, stride=2)    # Block 8
    x = residual_block(x, 64)              # Block 9

    # Feature map: 4 x 8 x 64
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dense(BE_DIM)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    # One shared encoder output containing 384 channel symbols
    x = tf.keras.layers.Dense(
        TOTAL_CHANNEL_DIM,
        activation="relu",
        name="shared_channel_output"
    )(x)

    return x


# DECODERS

def decoder_backbone(z):
    z = tf.keras.layers.Dense(
        (IMG_H // 8) * (IMG_W // 8) * 64,
        activation="relu"
    )(z)
    z = tf.keras.layers.Reshape((IMG_H // 8, IMG_W // 8, 64))(z)

    z = tf.keras.layers.Conv2DTranspose(64, 3, 2, "same", activation="relu")(z)
    z = tf.keras.layers.Conv2DTranspose(32, 3, 2, "same", activation="relu")(z)
    z = tf.keras.layers.Conv2DTranspose(16, 3, 2, "same", activation="relu")(z)
    return z


def segmentation_decoder(z):
    z = decoder_backbone(z)
    return tf.keras.layers.Conv2D(NUM_CLASSES, 3, padding="same")(z)


def depth_decoder(z):
    z = decoder_backbone(z)
    return tf.keras.layers.Conv2D(1, 3, padding="same", activation="relu")(z)


def building_decoder(z):
    z = decoder_backbone(z)
    return tf.keras.layers.Conv2D(1, 3, padding="same", activation="sigmoid")(z)


# MODEL

rgb_in = tf.keras.Input((IMG_H, IMG_W, 3))
snr_in = tf.keras.Input(())

all_symbols = shared_encoder(rgb_in)


seg_symbols, depth_symbols, build_symbols = SplitChannels(
    NUM_TASKS, axis=1, name="task_symbol_split"
)(all_symbols)


seg_tx = PowerNormalization(name="seg_power_normalization")(seg_symbols)
depth_tx = PowerNormalization(name="depth_power_normalization")(depth_symbols)
build_tx = PowerNormalization(name="build_power_normalization")(build_symbols)
awgn_channel = AWGN(name="shared_awgn_model")
seg_rx = awgn_channel(seg_tx, snr_in)
depth_rx = awgn_channel(depth_tx, snr_in)
build_rx = awgn_channel(build_tx, snr_in)

seg_logits = segmentation_decoder(seg_rx)
dep_out = depth_decoder(depth_rx)
build_out = building_decoder(build_rx)

model = tf.keras.Model(
    inputs=[rgb_in, snr_in],
    outputs=[seg_logits, dep_out, build_out]
)

optimizer = tf.keras.optimizers.Adam(1e-4)

print("\n===== MODEL SUMMARY =====\n")
model.summary()





# LOSSES

def seg_loss(y, logits):
    ce = tf.keras.losses.sparse_categorical_crossentropy(
        y, logits, from_logits=True
    )

    mask = tf.cast(y != IGNORE_LABEL, tf.float32)
    return tf.reduce_sum(ce * mask) / (tf.reduce_sum(mask) + 1e-6)


def depth_loss(y, p, mask):
    return tf.reduce_sum(tf.square(y - p) * mask) / (tf.reduce_sum(mask) + 1e-6)


def building_loss(y_true, y_pred):
    y_pred = tf.squeeze(y_pred, axis=-1)

    mask = tf.cast(y_true != IGNORE_LABEL, tf.float32)
    y_true = tf.cast(y_true, tf.float32)

    bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
    bce = tf.reshape(bce, tf.shape(mask))

    return tf.reduce_sum(bce * mask) / (tf.reduce_sum(mask) + 1e-6)


# METRICS

def pixel_accuracy(y_true, y_pred):
    mask = y_true != IGNORE_LABEL
    correct = tf.cast((y_true == y_pred) & mask, tf.float32)

    return tf.reduce_sum(correct) / tf.reduce_sum(tf.cast(mask, tf.float32))


def mean_iou(y_true, y_pred):
    mask = y_true != IGNORE_LABEL
    y_true = tf.boolean_mask(y_true, mask)
    y_pred = tf.boolean_mask(y_pred, mask)

    ious = []

    for c in range(NUM_CLASSES):
        inter = tf.reduce_sum(tf.cast((y_true == c) & (y_pred == c), tf.float32))
        union = tf.reduce_sum(tf.cast((y_true == c) | (y_pred == c), tf.float32)) + 1e-8
        ious.append(inter / union)

    return tf.reduce_mean(ious)


def building_iou(y_true, y_pred):
    mask = y_true != IGNORE_LABEL
    y_true = tf.boolean_mask(y_true, mask)
    y_pred = tf.boolean_mask(y_pred, mask)

    inter = tf.reduce_sum(tf.cast((y_true == 1) & (y_pred == 1), tf.float32))
    union = tf.reduce_sum(tf.cast((y_true == 1) | (y_pred == 1), tf.float32)) + 1e-8

    return inter / union


def depth_mse(y_true, y_pred, mask):
    mse = tf.square(y_true - y_pred)
    return tf.reduce_sum(mse * mask) / (tf.reduce_sum(mask) + 1e-6)


def delta1(y_true, y_pred, mask):
    y_true = tf.boolean_mask(y_true, mask > 0)
    y_pred = tf.boolean_mask(y_pred, mask > 0)

    ratio = tf.maximum(y_true / (y_pred + 1e-6), y_pred / (y_true + 1e-6))
    return tf.reduce_mean(tf.cast(ratio < 1.25, tf.float32))


# HISTORY

history = {
    "train_seg_acc": [], "val_seg_acc": [],
    "train_miou": [], "val_miou": [],
    "train_build_acc": [], "val_build_acc": [],
    "train_build_iou": [], "val_build_iou": [],
    "train_d1": [], "val_d1": [],
    "train_mse": [], "val_mse": []
}


# TRAIN STEP

@tf.function
def train_step(img, seg_gt, build_gt, dep_gt, mask):
    snr = tf.fill([tf.shape(img)[0]], TRAIN_SNR_DB)

    with tf.GradientTape() as tape:
        seg_logits, dep_pred, build_pred = model([img, snr], training=True)

        loss = (
            seg_loss(seg_gt, seg_logits) +
            depth_loss(dep_gt, dep_pred, mask) +
            building_loss(build_gt, build_pred)
        )

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    seg_pred = tf.cast(tf.argmax(seg_logits, -1), tf.int32)
    build_bin = tf.cast(build_pred[..., 0] > 0.5, tf.int32)

    pa = pixel_accuracy(seg_gt, seg_pred)
    miou = mean_iou(seg_gt, seg_pred)

    bpa = pixel_accuracy(tf.cast(build_gt, tf.int32), build_bin)
    biou = building_iou(tf.cast(build_gt, tf.int32), build_bin)

    d1 = delta1(dep_gt, dep_pred, mask)
    mse = depth_mse(dep_gt, dep_pred, mask)

    return pa, miou, bpa, biou, d1, mse


# VALIDATION

def evaluate(ds, snr_db):
    pa_list, mi_list = [], []
    bpa_list, bi_list = [], []
    d1_list, mse_list = [], []

    for img, seg, build, dep, mask in ds:
        snr = tf.fill([tf.shape(img)[0]], snr_db)

        seg_logits, dep_pred, build_pred = model([img, snr], training=False)

        seg_pred = tf.cast(tf.argmax(seg_logits, -1), tf.int32)
        build_bin = tf.cast(build_pred[..., 0] > 0.5, tf.int32)

        pa_list.append(pixel_accuracy(seg, seg_pred))
        mi_list.append(mean_iou(seg, seg_pred))

        bpa_list.append(pixel_accuracy(tf.cast(build, tf.int32), build_bin))
        bi_list.append(building_iou(tf.cast(build, tf.int32), build_bin))

        d1_list.append(delta1(dep, dep_pred, mask))
        mse_list.append(depth_mse(dep, dep_pred, mask))

    return (
        tf.reduce_mean(pa_list),
        tf.reduce_mean(mi_list),
        tf.reduce_mean(bpa_list),
        tf.reduce_mean(bi_list),
        tf.reduce_mean(d1_list),
        tf.reduce_mean(mse_list)
    )


# Learning rate
def get_lr(epoch):
    if epoch <= 90:
        return 1e-4
    elif epoch <= 110:
        return 1e-5
    else:
        return 1e-6

# TRAIN LOOP

for epoch in range(1, EPOCHS + 1):
    current_lr = get_lr(epoch)
    optimizer.learning_rate.assign(current_lr)
    tpa, tmi, tbpa, tbi, td1, tmse = [], [], [], [], [], []

    for img, seg, build, dep, mask in train_ds:
        pa, mi, bpa, bi, d1, mse = train_step(img, seg, build, dep, mask)

        tpa.append(pa)
        tmi.append(mi)
        tbpa.append(bpa)
        tbi.append(bi)
        td1.append(d1)
        tmse.append(mse)

    train_pa = tf.reduce_mean(tpa)
    train_mi = tf.reduce_mean(tmi)
    train_bpa = tf.reduce_mean(tbpa)
    train_bi = tf.reduce_mean(tbi)
    train_d1 = tf.reduce_mean(td1)
    train_mse = tf.reduce_mean(tmse)

    val_pa, val_mi, val_bpa, val_bi, val_d1, val_mse = evaluate(val_ds, 0.0)

    history["train_seg_acc"].append(train_pa)
    history["val_seg_acc"].append(val_pa)
    history["train_miou"].append(train_mi)
    history["val_miou"].append(val_mi)
    history["train_build_acc"].append(train_bpa)
    history["val_build_acc"].append(val_bpa)
    history["train_build_iou"].append(train_bi)
    history["val_build_iou"].append(val_bi)
    history["train_d1"].append(train_d1)
    history["val_d1"].append(val_d1)
    history["train_mse"].append(train_mse)
    history["val_mse"].append(val_mse)

    print(
        f"Epoch {epoch:02d} | "
        f"SegAcc {train_pa:.3f}/{val_pa:.3f} | "
        f"mIoU {train_mi:.3f}/{val_mi:.3f} | "
        f"BuildAcc {train_bpa:.3f}/{val_bpa:.3f} | "
        f"BuildIoU {train_bi:.3f}/{val_bi:.3f} | "
        f"δ1 {train_d1:.3f}/{val_d1:.3f} | "
        f"MSE {train_mse:.4f}/{val_mse:.4f}"
    )


print("\n=== Final Evaluation at Different SNRs ===")

tf.config.experimental.enable_op_determinism()

final_results = {
    "snr": [],
    "seg_acc": [],
    "miou": [],
    "build_acc": [],
    "build_iou": [],
    "delta1": [],
    "mse": []
}

for snr_test in EVAL_SNRS:
    results = []

    for seed in EVAL_SEEDS:
        tf.keras.utils.set_random_seed(seed)
        pa, mi, bpa, bi, d1, mse = evaluate(val_ds, snr_test)

        results.append([
            float(pa.numpy()),
            float(mi.numpy()),
            float(bpa.numpy()),
            float(bi.numpy()),
            float(d1.numpy()),
            float(mse.numpy())
        ])

    results = np.array(results)
    mean_result = results.mean(axis=0)

    final_results["snr"].append(snr_test)
    final_results["seg_acc"].append(mean_result[0])
    final_results["miou"].append(mean_result[1])
    final_results["build_acc"].append(mean_result[2])
    final_results["build_iou"].append(mean_result[3])
    final_results["delta1"].append(mean_result[4])
    final_results["mse"].append(mean_result[5])

    print(
        f"SNR = {snr_test:+.1f} dB | "
        f"SegAcc = {mean_result[0]:.4f} | "
        f"mIoU = {mean_result[1]:.4f} | "
        f"BuildAcc = {mean_result[2]:.4f} | "
        f"BuildIoU = {mean_result[3]:.4f} | "
        f"δ1 = {mean_result[4]:.4f} | "
        f"MSE = {mean_result[5]:.5f}"
    )


# PLOTS

epochs = range(1, EPOCHS + 1)

def plot_metric(train_key, val_key, title, ylabel, name):
    plt.figure()

    plt.plot(epochs, history[train_key], label="Train")
    plt.plot(epochs, history[val_key], label="Validation")

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)

    out_dir = "results_tikz_multbroad"
    os.makedirs(out_dir, exist_ok=True)

    tikz_save(f"results_tikz_multbroad/{name}.tikz")
    plt.show()


plot_metric("train_seg_acc", "val_seg_acc", "Segmentation Pixel Accuracy", "Accuracy", "seg_pixel_acc")
plot_metric("train_miou", "val_miou", "Segmentation mIoU", "mIoU", "seg_miou")
plot_metric("train_build_acc", "val_build_acc", "Building Pixel Accuracy", "Accuracy", "building_acc")
plot_metric("train_build_iou", "val_build_iou", "Building IoU", "IoU", "building_iou")
plot_metric("train_d1", "val_d1", "Depth δ1", "δ1", "depth_delta1")
plot_metric("train_mse", "val_mse", "Depth MSE", "MSE", "depth_mse")


def plot_final_snr_metric(x, y, title, ylabel, name):
    plt.figure()

    plt.plot(x, y, marker="o")
    plt.title(title)
    plt.xlabel("SNR (dB)")
    plt.ylabel(ylabel)
    plt.grid(True)

    out_dir = "results_tikz_multbroad"
    os.makedirs(out_dir, exist_ok=True)

    tikz_save(os.path.join(out_dir, f"{name}.tikz"))
    plt.close()


plot_final_snr_metric(final_results["snr"], final_results["seg_acc"],
                      "Final Averaged Segmentation Pixel Accuracy vs SNR",
                      "SegAcc", "final_seg_acc_vs_snr")

plot_final_snr_metric(final_results["snr"], final_results["miou"],
                      "Final Averaged mIoU vs SNR",
                      "mIoU", "final_miou_vs_snr")

plot_final_snr_metric(final_results["snr"], final_results["build_acc"],
                      "Final Averaged Building Pixel Accuracy vs SNR",
                      "BuildAcc", "final_build_acc_vs_snr")

plot_final_snr_metric(final_results["snr"], final_results["build_iou"],
                      "Final Averaged Building IoU vs SNR",
                      "BuildIoU", "final_build_iou_vs_snr")

plot_final_snr_metric(final_results["snr"], final_results["delta1"],
                      "Final Averaged Depth δ1 vs SNR",
                      "δ1", "final_delta1_vs_snr")

plot_final_snr_metric(final_results["snr"], final_results["mse"],
                      "Final Averaged Depth MSE vs SNR",
                      "MSE", "final_mse_vs_snr")
