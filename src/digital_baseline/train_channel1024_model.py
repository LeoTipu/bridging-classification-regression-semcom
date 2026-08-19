"""
Trains the specific CMT-SemCom configuration used as the semantic-
communication reference point in the digital JPEG-LDPC-QAM comparison
(see digital_complete.py).

Configuration:
    - SU_DIM = 1024 ("channel_1024")
    - Trained at 0 dB SNR ("TN0")
    - Final evaluation performed on a (near) noise-free channel

Saves the trained model to configs/paths.yaml -> saved_model_path,
e.g. models/multi_2block_channel_1024_TN0.keras

This is a separate script from src/cmt_semcom/train.py, which trains
the main thesis model (SU_DIM=128) with full qualitative visualization.
This script strips visualization out and adds model checkpointing,
since its only purpose is to produce the saved model consumed by the
digital baseline comparison.
"""

import os
import sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
from paths import load_paths


# ============================================================
# CONFIGURATION
# ============================================================

# Spatial resolution used for all input and target maps.
IMG_H, IMG_W = 256, 512

# Training configuration.
BATCH_SIZE = 4
EPOCHS = 120

# Channel condition used during training.
TRAIN_SNR_DB = 0.0

# Final evaluation is performed on a noise-free channel. Since the AWGN
# layer scales noise as std = sqrt(1 / snr_linear), a very high SNR value
# drives the injected noise to a negligible level, closely approximating
# an exactly noise-free channel without requiring a separate model path.
NO_NOISE_SNR_DB = 100.0

# Five semantic classes are used:
# 0 = otherwise, 1 = road, 2 = sidewalk,
# 3 = building, and 4 = car.
NUM_CLASSES = 5

# Label value 255 denotes invalid semantic pixels, which are excluded
# from semantic loss and metric calculations.
IGNORE_LABEL = 255

# Maximum disparity value used to normalize the Cityscapes disparity maps.
# The normalized disparity map is used as the ground-truth
# target for the depth estimation task.
MAX_DISP = 126.00391

# Dimensions of the task-specific feature representation and SU output.
# SU_DIM = 1024 corresponds to the "channel_1024" configuration used for
# the saved-model comparison against the digital JPEG-LDPC-QAM baseline.
TASK_FEATURE_DIM = 100
SU_DIM = 1024

# Random seeds used for reproducibility.
tf.random.set_seed(42)
np.random.seed(42)


# PATHS

_paths = load_paths()

PATH_TRAIN_IMG = _paths["train_img"]
PATH_VAL_IMG   = _paths["val_img"]

PATH_SEG_TRAIN_LBL = _paths["train_seg"]
PATH_SEG_VAL_LBL   = _paths["val_seg"]

PATH_DEP_TRAIN_LBL = _paths["train_depth"]
PATH_DEP_VAL_LBL   = _paths["val_depth"]

SAVED_MODEL_PATH = _paths["saved_model_path"]


# SEMANTIC LABEL REMAPPING
# Mapping from the original Cityscapes label IDs
# to the semantic classes used in this work.
LABEL_MAP = {
    7: 1,    # road
    8: 2,    # sidewalk
    11: 3,   # building
    26: 4    # car
}

def remap_labels(lbl):
    out = tf.zeros_like(lbl, tf.int32)
    out = tf.where(lbl == IGNORE_LABEL, IGNORE_LABEL, out)

    for k, v in LABEL_MAP.items():
        out = tf.where(lbl == k, v, out)

    return out


# BINARY BUILDING TARGET

def building_binary_mask(seg):
    building = tf.cast(seg == 3, tf.float32)

    building = tf.where(
        seg == IGNORE_LABEL,
        tf.cast(IGNORE_LABEL, tf.float32),
        building
    )

    return building


# DATASET PREPARATION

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

    # Positive disparity values identify valid depth pixels.
    valid_depth_pixel_mask = tf.cast(dep > 0, tf.float32)

    return img, seg, building, dep, valid_depth_pixel_mask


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


# COMMUNICATION CHANNEL

class PowerNormalization(tf.keras.layers.Layer):
    def call(self, x):
        p = tf.reduce_mean(tf.square(x), axis=1, keepdims=True)
        # Numerical safeguard for very small estimated signal power.
        return x / tf.sqrt(p + 1e-8)


class AWGN(tf.keras.layers.Layer):
    def call(self, x, snr_db):
        snr = tf.pow(10.0, snr_db / 10.0)
        std = tf.sqrt(1.0 / snr)
        std = tf.reshape(std, (-1, 1))

        noise = tf.random.normal(tf.shape(x), stddev=std)
        return x + noise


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


# COMMON UNIT
# Five residual blocks; CU output size: 16 x 32 x 64.

def common_unit(x):
    x = tf.keras.layers.Conv2D(96, 3, strides=2, padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = residual_block(x, 96)

    x = residual_block(x, 85, stride=2)
    x = residual_block(x, 60, stride=2)

    x = residual_block(x, 60)
    x = residual_block(x, 64, stride=2)

    return x


# TASK-SPECIFIC RESIDUAL UNIT
# Four residual blocks followed by global pooling and feature projection.

def task_specific_residual_unit(x):
    x = residual_block(x, 42, stride=2)
    x = residual_block(x, 42)

    x = residual_block(x, 48, stride=2)
    x = residual_block(x, 48)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dense(TASK_FEATURE_DIM)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    return x


# SEGMENTATION TASK-SPECIFIC UNIT

def segmentation_su(x, snr):
    x = task_specific_residual_unit(x)

    z = tf.keras.layers.Dense(SU_DIM, activation="relu")(x)

    z = PowerNormalization()(z)
    z = AWGN()(z, snr)

    z = tf.keras.layers.Dense((IMG_H // 8) * (IMG_W // 8) * 64, activation="relu")(z)
    z = tf.keras.layers.Reshape((IMG_H // 8, IMG_W // 8, 64))(z)

    z = tf.keras.layers.Conv2DTranspose(64, 3, 2, "same", activation="relu")(z)
    z = tf.keras.layers.Conv2DTranspose(32, 3, 2, "same", activation="relu")(z)
    z = tf.keras.layers.Conv2DTranspose(16, 3, 2, "same", activation="relu")(z)
    # The final layer produces one logit per semantic class for each pixel.
    # A linear activation is used, so the output consists of logits rather
    # than probabilities. Softmax is applied internally by the categorical
    # cross-entropy loss (from_logits=True), providing a numerically stable
    # implementation during training.
    return tf.keras.layers.Conv2D(NUM_CLASSES, 3, padding="same")(z)


# DEPTH TASK-SPECIFIC UNIT

def depth_su(x, snr):
    x = task_specific_residual_unit(x)

    z = tf.keras.layers.Dense(SU_DIM, activation="relu")(x)

    z = PowerNormalization()(z)
    z = AWGN()(z, snr)

    z = tf.keras.layers.Dense((IMG_H // 8) * (IMG_W // 8) * 64, activation="relu")(z)
    z = tf.keras.layers.Reshape((IMG_H // 8, IMG_W // 8, 64))(z)

    z = tf.keras.layers.Conv2DTranspose(64, 3, 2, "same", activation="relu")(z)
    z = tf.keras.layers.Conv2DTranspose(32, 3, 2, "same", activation="relu")(z)
    z = tf.keras.layers.Conv2DTranspose(16, 3, 2, "same", activation="relu")(z)
    # ReLU ensures non-negative normalized disparity predictions.
    return tf.keras.layers.Conv2D(1, 3, padding="same", activation="relu")(z)


# BUILDING TASK-SPECIFIC UNIT

def building_su(x, snr):
    x = task_specific_residual_unit(x)

    z = tf.keras.layers.Dense(SU_DIM, activation="relu")(x)

    z = PowerNormalization()(z)
    z = AWGN()(z, snr)

    z = tf.keras.layers.Dense((IMG_H // 8) * (IMG_W // 8) * 64, activation="relu")(z)
    z = tf.keras.layers.Reshape((IMG_H // 8, IMG_W // 8, 64))(z)

    z = tf.keras.layers.Conv2DTranspose(64, 3, 2, "same", activation="relu")(z)
    z = tf.keras.layers.Conv2DTranspose(32, 3, 2, "same", activation="relu")(z)
    z = tf.keras.layers.Conv2DTranspose(16, 3, 2, "same", activation="relu")(z)
    # Sigmoid converts the output to a probability for the building class.
    return tf.keras.layers.Conv2D(1, 3, padding="same", activation="sigmoid")(z)


# END-TO-END MULTI-TASK MODEL

rgb_in = tf.keras.Input((IMG_H, IMG_W, 3))
snr_in = tf.keras.Input(())

cu_feat = common_unit(rgb_in)

seg_logits = segmentation_su(cu_feat, snr_in)
dep_out    = depth_su(cu_feat, snr_in)
build_out  = building_su(cu_feat, snr_in)

model = tf.keras.Model(
    inputs=[rgb_in, snr_in],
    outputs=[seg_logits, dep_out, build_out]
)

optimizer = tf.keras.optimizers.Adam(1e-4)


print("\n===== MODEL SUMMARY =====\n")
model.summary()


# ============================================================
# LOSS FUNCTIONS
# ============================================================
#
# Each task loss follows from the negative log-likelihood of its decoder:
#
#   Task 1: Categorical decoder -> Cross-Entropy
#   Task 2: Gaussian decoder    -> Mean Squared Error (MSE)
#   Task 3: Bernoulli decoder   -> Binary Cross-Entropy
#
# For the depth task, the decoder is modeled by a Gaussian
# distribution with a fixed variance sigma^2. Since sigma^2 is fixed,
# minimizing the Gaussian negative log-likelihood is equivalent to
# minimizing the MSE, and the equivalent MSE objective is implemented
# directly. Losses are averaged over valid pixels. A value of 1e-6 is
# used in the denominators as a numerical safeguard against division
# by zero.

# Equal task weights used in the multi-task objective.
TASK1_WEIGHT = tf.constant(1.0, dtype=tf.float32)
TASK2_WEIGHT = tf.constant(1.0, dtype=tf.float32)
TASK3_WEIGHT = tf.constant(1.0, dtype=tf.float32)


def categorical_decoder_nll(y_true, logits):
    """Categorical negative log-likelihood for semantic segmentation."""
    valid_pixel_mask = tf.cast(y_true != IGNORE_LABEL, tf.float32)

    safe_y_true = tf.where(
        y_true == IGNORE_LABEL,
        tf.zeros_like(y_true),
        y_true
    )

    per_pixel_nll = tf.keras.losses.sparse_categorical_crossentropy(
        safe_y_true,
        logits,
        from_logits=True
    )

    return tf.reduce_sum(per_pixel_nll * valid_pixel_mask) / (
        tf.reduce_sum(valid_pixel_mask) + 1e-6
    )


def gaussian_decoder_nll_fixed_variance(
    y_true,
    predicted_mean,
    valid_depth_pixel_mask
):
    """MSE objective derived from a fixed-variance Gaussian decoder."""
    squared_error = tf.square(y_true - predicted_mean)

    return tf.reduce_sum(
        squared_error * valid_depth_pixel_mask
    ) / (
        tf.reduce_sum(valid_depth_pixel_mask) + 1e-6
    )


def bernoulli_decoder_nll(y_true, y_pred):
    """Bernoulli negative log-likelihood for building segmentation."""
    y_pred = tf.squeeze(y_pred, axis=-1)
    valid_pixel_mask = tf.cast(y_true != IGNORE_LABEL, tf.float32)

    safe_y_true = tf.where(
        y_true == IGNORE_LABEL,
        tf.zeros_like(y_true, dtype=tf.float32),
        tf.cast(y_true, tf.float32)
    )

    per_pixel_nll = tf.keras.backend.binary_crossentropy(
        safe_y_true,
        y_pred
    )

    per_pixel_nll = tf.reshape(
        per_pixel_nll,
        tf.shape(valid_pixel_mask)
    )

    return tf.reduce_sum(per_pixel_nll * valid_pixel_mask) / (
        tf.reduce_sum(valid_pixel_mask) + 1e-6
    )


# EVALUATION METRICS

def pixel_accuracy(y_true, y_pred):
    """Compute pixel accuracy."""
    valid_pixel_mask = y_true != IGNORE_LABEL

    correct = tf.cast(
        (y_true == y_pred) & valid_pixel_mask,
        tf.float32
    )

    return tf.reduce_sum(correct) / tf.reduce_sum(
        tf.cast(valid_pixel_mask, tf.float32)
    )


def mean_iou(y_true, y_pred):
    """Compute mean intersection over union."""
    valid_pixel_mask = y_true != IGNORE_LABEL

    y_true = tf.boolean_mask(y_true, valid_pixel_mask)
    y_pred = tf.boolean_mask(y_pred, valid_pixel_mask)

    ious = []

    for class_id in range(NUM_CLASSES):
        intersection = tf.reduce_sum(
            tf.cast(
                (y_true == class_id) & (y_pred == class_id),
                tf.float32
            )
        )

        union = tf.reduce_sum(
            tf.cast(
                (y_true == class_id) | (y_pred == class_id),
                tf.float32
            )
        ) + 1e-8

        ious.append(intersection / union)

    return tf.reduce_mean(ious)


def building_iou(y_true, y_pred):
    """Compute intersection over union for the building class."""
    valid_pixel_mask = y_true != IGNORE_LABEL

    y_true = tf.boolean_mask(y_true, valid_pixel_mask)
    y_pred = tf.boolean_mask(y_pred, valid_pixel_mask)

    intersection = tf.reduce_sum(
        tf.cast(
            (y_true == 1) & (y_pred == 1),
            tf.float32
        )
    )

    union = tf.reduce_sum(
        tf.cast(
            (y_true == 1) | (y_pred == 1),
            tf.float32
        )
    ) + 1e-8

    return intersection / union


def depth_mse(y_true, y_pred, valid_depth_pixel_mask):
    """Compute the mean squared error for depth estimation."""
    squared_error = tf.square(y_true - y_pred)

    return tf.reduce_sum(
        squared_error * valid_depth_pixel_mask
    ) / (
        tf.reduce_sum(valid_depth_pixel_mask) + 1e-6
    )


def delta1(y_true, y_pred, valid_depth_pixel_mask):
    """Compute the delta-1 accuracy for depth estimation."""
    y_true = tf.boolean_mask(
        y_true,
        valid_depth_pixel_mask > 0
    )
    y_pred = tf.boolean_mask(
        y_pred,
        valid_depth_pixel_mask > 0
    )

    ratio = tf.maximum(
        y_true / (y_pred + 1e-6),
        y_pred / (y_true + 1e-6)
    )

    return tf.reduce_mean(
        tf.cast(ratio < 1.25, tf.float32)
    )


# ============================================================
# TRAINING STEP
# ============================================================

@tf.function
def train_step(
    img,
    seg_gt,
    build_gt,
    dep_gt,
    valid_depth_pixel_mask
):

    snr = tf.fill([tf.shape(img)[0]], TRAIN_SNR_DB)

    with tf.GradientTape() as tape:
        seg_logits, dep_pred, build_pred = model(
            [img, snr],
            training=True
        )

        task1_categorical_nll = categorical_decoder_nll(
            seg_gt,
            seg_logits
        )

        task2_gaussian_nll = gaussian_decoder_nll_fixed_variance(
            dep_gt,
            dep_pred,
            valid_depth_pixel_mask
        )

        task3_bernoulli_nll = bernoulli_decoder_nll(
            build_gt,
            build_pred
        )

        # Overall multi-task loss with equal task weights:
        # L_total = L_CE + L_MSE + L_BCE
        total_loss = (
            TASK1_WEIGHT * task1_categorical_nll
            + TASK2_WEIGHT * task2_gaussian_nll
            + TASK3_WEIGHT * task3_bernoulli_nll
        )

    gradients = tape.gradient(
        total_loss,
        model.trainable_variables
    )

    optimizer.apply_gradients(
        zip(gradients, model.trainable_variables)
    )

    seg_pred = tf.cast(tf.argmax(seg_logits, axis=-1), tf.int32)
    build_bin = tf.cast(build_pred[..., 0] > 0.5, tf.int32)

    pa = pixel_accuracy(seg_gt, seg_pred)
    miou = mean_iou(seg_gt, seg_pred)

    bpa = pixel_accuracy(tf.cast(build_gt, tf.int32), build_bin)
    biou = building_iou(tf.cast(build_gt, tf.int32), build_bin)

    d1 = delta1(dep_gt, dep_pred, valid_depth_pixel_mask)
    mse = depth_mse(dep_gt, dep_pred, valid_depth_pixel_mask)

    return pa, miou, bpa, biou, d1, mse


# VALIDATION

def evaluate(ds, snr_db):
    pa_list, mi_list = [], []
    bpa_list, bi_list = [], []
    d1_list, mse_list = [], []

    for img, seg, build, dep, valid_depth_pixel_mask in ds:
        snr = tf.fill([tf.shape(img)[0]], snr_db)

        seg_logits, dep_pred, build_pred = model([img, snr], training=False)
        seg_pred = tf.cast(tf.argmax(seg_logits, axis=-1), tf.int32)
        build_bin = tf.cast(build_pred[..., 0] > 0.5, tf.int32)

        pa_list.append(pixel_accuracy(seg, seg_pred))
        mi_list.append(mean_iou(seg, seg_pred))

        bpa_list.append(pixel_accuracy(tf.cast(build, tf.int32), build_bin))
        bi_list.append(building_iou(tf.cast(build, tf.int32), build_bin))

        d1_list.append(delta1(dep, dep_pred, valid_depth_pixel_mask))
        mse_list.append(depth_mse(dep, dep_pred, valid_depth_pixel_mask))

    return (
        tf.reduce_mean(pa_list),
        tf.reduce_mean(mi_list),
        tf.reduce_mean(bpa_list),
        tf.reduce_mean(bi_list),
        tf.reduce_mean(d1_list),
        tf.reduce_mean(mse_list)
    )


# LEARNING-RATE SCHEDULE

def get_lr(epoch):
    if epoch <= 90:
        return 1e-4
    elif epoch <= 110:
        return 1e-5
    else:
        return 1e-6


# TRAINING LOOP

for epoch in range(1, EPOCHS + 1):
    current_lr = get_lr(epoch)
    optimizer.learning_rate.assign(current_lr)
    tpa, tmi, tbpa, tbi, td1, tmse = [], [], [], [], [], []

    for img, seg, build, dep, valid_depth_pixel_mask in train_ds:
        pa, mi, bpa, bi, d1, mse = train_step(
            img,
            seg,
            build,
            dep,
            valid_depth_pixel_mask
        )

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

    val_pa, val_mi, val_bpa, val_bi, val_d1, val_mse = evaluate(val_ds, TRAIN_SNR_DB)

    print(
        f"Epoch {epoch:02d} | "
        f"SegAcc {train_pa:.3f}/{val_pa:.3f} | "
        f"mIoU {train_mi:.3f}/{val_mi:.3f} | "
        f"BuildAcc {train_bpa:.3f}/{val_bpa:.3f} | "
        f"BuildIoU {train_bi:.3f}/{val_bi:.3f} | "
        f"δ1 {train_d1:.3f}/{val_d1:.3f} | "
        f"MSE {train_mse:.4f}/{val_mse:.4f}"
    )


# ============================================================
# FINAL EVALUATION (NO NOISE)
# ============================================================

print("\n=== Final Evaluation (No Noise) ===")

pa, mi, bpa, bi, d1, mse = evaluate(val_ds, NO_NOISE_SNR_DB)

print(
    f"SegAcc = {pa:.4f} | "
    f"mIoU = {mi:.4f} | "
    f"BuildAcc = {bpa:.4f} | "
    f"BuildIoU = {bi:.4f} | "
    f"δ1 = {d1:.4f} | "
    f"MSE = {mse:.5f}"
)


# ============================================================
# SAVE TRAINED MODEL
# ============================================================

os.makedirs(os.path.dirname(SAVED_MODEL_PATH), exist_ok=True)
model.save(SAVED_MODEL_PATH)
print(f"\nModel saved to: {SAVED_MODEL_PATH}")
