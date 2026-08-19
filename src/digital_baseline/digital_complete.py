

import os
import io
import math
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
from matplot2tikz import save as tikz_save

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────


IMG_H, IMG_W = 256, 512
NUM_CLASSES = 5
IGNORE_LABEL = 255
MAX_DISP = 126.00391
LABEL_MAP = {7: 1, 8: 2, 11: 3, 26: 4}


NUM_SYMBOLS = 1024


SNR_LIST = [0, 10, 15, 20]

# Operating configurations selected from the preceding feasibility experiment.
# Entries marked skip indicate that no tested configuration was retained for
# final semantic evaluation at that SNR. The remaining entries specify the QAM
# order and nominal coding rate transferred directly from the feasibility study.
CONFIG_BY_SNR = {
    0: {"skip": True},
    10: {"skip": True},
    15: {"qam": 16, "rate": 3 / 4, "skip": False},
    20: {"qam": 16, "rate": 7 / 8, "skip": False},

}

# Source images are reduced to 64 × 128 before JPEG compression. The allowed
# JPEG payload is determined by the information dimension k of the selected code.
PRE_JPEG_H, PRE_JPEG_W = 64, 128

# Channel-code settings are intentionally identical to the feasibility script so
# that the selected configurations are evaluated under the same assumptions.
BP_MAX_ITER = 30
LDPC_ROW_WEIGHT = 3
LDPC_SEED = 1234

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
from paths import load_paths

_paths = load_paths()
PATH_VAL_IMG = _paths["val_img"]
PATH_SEG_VAL_LBL = _paths["val_seg"]
PATH_DEP_VAL_LBL = _paths["val_depth"]

# Saved multi-task semantic model evaluated with reconstructed RGB images.
# Produced by src/digital_baseline/train_channel1024_model.py
MODEL_PATH = _paths["saved_model_path"]


OUTPUT_DIR = "results_ldpc_adaptive"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# CUSTOM LAYERS FROM TRAINING MODEL
# ─────────────────────────────────────────────

class PowerNormalization(tf.keras.layers.Layer):
    """Normalize each learned channel vector to unit average real-valued power.

This class is required when loading the previously trained semantic model."""

    def call(self, x):
        """Apply the layer operation using the training-state behavior defined during model development.
        """
        power = tf.reduce_mean(tf.square(x), axis=-1, keepdims=True)
        return x / tf.sqrt(power + 1e-8)


class AWGNLayer(tf.keras.layers.Layer):


    def __init__(self, snr_db=0.0, **kwargs):
        super().__init__(**kwargs)
        self.snr_db = snr_db

    def call(self, x, training=None):
        """Apply the layer operation using the training-state behavior defined during model development.
        """
        if training:
            signal_power = tf.reduce_mean(tf.square(x), axis=-1, keepdims=True)
            snr_linear = 10.0 ** (self.snr_db / 10.0)
            noise_power = signal_power / snr_linear
            noise_std = tf.sqrt(noise_power + 1e-8)
            noise = tf.random.normal(tf.shape(x), mean=0.0, stddev=1.0)
            return x + noise_std * noise

        return x


# ─────────────────────────────────────────────
# LABEL HELPERS
# ─────────────────────────────────────────────

def remap_labels(lbl):

    out = tf.zeros_like(lbl, tf.int32)

    for k, v in LABEL_MAP.items():
        out = tf.where(lbl == k, v, out)

    out = tf.where(lbl == IGNORE_LABEL, IGNORE_LABEL, out)
    return out


def building_binary_mask(seg):

    building = tf.cast(seg == 3, tf.float32)

    building = tf.where(
        seg == IGNORE_LABEL,
        tf.cast(IGNORE_LABEL, tf.float32),
        building
    )

    return building


# ─────────────────────────────────────────────
# JPEG COMPRESSION
# ─────────────────────────────────────────────

def jpeg_compress_to_target_bytes(np_img_uint8, target_bytes):

    pil_img = Image.fromarray(np_img_uint8).convert("RGB")

    low, high = 1, 95
    best_bytes = None

    while low <= high:
        mid = (low + high) // 2

        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=mid, optimize=True)
        compressed = buf.getvalue()

        if len(compressed) <= target_bytes:
            best_bytes = compressed
            low = mid + 1
        else:
            high = mid - 1

    if best_bytes is None:
        return None

    if len(best_bytes) < target_bytes:
        best_bytes += b"\x00" * (target_bytes - len(best_bytes))

    return best_bytes


def jpeg_decompress(jpeg_bytes):

    try:
        img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        return np.array(img), True
    except Exception:
        return None, False


# ─────────────────────────────────────────────
# BIT HELPERS
# ─────────────────────────────────────────────

def bytes_to_bits(byte_data):
    """Convert a byte stream to a most-significant-bit-first binary array.

    The deterministic ordering is preserved throughout channel encoding and QAM
    label construction.
    """
    bits = []

    for byte in byte_data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)

    return np.array(bits, dtype=np.int8)


def bits_to_bytes(bits):
    """Reconstruct bytes from a most-significant-bit-first binary sequence.

    The information length is byte aligned when the code structure is created.
    """
    bits = np.array(bits, dtype=np.int8)

    byte_list = []

    for i in range(0, len(bits), 8):
        val = 0

        for b in bits[i:i + 8]:
            val = (val << 1) | int(b)

        byte_list.append(val)

    return bytes(byte_list)




def make_ldpc_structure(n_bits, rate, row_weight=3, seed=1234):
    """Construct the sparse systematic parity-check structure H = [A | I].

    The codeword contains k information bits followed by m parity bits. Each parity
    equation combines a fixed number of information bits with one corresponding
    parity bit. The information dimension is rounded down to a multiple of eight
    so that the source payload remains byte aligned.
    """
    k_bits = int(n_bits * rate)
    k_bits = (k_bits // 8) * 8  # keep byte aligned
    m_bits = n_bits - k_bits

    rng = np.random.default_rng(seed + int(rate * 1000))

    row_to_data = []
    var_to_checks = [[] for _ in range(n_bits)]

    for r in range(m_bits):
        data_idx = rng.choice(k_bits, size=row_weight, replace=False)
        data_idx = np.array(data_idx, dtype=np.int32)

        row_to_data.append(data_idx)

        for v in data_idx:
            var_to_checks[v].append(r)

        parity_var = k_bits + r
        var_to_checks[parity_var].append(r)

    return {
        "n": n_bits,
        "k": k_bits,
        "m": m_bits,
        "row_to_data": row_to_data,
        "var_to_checks": var_to_checks,
        "rate": k_bits / n_bits,
    }


def ldpc_encode(info_bits, ldpc):

    k = ldpc["k"]
    m = ldpc["m"]
    row_to_data = ldpc["row_to_data"]

    assert len(info_bits) == k

    parity = np.zeros(m, dtype=np.int8)

    for r, cols in enumerate(row_to_data):
        parity[r] = np.sum(info_bits[cols]) % 2

    codeword = np.concatenate([info_bits, parity]).astype(np.int8)
    return codeword


def ldpc_syndrome(bits, ldpc):

    k = ldpc["k"]
    m = ldpc["m"]
    row_to_data = ldpc["row_to_data"]

    syndrome = np.zeros(m, dtype=np.int8)

    for r, cols in enumerate(row_to_data):
        s = np.sum(bits[cols]) + bits[k + r]
        syndrome[r] = s % 2

    return syndrome


def ldpc_decode_min_sum(llr, ldpc, max_iter=30):

    n = ldpc["n"]
    k = ldpc["k"]
    m = ldpc["m"]
    row_to_data = ldpc["row_to_data"]
    var_to_checks = ldpc["var_to_checks"]

    # Messages
    q = {}
    rmsg = {}

    for check in range(m):
        vars_in_check = list(row_to_data[check]) + [k + check]

        for v in vars_in_check:
            q[(v, check)] = llr[v]
            rmsg[(check, v)] = 0.0

    hard = np.zeros(n, dtype=np.int8)

    for _ in range(max_iter):

        # Check node update
        for check in range(m):
            vars_in_check = list(row_to_data[check]) + [k + check]

            values = np.array([q[(v, check)] for v in vars_in_check])
            signs = np.sign(values)
            signs[signs == 0] = 1
            abs_vals = np.abs(values)

            total_sign = np.prod(signs)

            min1_idx = np.argmin(abs_vals)
            min1 = abs_vals[min1_idx]

            temp = abs_vals.copy()
            temp[min1_idx] = np.inf
            min2 = np.min(temp)

            for i, v in enumerate(vars_in_check):
                sign_excl = total_sign * signs[i]
                min_excl = min2 if i == min1_idx else min1
                rmsg[(check, v)] = sign_excl * min_excl

        # Variable node update
        posterior = np.array(llr, dtype=np.float64)

        for v in range(n):
            for check in var_to_checks[v]:
                posterior[v] += rmsg[(check, v)]

        hard = (posterior < 0).astype(np.int8)

        syndrome = ldpc_syndrome(hard, ldpc)

        if np.sum(syndrome) == 0:
            return hard[:k], True

        for v in range(n):
            for check in var_to_checks[v]:
                q[(v, check)] = posterior[v] - rmsg[(check, v)]

    syndrome = ldpc_syndrome(hard, ldpc)
    success = np.sum(syndrome) == 0

    return hard[:k], success


# ─────────────────────────────────────────────
# QAM
# ─────────────────────────────────────────────

def gray_code(n):

    return n ^ (n >> 1)


def build_square_qam(order):

    bits = int(np.log2(order))
    side = int(np.sqrt(order))
    bits_axis = bits // 2

    levels = np.arange(-(side - 1), side, 2)

    mapping = {}
    demap = {}
    constellation = []
    labels = []

    for i in range(side):
        for q in range(side):
            gi = gray_code(i)
            gq = gray_code(q)

            label = (gi << bits_axis) | gq
            point = complex(levels[i], levels[q])

            mapping[label] = point
            demap[point] = label

    avg_power = np.mean([abs(p) ** 2 for p in mapping.values()])
    norm = np.sqrt(avg_power)

    norm_mapping = {label: point / norm for label, point in mapping.items()}
    points = np.array(list(norm_mapping.values()), dtype=np.complex128)
    point_labels = np.array(list(norm_mapping.keys()), dtype=np.int32)

    return norm_mapping, points, point_labels


QAM_ORDER = 64
BITS_PER_SYM = int(np.log2(QAM_ORDER))
CODED_BITS = NUM_SYMBOLS * BITS_PER_SYM
QAM_MAP, QAM_POINTS, QAM_LABELS = build_square_qam(QAM_ORDER)


def qam_modulate(bits):

    assert len(bits) == CODED_BITS

    symbols = []

    for i in range(0, CODED_BITS, BITS_PER_SYM):
        val = 0

        for b in bits[i:i + BITS_PER_SYM]:
            val = (val << 1) | int(b)

        symbols.append(QAM_MAP[val])

    assert len(symbols) == NUM_SYMBOLS

    return np.array(symbols, dtype=np.complex128)


def awgn_channel(symbols, snr_db):

    snr_linear = 10 ** (snr_db / 10)
    noise_var_complex = 1.0 / snr_linear

    noise_std = np.sqrt(noise_var_complex / 2)

    noise = noise_std * (
            np.random.randn(*symbols.shape) +
            1j * np.random.randn(*symbols.shape)
    )

    return symbols + noise, noise_var_complex


def qam_llr(received_symbols, noise_var_complex):
    """Compute max-log bit log-likelihood ratios for the received symbols.

    For every bit position, the minimum squared distance to constellation subsets
    labeled with zero and one is compared and scaled by the complex-noise variance.
    """
    llrs = []

    label_bits = np.array([
        [(label >> shift) & 1 for shift in range(BITS_PER_SYM - 1, -1, -1)]
        for label in QAM_LABELS
    ])

    for y in received_symbols:
        dist = np.abs(y - QAM_POINTS) ** 2

        for b in range(BITS_PER_SYM):
            d0 = np.min(dist[label_bits[:, b] == 0])
            d1 = np.min(dist[label_bits[:, b] == 1])

            llr = (d1 - d0) / (noise_var_complex + 1e-12)
            llrs.append(llr)

    return np.array(llrs, dtype=np.float64)


# ─────────────────────────────────────────────
# FULL LDPC + AWGN TRANSMISSION PIPELINE
# ─────────────────────────────────────────────

def full_pipeline_ldpc_awgn(np_img_uint8, snr_db, ldpc):
    """Transmit and reconstruct one image using the selected adaptive configuration.

    The LDPC information dimension determines the JPEG payload. After successful
    channel and JPEG decoding, the reconstructed image is resized to the semantic
    model input resolution.
    """
    k_bits = ldpc["k"]
    target_bytes = k_bits // 8

    small_img = Image.fromarray(np_img_uint8).resize((PRE_JPEG_W, PRE_JPEG_H))
    small_img = np.array(small_img)

    jpeg_bytes = jpeg_compress_to_target_bytes(small_img, target_bytes)

    if jpeg_bytes is None:
        return None, False

    info_bits = bytes_to_bits(jpeg_bytes)

    if len(info_bits) != k_bits:
        return None, False

    coded_bits = ldpc_encode(info_bits, ldpc)

    symbols = qam_modulate(coded_bits)

    rx_symbols, noise_var = awgn_channel(symbols, snr_db)

    llr = qam_llr(rx_symbols, noise_var)

    decoded_info_bits, ldpc_ok = ldpc_decode_min_sum(llr, ldpc, BP_MAX_ITER)

    if not ldpc_ok:
        return None, False

    recovered_bytes = bits_to_bytes(decoded_info_bits)

    reconstructed, jpeg_ok = jpeg_decompress(recovered_bytes)

    if not jpeg_ok:
        return None, False

    reconstructed = Image.fromarray(reconstructed.astype(np.uint8))
    reconstructed = reconstructed.resize((IMG_W, IMG_H))
    reconstructed = np.array(reconstructed)

    return reconstructed, True


# ─────────────────────────────────────────────
# DATASET HELPERS
# ─────────────────────────────────────────────

def collect_pairs(img_root, seg_root, dep_root):

    pairs = []

    for city in sorted(os.listdir(img_root)):
        img_dir = os.path.join(img_root, city)
        seg_dir = os.path.join(seg_root, city)
        dep_dir = os.path.join(dep_root, city)

        if not os.path.isdir(img_dir):
            continue

        for f in sorted(os.listdir(img_dir)):
            if f.endswith("_leftImg8bit.png"):
                img = os.path.join(img_dir, f)
                seg = os.path.join(seg_dir, f.replace("_leftImg8bit.png", "_gtFine_labelIds.png"))
                dep = os.path.join(dep_dir, f.replace("_leftImg8bit.png", "_disparity.png"))

                if os.path.exists(seg) and os.path.exists(dep):
                    pairs.append((img, seg, dep))

    return pairs


def load_labels(seg_p, dep_p):

    seg = tf.image.resize(
        tf.image.decode_png(tf.io.read_file(seg_p), 1),
        (IMG_H, IMG_W),
        method="nearest"
    )

    seg = remap_labels(tf.squeeze(tf.cast(seg, tf.int32), -1))
    building = building_binary_mask(seg)

    dep = tf.image.decode_png(tf.io.read_file(dep_p), 1, dtype=tf.uint16)
    dep = tf.cast(dep, tf.float32) / 256.0 / MAX_DISP
    dep = tf.image.resize(dep, (IMG_H, IMG_W), method="nearest")

    mask = tf.cast(dep > 0, tf.float32)

    return seg, building, dep, mask


def load_original_image_uint8(img_p):
    """Load one RGB image and resize it to the common model input resolution.

    The returned unsigned 8-bit array is used as the source image for JPEG coding.
    """
    raw = tf.io.read_file(img_p)
    tensor = tf.image.decode_png(raw, 3)
    resized = tf.image.resize(tensor, (IMG_H, IMG_W))
    return np.array(tf.cast(resized, tf.uint8))




# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def pixel_accuracy(y_true, y_pred):

    mask = y_true != IGNORE_LABEL
    correct = tf.cast((y_true == y_pred) & mask, tf.float32)
    return tf.reduce_sum(correct) / (tf.reduce_sum(tf.cast(mask, tf.float32)) + 1e-6)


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

    ratio = tf.maximum(
        y_true / (y_pred + 1e-6),
        y_pred / (y_true + 1e-6)
    )

    return tf.reduce_mean(tf.cast(ratio < 1.25, tf.float32))


# ─────────────────────────────────────────────
# EVALUATE RECONSTRUCTED ONLY
# ─────────────────────────────────────────────

def evaluate_reconstructed_snr(model, pairs, snr_db, ldpc):

    pa_list, mi_list = [], []
    bpa_list, bi_list = [], []
    d1_list, mse_list = [], []

    failed_count = 0
    total = len(pairs)

    for idx, (img_p, seg_p, dep_p) in enumerate(pairs):
        print(f"SNR {snr_db:>2} dB | [{idx + 1}/{total}] {os.path.basename(img_p)}")

        seg, build, dep, mask = load_labels(seg_p, dep_p)
        np_img = load_original_image_uint8(img_p)

        reconstructed, ok = full_pipeline_ldpc_awgn(np_img, snr_db, ldpc)

        if not ok:
            failed_count += 1

            pa_list.append(tf.constant(0.0))
            mi_list.append(tf.constant(0.0))
            bpa_list.append(tf.constant(0.0))
            bi_list.append(tf.constant(0.0))
            d1_list.append(tf.constant(0.0))
            mse_list.append(tf.constant(1.0))
            continue

        img = tf.cast(tf.constant(reconstructed), tf.float32) / 255.0
        img = tf.expand_dims(img, 0)

        seg_logits, dep_pred, build_pred = model(img, training=False)

        seg_pred = tf.cast(tf.argmax(seg_logits, -1), tf.int32)[0]
        build_bin = tf.cast(build_pred[..., 0] > 0.5, tf.int32)[0]
        dep_pred = dep_pred[0]

        pa_list.append(pixel_accuracy(seg, seg_pred))
        mi_list.append(mean_iou(seg, seg_pred))
        bpa_list.append(pixel_accuracy(tf.cast(build, tf.int32), build_bin))
        bi_list.append(building_iou(tf.cast(build, tf.int32), build_bin))
        d1_list.append(delta1(dep, dep_pred, mask))
        mse_list.append(depth_mse(dep, dep_pred, mask))

    result = {
        "snr": snr_db,
        "rate": ldpc["rate"],
        "jpeg_bytes": ldpc["k"] // 8,
        "failed": failed_count,
        "total": total,
        "success_rate": (total - failed_count) / total,
        "SegAcc": float(tf.reduce_mean(pa_list)),
        "mIoU": float(tf.reduce_mean(mi_list)),
        "BuildAcc": float(tf.reduce_mean(bpa_list)),
        "BuildIoU": float(tf.reduce_mean(bi_list)),
        "delta1": float(tf.reduce_mean(d1_list)),
        "MSE": float(tf.reduce_mean(mse_list)),
    }

    return result


# ─────────────────────────────────────────────
# SAVE TIKZ
# ─────────────────────────────────────────────

def save_metric_vs_snr(final_results):

    snrs = [r["snr"] for r in final_results]

    metric_keys = ["SegAcc", "mIoU", "BuildAcc", "BuildIoU", "delta1", "MSE", "success_rate"]

    for metric in metric_keys:
        values = [r[metric] for r in final_results]

        plt.figure()
        plt.plot(snrs, values, marker="o")
        plt.xlabel("SNR (dB)")
        plt.ylabel(metric)
        plt.title(f"{metric} vs SNR")
        plt.grid(True)

        tikz_save(os.path.join(OUTPUT_DIR, f"{metric}_vs_snr.tikz"))
        plt.close()

        print(f"Saved: {OUTPUT_DIR}/{metric}_vs_snr.tikz")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("\n===== LDPC + AWGN JPEG TRANSMISSION SUMMARY =====")
    print(f"Output symbols     : {NUM_SYMBOLS}")
    print(f"SNR list           : {SNR_LIST}")
    print(f"Pre-JPEG size      : {PRE_JPEG_H}x{PRE_JPEG_W}")
    print("=================================================\n")

    print("Loading saved model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "PowerNormalization": PowerNormalization,
            "AWGNLayer": AWGNLayer
        }
    )

    print("Model loaded.\n")

    print("Collecting validation pairs...")
    pairs = collect_pairs(PATH_VAL_IMG, PATH_SEG_VAL_LBL, PATH_DEP_VAL_LBL)
    print(f"Found {len(pairs)} samples.\n")



    final_results = []

    for snr_db in SNR_LIST:

        cfg = CONFIG_BY_SNR[snr_db]
        # No feasible communication configuration was identified during the
        # preceding feasibility study for this SNR. Consequently, the communication
        # system is considered to be in outage, and predefined worst-case
        # end-to-end task metrics are assigned without executing the transmission
        # pipeline.

        if cfg["skip"]:  # ← check skip FIRST
            result = {
                "snr": snr_db,
                "qam": "-",
                "rate": 0.0,
                "jpeg_bytes": 0,
                "failed": len(pairs),
                "total": len(pairs),
                "success_rate": 0.0,
                "SegAcc": 0.0,
                "mIoU": 0.0,
                "BuildAcc": 0.0,
                "BuildIoU": 0.0,
                "delta1": 0.0,
                "MSE": 1.0,
            }
            final_results.append(result)
            continue

        qam_order = cfg["qam"]
        rate = cfg["rate"]

        BITS_PER_SYM = int(np.log2(qam_order))
        CODED_BITS = NUM_SYMBOLS * BITS_PER_SYM
        QAM_ORDER = qam_order
        QAM_MAP, QAM_POINTS, QAM_LABELS = build_square_qam(QAM_ORDER)

        ldpc = make_ldpc_structure(
            n_bits=CODED_BITS,
            rate=rate,
            row_weight=LDPC_ROW_WEIGHT,
            seed=LDPC_SEED
        )

        print("\n---------------------------------------------")
        print(f"SNR = {snr_db} dB")
        print(f"QAM = {qam_order}-QAM")
        print(f"LDPC rate = {ldpc['rate']:.4f}")
        print(f"JPEG payload = {ldpc['k'] // 8} bytes")
        print(f"Coded bits = {ldpc['n']}")
        print(f"Output QAM symbols = {NUM_SYMBOLS}")
        print("---------------------------------------------\n")

        result = evaluate_reconstructed_snr(model, pairs, snr_db, ldpc)
        result["qam"] = qam_order

        final_results.append(result)

        print("\n=== Result ===")
        print(f"SNR              : {result['snr']} dB")
        print(f"LDPC rate        : {result['rate']:.4f}")
        print(f"JPEG bytes       : {result['jpeg_bytes']}")
        print(f"Decode failures  : {result['failed']}/{result['total']}")
        print(f"Success rate     : {result['success_rate'] * 100:.2f}%")
        print(f"SegAcc           : {result['SegAcc']:.4f}")
        print(f"mIoU             : {result['mIoU']:.4f}")
        print(f"BuildAcc         : {result['BuildAcc']:.4f}")
        print(f"BuildIoU         : {result['BuildIoU']:.4f}")
        print(f"delta1           : {result['delta1']:.4f}")
        print(f"MSE              : {result['MSE']:.5f}")

    print("\n========== FINAL SUMMARY ==========")
    print(f"{'SNR':>6} {'QAM':>8} {'Rate':>8} {'Bytes':>8} {'Fail':>12} {'Succ%':>8} "
          f"{'SegAcc':>8} {'mIoU':>8} {'BuildAcc':>10} {'BuildIoU':>10} {'delta1':>8} {'MSE':>8}")

    for r in final_results:
        fail_text = f"{r['failed']}/{r['total']}"
        print(f"{r['snr']:>6} {str(r['qam']) + '-QAM':>8} {r['rate']:>8.4f} {r['jpeg_bytes']:>8} {fail_text:>12} "
              f"{r['success_rate'] * 100:>8.2f} "
              f"{r['SegAcc']:>8.4f} {r['mIoU']:>8.4f} {r['BuildAcc']:>10.4f} "
              f"{r['BuildIoU']:>10.4f} {r['delta1']:>8.4f} {r['MSE']:>8.5f}")

    print("\nSaving TikZ plots...")
    save_metric_vs_snr(final_results)

    print("\nDone.")