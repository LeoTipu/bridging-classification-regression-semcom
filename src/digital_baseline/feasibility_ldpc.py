
import os
import io
import numpy as np
from PIL import Image

# -----------------------------------------------------------------------------
# EXPERIMENTAL CONFIGURATION
# -----------------------------------------------------------------------------
# The original image is evaluated at 256 × 512 pixels and compressed from a
# reduced 64 × 128 RGB representation to fit the communication payload.
IMG_H, IMG_W = 256, 512
PRE_JPEG_H, PRE_JPEG_W = 64, 128

NUM_SYMBOLS = 1024

BP_MAX_ITER = 30
LDPC_ROW_WEIGHT = 3

LDPC_SEED = 1234

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
from paths import load_paths

_paths = load_paths()
PATH_VAL_IMG = _paths["val_img"]

# Feasibility search space. Each QAM order is combined with every candidate
# coding rate and SNR value to determine viable adaptive operating points.
TEST_QAM_LIST = [16, 64, 256, 1024, 4096]
TEST_RATE_LIST = [1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 5 / 6, 7 / 8]
TEST_SNR_LIST = [0, 10, 15, 20, 25]

# Number of validation images used to estimate configuration success rates.
MAX_TEST_SAMPLES = 500


def collect_images(img_root):

    images = []
    for city in sorted(os.listdir(img_root)):
        img_dir = os.path.join(img_root, city)
        if not os.path.isdir(img_dir):
            continue

        for f in sorted(os.listdir(img_dir)):
            if f.endswith("_leftImg8bit.png"):
                images.append(os.path.join(img_dir, f))

    return images


def load_original_image_uint8(img_p):

    img = Image.open(img_p).convert("RGB")
    img = img.resize((IMG_W, IMG_H))
    return np.array(img, dtype=np.uint8)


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
        Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        return True
    except Exception:
        return False


def bytes_to_bits(byte_data):

    bits = []
    for byte in byte_data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return np.array(bits, dtype=np.int8)


def bits_to_bytes(bits):

    byte_list = []
    for i in range(0, len(bits), 8):
        val = 0
        for b in bits[i:i + 8]:
            val = (val << 1) | int(b)
        byte_list.append(val)
    return bytes(byte_list)


def make_ldpc_structure(n_bits, rate, row_weight=3, seed=1234):

    k_bits = int(n_bits * rate)
    k_bits = (k_bits // 8) * 8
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
    """Generate the systematic codeword [u | p].

    Each parity bit is the modulo-two sum of the information bits connected to its
    parity-check equation.
    """
    parity = np.zeros(ldpc["m"], dtype=np.int8)

    for r, cols in enumerate(ldpc["row_to_data"]):
        parity[r] = np.sum(info_bits[cols]) % 2

    return np.concatenate([info_bits, parity]).astype(np.int8)


def ldpc_syndrome(bits, ldpc):
    """Evaluate all parity-check equations for a candidate codeword.

    A zero syndrome indicates that the candidate satisfies the constructed code
    constraints.
    """
    k = ldpc["k"]
    syndrome = np.zeros(ldpc["m"], dtype=np.int8)

    for r, cols in enumerate(ldpc["row_to_data"]):
        syndrome[r] = (np.sum(bits[cols]) + bits[k + r]) % 2

    return syndrome


def ldpc_decode_min_sum(llr, ldpc, max_iter=30):
    """Decode channel LLRs with iterative min-sum message passing.

    Check-node and variable-node messages are updated for at most max_iter
    iterations. Decoding terminates early when the hard decision has zero syndrome.
    Only the systematic information portion is returned to the source decoder.
    """
    n, k, m = ldpc["n"], ldpc["k"], ldpc["m"]
    row_to_data = ldpc["row_to_data"]
    var_to_checks = ldpc["var_to_checks"]

    q = {}
    rmsg = {}

    for check in range(m):
        vars_in_check = list(row_to_data[check]) + [k + check]
        for v in vars_in_check:
            q[(v, check)] = llr[v]
            rmsg[(check, v)] = 0.0

    hard = np.zeros(n, dtype=np.int8)

    for _ in range(max_iter):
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

        posterior = np.array(llr, dtype=np.float64)

        for v in range(n):
            for check in var_to_checks[v]:
                posterior[v] += rmsg[(check, v)]

        hard = (posterior < 0).astype(np.int8)

        if np.sum(ldpc_syndrome(hard, ldpc)) == 0:
            return hard[:k], True

        for v in range(n):
            for check in var_to_checks[v]:
                q[(v, check)] = posterior[v] - rmsg[(check, v)]

    return hard[:k], np.sum(ldpc_syndrome(hard, ldpc)) == 0


def gray_code(n):
    """Return the binary-reflected Gray-code label of an integer index.

    Gray labeling reduces the number of differing bits between adjacent QAM
    constellation points.
    """
    return n ^ (n >> 1)


def build_square_qam(order):
    """Construct a normalized Gray-labeled square-QAM constellation.

    The in-phase and quadrature axes use equally spaced odd-amplitude levels. The
    constellation is normalized to unit average symbol energy, which permits a
    consistent complex-AWGN variance definition across modulation orders.
    """
    bits = int(np.log2(order))
    side = int(np.sqrt(order))
    bits_axis = bits // 2

    levels = np.arange(-(side - 1), side, 2)

    mapping = {}
    for i in range(side):
        for q in range(side):
            gi = gray_code(i)
            gq = gray_code(q)
            label = (gi << bits_axis) | gq
            mapping[label] = complex(levels[i], levels[q])

    avg_power = np.mean([abs(p) ** 2 for p in mapping.values()])
    norm = np.sqrt(avg_power)

    mapping = {label: point / norm for label, point in mapping.items()}
    points = np.array(list(mapping.values()), dtype=np.complex128)
    labels = np.array(list(mapping.keys()), dtype=np.int32)

    return mapping, points, labels


def qam_modulate(bits, qam_map, bits_per_sym, coded_bits):
    """Map consecutive coded-bit groups to complex QAM symbols.

    Exactly log2(M) coded bits are assigned to each symbol, where M is the selected
    QAM order.
    """
    symbols = []

    for i in range(0, coded_bits, bits_per_sym):
        val = 0
        for b in bits[i:i + bits_per_sym]:
            val = (val << 1) | int(b)
        symbols.append(qam_map[val])

    return np.array(symbols, dtype=np.complex128)


def awgn_channel(symbols, snr_db):

    snr_linear = 10 ** (snr_db / 10)
    noise_var = 1.0 / snr_linear
    noise_std = np.sqrt(noise_var / 2)

    noise = noise_std * (
            np.random.randn(*symbols.shape) +
            1j * np.random.randn(*symbols.shape)
    )

    return symbols + noise, noise_var


def qam_llr(received_symbols, noise_var, qam_points, qam_labels, bits_per_sym):

    label_bits = np.array([
        [(label >> shift) & 1 for shift in range(bits_per_sym - 1, -1, -1)]
        for label in qam_labels
    ])

    llrs = []

    for y in received_symbols:
        dist = np.abs(y - qam_points) ** 2

        for b in range(bits_per_sym):
            d0 = np.min(dist[label_bits[:, b] == 0])
            d1 = np.min(dist[label_bits[:, b] == 1])
            llrs.append((d1 - d0) / (noise_var + 1e-12))

    return np.array(llrs, dtype=np.float64)


def pipeline_success(np_img_uint8, snr_db, qam_order, ldpc):
    """Execute one complete feasibility transmission for a source image.

    The function returns success only when JPEG construction, channel decoding, and
    JPEG validity checking all complete successfully.
    """
    bits_per_sym = int(np.log2(qam_order))
    coded_bits = NUM_SYMBOLS * bits_per_sym

    small_img = Image.fromarray(np_img_uint8).resize((PRE_JPEG_W, PRE_JPEG_H))
    small_img = np.array(small_img)

    target_bytes = ldpc["k"] // 8
    jpeg_bytes = jpeg_compress_to_target_bytes(small_img, target_bytes)

    if jpeg_bytes is None:
        return False

    info_bits = bytes_to_bits(jpeg_bytes)

    if len(info_bits) != ldpc["k"]:
        return False

    coded = ldpc_encode(info_bits, ldpc)

    qam_map, qam_points, qam_labels = build_square_qam(qam_order)

    symbols = qam_modulate(coded, qam_map, bits_per_sym, coded_bits)

    rx_symbols, noise_var = awgn_channel(symbols, snr_db)

    llr = qam_llr(rx_symbols, noise_var, qam_points, qam_labels, bits_per_sym)

    decoded_bits, ok = ldpc_decode_min_sum(llr, ldpc, BP_MAX_ITER)

    if not ok:
        return False

    recovered_bytes = bits_to_bytes(decoded_bits)

    return jpeg_decompress(recovered_bytes)


def quick_feasibility_check():
    """Search QAM-order, coding-rate, and SNR combinations for feasible transport.

    A configuration is counted as successful when channel decoding converges and
    the recovered byte stream can be interpreted as a JPEG image.
    """
    image_paths = collect_images(PATH_VAL_IMG)
    test_paths = image_paths[:MAX_TEST_SAMPLES]

    print("\n===== QUICK QAM/RATE FEASIBILITY CHECK =====")
    print(f"Testing first {len(test_paths)} images\n")

    for snr_db in TEST_SNR_LIST:
        print(f"\n========== SNR = {snr_db} dB ==========")

        for qam_order in TEST_QAM_LIST:
            bits_per_sym = int(np.log2(qam_order))
            coded_bits = NUM_SYMBOLS * bits_per_sym

            print(f"\n--- {qam_order}-QAM | coded bits = {coded_bits} ---")

            for rate in TEST_RATE_LIST:
                ldpc = make_ldpc_structure(
                    n_bits=coded_bits,
                    rate=rate,
                    row_weight=LDPC_ROW_WEIGHT,
                    seed=LDPC_SEED
                )

                fail = 0
                total = len(test_paths)

                for img_p in test_paths:
                    np_img = load_original_image_uint8(img_p)

                    ok = pipeline_success(
                        np_img,
                        snr_db,
                        qam_order,
                        ldpc
                    )

                    if not ok:
                        fail += 1

                success = (total - fail) / total

                print(
                    f"Rate={ldpc['rate']:.4f} | "
                    f"JPEG bytes={ldpc['k'] // 8:4d} | "
                    f"Fail={fail:2d}/{total} | "
                    f"Success={success * 100:6.2f}%"
                )


if __name__ == "__main__":
    quick_feasibility_check()