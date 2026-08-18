import os
import io
import numpy as np
import tensorflow as tf
from PIL import Image

# -----------------------------------------------------------------------------
# EXPERIMENTAL CONFIGURATION
# -----------------------------------------------------------------------------
# IMG_H and IMG_W define the common spatial resolution used before the image is
# reduced for JPEG source coding. PRE_JPEG_H and PRE_JPEG_W specify the compact
# representation transmitted by the conventional communication baseline.
IMG_H, IMG_W = 256, 512
PRE_JPEG_H, PRE_JPEG_W = 64, 128

NUM_SYMBOLS = 1024


import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
from paths import load_paths

_paths = load_paths()
PATH_VAL_IMG = _paths["val_img"]

# Candidate square-QAM orders. This initial study evaluates only whether the
# corresponding uncoded payload can contain a valid JPEG representation.
TEST_QAM_LIST = [4, 16, 64, 256, 1024, 4096]

MAX_TEST_SAMPLES = 20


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


def jpeg_compress_to_target_bytes(np_img_uint8, target_bytes):


    pil_img = Image.fromarray(np_img_uint8).convert("RGB")

    low, high = 1, 95
    best_bytes = None

    while low <= high:
        mid = (low + high) // 2

        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=mid)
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


def jpeg_decode_success(jpeg_bytes):

    if jpeg_bytes is None:
        return False

    try:
        img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        _ = np.array(img)
        return True
    except Exception:
        return False


def run_feasibility_check():
    image_paths = collect_images(PATH_VAL_IMG)
    test_paths = image_paths[:MAX_TEST_SAMPLES]

    print("\n===== CLEAN JPEG-QAM FEASIBILITY CHECK =====")
    print(f"Testing images : {len(test_paths)}")
    print(f"Symbol budget  : {NUM_SYMBOLS}")
    print(f"Pre-JPEG size  : {PRE_JPEG_H}x{PRE_JPEG_W}\n")

    for qam_order in TEST_QAM_LIST:
        bits_per_sym = int(np.log2(qam_order))
        target_bits = NUM_SYMBOLS * bits_per_sym
        target_bytes = target_bits // 8

        success = 0
        fail = 0

        for img_p in test_paths:
            raw = tf.io.read_file(img_p)
            tensor = tf.image.decode_png(raw, 3)
            resized = tf.image.resize(tensor, (IMG_H, IMG_W))
            np_img = np.array(tf.cast(resized, tf.uint8))

            small_img = Image.fromarray(np_img).resize((PRE_JPEG_W, PRE_JPEG_H))
            small_img = np.array(small_img)

            jpeg_bytes = jpeg_compress_to_target_bytes(
                small_img,
                target_bytes=target_bytes
            )

            if jpeg_decode_success(jpeg_bytes):
                success += 1
            else:
                fail += 1

        print(
            f"{qam_order:>4}-QAM | "
            f"bits/symbol={bits_per_sym:>2} | "
            f"JPEG bytes={target_bytes:>4} | "
            f"Success={success:>2}/{len(test_paths)} | "
            f"Fail={fail:>2}/{len(test_paths)}"
        )


if __name__ == "__main__":
    run_feasibility_check()