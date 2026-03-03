import os
import random
import shutil

# =========================
# SETTINGS (change if needed)
# =========================
TRAIN_REAL_LIMIT = 10000
TRAIN_FAKE_LIMIT = 10000
TEST_REAL_LIMIT = 2000
TEST_FAKE_LIMIT = 2000

# =========================
# Helper Function
# =========================
def copy_limited(src_folder, dst_folder, limit):
    os.makedirs(dst_folder, exist_ok=True)

    files = os.listdir(src_folder)
    random.shuffle(files)

    selected = files[:limit]

    for file in selected:
        src_path = os.path.join(src_folder, file)
        dst_path = os.path.join(dst_folder, file)

        if os.path.isfile(src_path):
            shutil.copy2(src_path, dst_path)

    print(f"Copied {len(selected)} images from {src_folder}")

# =========================
# Create new dataset
# =========================

# Train
copy_limited("train/REAL", "train_small/REAL", TRAIN_REAL_LIMIT)
copy_limited("train/FAKE", "train_small/FAKE", TRAIN_FAKE_LIMIT)

# Test
copy_limited("test/REAL", "test_small/REAL", TEST_REAL_LIMIT)
copy_limited("test/FAKE", "test_small/FAKE", TEST_FAKE_LIMIT)

print("\n✅ Small dataset created successfully!")