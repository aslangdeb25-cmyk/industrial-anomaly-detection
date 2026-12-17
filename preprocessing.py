
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =====================================
# 1. DATASET PATH
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "bottle")

categories = [
    "good",
    "broken_large",
    "broken_small",
    "contamination"
]

# =====================================
# 2. DISPLAY TRAINING IMAGE
# =====================================

train_path = os.path.join(DATASET_PATH, "train", "good")

train_images = sorted(os.listdir(train_path))

print("Total training images:", len(train_images))

image_path = os.path.join(train_path, train_images[0])

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Training image not found")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(6, 6))
plt.imshow(image)
plt.title("Normal Bottle Image")
plt.axis("off")
plt.show()

# =====================================
# 3. DISPLAY TEST CATEGORIES
# =====================================

plt.figure(figsize=(12, 8))

for i, category in enumerate(categories):

    image_folder = os.path.join(
        DATASET_PATH, "test", category
    )

    images = sorted(os.listdir(image_folder))

    image_path = os.path.join(image_folder, images[0])

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(image_path)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.subplot(2, 2, i + 1)
    plt.imshow(image)
    plt.title(category)
    plt.axis("off")

plt.tight_layout()
plt.show()

# =====================================
# 4. LOAD GROUND TRUTH MASK
# =====================================

mask_folder = os.path.join(
    DATASET_PATH,
    "ground_truth",
    "broken_large"
)

mask_files = sorted(
    [f for f in os.listdir(mask_folder) if f.endswith("_mask.png")]
)

if not mask_files:
    raise FileNotFoundError("No ground truth masks found")

mask_path = os.path.join(mask_folder, mask_files[0])

mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

if mask is None:
    raise FileNotFoundError(mask_path)

print("Mask loaded:", mask is not None)
print("Mask shape:", mask.shape)

plt.figure(figsize=(6, 6))
plt.imshow(mask, cmap="gray")
plt.title("Broken Large - Ground Truth Mask")
plt.axis("off")
plt.show()

# =====================================
# 5. ORIGINAL IMAGE AND DEFECT MASK
# =====================================

image_folder = os.path.join(
    DATASET_PATH,
    "test",
    "broken_large"
)

# Match image filename with mask filename
image_name = mask_files[0].replace("_mask.png", ".png")

image_path = os.path.join(image_folder, image_name)

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Resize mask if necessary
mask_resized = cv2.resize(
    mask,
    (image.shape[1], image.shape[0]),
    interpolation=cv2.INTER_NEAREST
)

# Make background transparent
defect_mask = np.ma.masked_where(
    mask_resized == 0,
    mask_resized
)

# =====================================
# 6. DISPLAY DEFECT OVERLAY
# =====================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Defective Bottle")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image)
plt.imshow(defect_mask, cmap="Reds", alpha=0.6)
plt.title("Defect Region Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Preprocessing completed successfully!")
