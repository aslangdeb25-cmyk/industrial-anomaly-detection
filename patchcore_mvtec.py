
import os
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt

from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.feature_extraction import create_feature_extractor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent

IMAGE_SIZE = 256
BATCH_SIZE = 8

PATCHES_PER_IMAGE = 100
MAX_MEMORY_BANK = 5000

SEED = 42

DEVICE = torch.device("cpu")

MODEL_DIR = ROOT / "patchcore_models"
RESULT_DIR = ROOT / "patchcore_results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# =========================================================
# 2. LOAD PRETRAINED RESNET18
# =========================================================

print("Loading pretrained ResNet18...")

weights = ResNet18_Weights.DEFAULT

backbone = resnet18(weights=weights)

feature_extractor = create_feature_extractor(
    backbone,
    return_nodes={
        "layer2": "layer2",
        "layer3": "layer3"
    }
)

feature_extractor = feature_extractor.to(DEVICE)
feature_extractor.eval()

print("ResNet18 loaded successfully!")


# =========================================================
# 3. IMAGE PREPROCESSING
# =========================================================

def load_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image = np.asarray(image, dtype=np.float32) / 255.0

    image = torch.from_numpy(image).permute(2, 0, 1)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = (image - mean) / std

    return image


# =========================================================
# 4. EXTRACT PATCH FEATURES
# =========================================================

@torch.inference_mode()
def extract_features(batch):

    batch = batch.to(DEVICE)

    features = feature_extractor(batch)

    feature2 = features["layer2"]
    feature3 = features["layer3"]

    feature3 = F.interpolate(
        feature3,
        size=feature2.shape[-2:],
        mode="bilinear",
        align_corners=False
    )

    combined = torch.cat(
        [feature2, feature3],
        dim=1
    )

    # Shape: batch x patches x feature dimensions
    combined = combined.permute(0, 2, 3, 1)

    combined = combined.reshape(
        combined.shape[0],
        -1,
        combined.shape[-1]
    )

    return combined.cpu().numpy().astype(np.float32)


# =========================================================
# 5. FIND ALL 15 CATEGORIES
# =========================================================

def find_categories():

    categories = []

    for folder in sorted(ROOT.iterdir()):

        if not folder.is_dir():
            continue

        if folder.name in [
            "patchcore_models",
            "patchcore_results",
            "__pycache__"
        ]:
            continue

        if (
            (folder / "train" / "good").is_dir()
            and (folder / "test").is_dir()
        ):
            categories.append(folder.name)

    if not categories:
        raise RuntimeError(
            "No MVTec categories found. Check your dataset folder."
        )

    return categories


# =========================================================
# 6. BUILD NORMAL MEMORY BANK
# =========================================================

def train_category(category):

    print("\n" + "=" * 55)
    print("TRAINING CATEGORY:", category)
    print("=" * 55)

    train_folder = ROOT / category / "train" / "good"

    image_paths = sorted([
        p for p in train_folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ])

    if not image_paths:
        raise RuntimeError(
            f"No training images found in {train_folder}"
        )

    sampled_features = []

    for start in tqdm(
        range(0, len(image_paths), BATCH_SIZE),
        desc=f"Extracting {category}"
    ):

        paths = image_paths[start:start + BATCH_SIZE]

        images = []

        for path in paths:

            try:
                images.append(load_image(path))

            except Exception as error:
                print("Skipping image:", path, error)

        if not images:
            continue

        batch = torch.stack(images)

        features = extract_features(batch)

        for image_features in features:

            count = min(
                PATCHES_PER_IMAGE,
                len(image_features)
            )

            indices = np.random.choice(
                len(image_features),
                size=count,
                replace=False
            )

            sampled_features.append(
                image_features[indices]
            )

    if not sampled_features:
        raise RuntimeError(
            f"No features extracted for {category}"
        )

    memory_bank = np.concatenate(
        sampled_features,
        axis=0
    )

    # Random coreset approximation to control RAM usage
    if len(memory_bank) > MAX_MEMORY_BANK:

        indices = np.random.choice(
            len(memory_bank),
            size=MAX_MEMORY_BANK,
            replace=False
        )

        memory_bank = memory_bank[indices]

    save_path = MODEL_DIR / f"{category}_memory.npy"

    np.save(save_path, memory_bank)

    print("Training completed:", category)
    print("Memory bank shape:", memory_bank.shape)
    print("Saved:", save_path)


# =========================================================
# 7. LOAD MEMORY BANK AND BUILD NEAREST NEIGHBOR MODEL
# =========================================================

def load_detector(category):

    memory_path = MODEL_DIR / f"{category}_memory.npy"

    if not memory_path.exists():

        raise FileNotFoundError(
            f"Memory bank missing for {category}. "
            "Run training first."
        )

    memory_bank = np.load(
        memory_path,
        allow_pickle=False
    )

    detector = NearestNeighbors(
        n_neighbors=1,
        algorithm="auto",
        metric="euclidean",
        n_jobs=-1
    )

    detector.fit(memory_bank)

    return detector


# =========================================================
# 8. PREDICT ANOMALY MAP
# =========================================================

def predict_image(image_path, detector):

    image = load_image(image_path).unsqueeze(0)

    features = extract_features(image)

    features = features[0]

    distances, _ = detector.kneighbors(
        features,
        return_distance=True
    )

    small_map = distances.reshape(32, 32)

    score_tensor = torch.from_numpy(
        small_map.astype(np.float32)
    ).view(1, 1, 32, 32)

    anomaly_map = F.interpolate(
        score_tensor,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False
    )[0, 0].numpy()

    image_score = float(anomaly_map.max())

    return anomaly_map, image_score


# =========================================================
# 9. LOAD GROUND TRUTH MASK
# =========================================================

def load_ground_truth(category, defect, image_path):

    if defect == "good":

        return np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8
        )

    mask_path = (
        ROOT
        / category
        / "ground_truth"
        / defect
        / f"{image_path.stem}_mask.png"
    )

    if not mask_path.exists():

        print("Warning: Missing mask:", mask_path)

        return None

    mask = Image.open(mask_path).convert("L")

    mask = mask.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.NEAREST
    )

    return (
        np.asarray(mask, dtype=np.uint8) > 0
    ).astype(np.uint8)


# =========================================================
# 10. SAVE ANOMALY VISUALIZATION
# =========================================================

def save_visualization(image_path, anomaly_map, category):

    original = Image.open(image_path).convert("RGB")

    original = original.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    output_folder = RESULT_DIR / category

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_folder /
        f"{image_path.stem}_heatmap.png"
    )

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(original)
    plt.imshow(
        anomaly_map,
        cmap="jet",
        alpha=0.5
    )
    plt.title("PatchCore Anomaly Map")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()


# =========================================================
# 11. EVALUATE ONE CATEGORY
# =========================================================

def evaluate_category(category):

    print("\n" + "=" * 55)
    print("EVALUATING:", category)
    print("=" * 55)

    detector = load_detector(category)

    test_folder = ROOT / category / "test"

    image_scores = []
    image_labels = []

    pixel_scores = []
    pixel_labels = []

    best_score = -1
    best_image = None
    best_map = None

    for defect_folder in sorted(test_folder.iterdir()):

        if not defect_folder.is_dir():
            continue

        defect = defect_folder.name

        image_paths = sorted([
            p for p in defect_folder.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        for image_path in tqdm(
            image_paths,
            desc=f"{category}/{defect}"
        ):

            try:

                anomaly_map, score = predict_image(
                    image_path,
                    detector
                )

                mask = load_ground_truth(
                    category,
                    defect,
                    image_path
                )

                image_scores.append(score)

                image_labels.append(
                    0 if defect == "good" else 1
                )

                if mask is not None:

                    # Sample pixels to limit RAM usage
                    flat_scores = anomaly_map.ravel()
                    flat_labels = mask.ravel()

                    positive = np.where(flat_labels == 1)[0]
                    negative = np.where(flat_labels == 0)[0]

                    rng = np.random.default_rng(SEED)

                    if len(positive) > 2500:
                        positive = rng.choice(
                            positive, 2500, replace=False
                        )

                    if len(negative) > 2500:
                        negative = rng.choice(
                            negative, 2500, replace=False
                        )

                    selected = np.concatenate([
                        positive,
                        negative
                    ])

                    pixel_scores.append(
                        flat_scores[selected]
                    )

                    pixel_labels.append(
                        flat_labels[selected]
                    )

                if score > best_score:

                    best_score = score
                    best_image = image_path
                    best_map = anomaly_map

            except Exception as error:

                print(
                    "\nError processing:",
                    image_path,
                    error
                )

    # Image-level AUROC
    if len(set(image_labels)) == 2:

        image_auc = roc_auc_score(
            image_labels,
            image_scores
        )

        print(
            f"Image AUROC: {image_auc:.4f}"
        )

    else:

        print("Image AUROC: Not available")

    # Pixel-level AUROC
    if pixel_scores:

        all_pixel_scores = np.concatenate(
            pixel_scores
        )

        all_pixel_labels = np.concatenate(
            pixel_labels
        )

        if len(np.unique(all_pixel_labels)) == 2:

            pixel_auc = roc_auc_score(
                all_pixel_labels,
                all_pixel_scores
            )

            print(
                f"Pixel AUROC (sampled): {pixel_auc:.4f}"
            )

        else:

            print("Pixel AUROC: Not available")

    # Save highest-scoring image visualization
    if best_image is not None:

        save_visualization(
            best_image,
            best_map,
            category
        )

        print("Highest-scoring image:", best_image.name)

    print("Evaluation completed:", category)


# =========================================================
# 12. MAIN EXECUTION
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "both"],
        default="both"
    )

    args = parser.parse_args()

    categories = find_categories()

    print("\nMVTec categories found:", len(categories))

    for category in categories:
        print("-", category)

    print("\nDevice:", DEVICE)
    print("Image size:", IMAGE_SIZE)

    if args.mode in ["train", "both"]:

        for category in categories:

            train_category(category)

    if args.mode in ["evaluate", "both"]:

        for category in categories:

            evaluate_category(category)

    print("\n" + "=" * 55)
    print("PATCHCORE PROJECT COMPLETED!")
    print("=" * 55)


if __name__ == "__main__":
    main()
