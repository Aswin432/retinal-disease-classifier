# =============================================================
# dataset.py — Custom Dataset and DataLoader
# This file handles loading images and their labels.
# =============================================================

import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from config import *


# ─────────────────────────────────────────────────────────────
# 1. TRANSFORMS
#    Training   → augmentation (flips, rotation, color jitter)
#    Validation → only resize + normalize (no augmentation)
# ─────────────────────────────────────────────────────────────

# ImageNet mean & std — required because we use pretrained weights
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),       # randomly mirror
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=20),         # slight rotation
    transforms.ColorJitter(
        brightness=0.3, contrast=0.3,
        saturation=0.2, hue=0.1
    ),
    transforms.ToTensor(),                         # [0,255] → [0,1]
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# ─────────────────────────────────────────────────────────────
# 2. CUSTOM DATASET CLASS
# ─────────────────────────────────────────────────────────────

class RetinalDataset(Dataset):
    """
    Custom PyTorch Dataset for retinal fundus images.

    Args:
        csv_path  : path to the labels CSV file
        img_dir   : path to folder containing the images
        transform : torchvision transforms to apply
    """

    def __init__(self, csv_path, img_dir, transform=None):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        # Returns total number of images
        return len(self.df)

    def __getitem__(self, idx):
        # Get image ID and build path
        img_id = self.df.iloc[idx]['ID']
        img_path = os.path.join(self.img_dir, f"{img_id}.png")

        # Load image and convert to RGB
        image = Image.open(img_path).convert('RGB')

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Get labels — all 45 disease columns as a float tensor
        labels = torch.tensor(
            self.df.iloc[idx][DISEASE_CLASSES].values.astype(np.float32)
        )

        return image, labels


# ─────────────────────────────────────────────────────────────
# 3. DATALOADER FUNCTION
# ─────────────────────────────────────────────────────────────

def get_dataloaders():
    """
    Creates and returns train, validation, and test dataloaders.
    """

    # Full training dataset (with augmentation)
    full_dataset = RetinalDataset(
        TRAIN_CSV, TRAIN_IMG_DIR, transform=train_transforms)

    # Split into train (80%) and validation (20%)
    total = len(full_dataset)
    val_size = int(total * VAL_SPLIT)
    train_size = total - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    # Override val transforms — no augmentation for validation
    val_dataset.dataset = RetinalDataset(
        TRAIN_CSV, TRAIN_IMG_DIR, transform=val_transforms)

    # Test dataset
    test_dataset = RetinalDataset(
        TEST_CSV, TEST_IMG_DIR, transform=val_transforms)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    print(f"  Train samples      : {train_size}")
    print(f"  Validation samples : {val_size}")
    print(f"  Test samples       : {len(test_dataset)}")
    print(f"  Batch size         : {BATCH_SIZE}")

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────────
# 4. QUICK TEST — run this file directly to verify it works
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing DataLoader...")
    train_loader, val_loader, test_loader = get_dataloaders()

    # Grab one batch and print its shape
    images, labels = next(iter(train_loader))
    print(f"\n  Image batch shape : {images.shape}")   # [16, 3, 224, 224]
    print(f"  Label batch shape : {labels.shape}")    # [16, 45]
    print(f"\n DataLoader test passed!")
