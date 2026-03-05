# =============================================================
# model.py — Deep Learning Model (EfficientNet-B0)
# We use Transfer Learning — a pretrained model fine-tuned
# on our retinal disease dataset.
# =============================================================

import torch
import torch.nn as nn
from torchvision import models
from config import *


# ─────────────────────────────────────────────────────────────
# WHAT IS TRANSFER LEARNING?
# Instead of training from scratch, we take EfficientNet-B0
# which is already trained on 1 million ImageNet images.
# We replace its final layer to output 45 disease predictions.
# This saves time and gives much better results!
# ─────────────────────────────────────────────────────────────

def build_model():
    """
    Builds and returns the EfficientNet-B0 model adapted
    for multi-label retinal disease classification.
    """

    # ── Load pretrained EfficientNet-B0 ──────────────────────
    model = models.efficientnet_b0(weights='IMAGENET1K_V1')

    # ── Freeze backbone (optional) ────────────────────────────
    # We'll fine-tune the entire network (FREEZE_BACKBONE=False)
    # so all layers will be updated during training
    if FREEZE_BACKBONE:
        for param in model.parameters():
            param.requires_grad = False

    # ── Replace the final classifier layer ───────────────────
    # Original EfficientNet-B0 outputs 1000 classes (ImageNet)
    # We replace it to output NUM_CLASSES (45 diseases)
    in_features = model.classifier[1].in_features  # 1280

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),                    # prevent overfitting
        nn.Linear(in_features, 512),          # intermediate layer
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, NUM_CLASSES),          # 45 disease outputs
        # NOTE: No sigmoid here — BCEWithLogitsLoss handles it
    )

    return model


# ─────────────────────────────────────────────────────────────
# QUICK TEST — run this file directly to verify
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Building model...")
    model = build_model()

    # Move model to GPU
    device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"  Model loaded on : {device}")

    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel()
                           for p in model.parameters() if p.requires_grad)
    print(f"  Total params    : {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")

    # Test with a dummy batch
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    output = model(dummy_input)
    print(f"  Input shape     : {dummy_input.shape}")
    print(f"  Output shape    : {output.shape}")   # should be [2, 45]
    print(f"\n Model test passed!")
