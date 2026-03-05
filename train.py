# =============================================================
# train.py — Training Loop
# This script trains the model and saves the best weights.
# =============================================================

import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from config import *
from dataset import get_dataloaders
from model import build_model


# ─────────────────────────────────────────────────────────────
# 1. TRAINING FUNCTION (one epoch)
# ─────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0

    for images, labels in tqdm(loader, desc="  Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()               # clear previous gradients
        outputs = model(images)             # forward pass
        loss = criterion(outputs, labels)  # calculate loss
        loss.backward()                     # backward pass
        optimizer.step()                    # update weights

        total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────────────────────
# 2. VALIDATION FUNCTION (one epoch)
# ─────────────────────────────────────────────────────────────

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():   # no gradient calculation needed
        for images, labels in tqdm(loader, desc="  Validating", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────────────────────
# 3. MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────

def train():
    # ── Setup ──────────────────────────────────────────────────
    torch.manual_seed(SEED)
    device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"\n Training on: {device}")
    print("=" * 60)

    # ── Data ───────────────────────────────────────────────────
    print("\n Loading data...")
    train_loader, val_loader, _ = get_dataloaders()

    # ── Model ──────────────────────────────────────────────────
    print("\n Building model...")
    model = build_model().to(device)

    # ── Loss Function ──────────────────────────────────────────
    # BCEWithLogitsLoss is perfect for multi-label classification
    # It handles multiple diseases per image simultaneously
    criterion = nn.BCEWithLogitsLoss()

    # ── Optimizer ──────────────────────────────────────────────
    # Adam optimizer — automatically adjusts learning rate
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # ── Learning Rate Scheduler ────────────────────────────────
    # Reduces LR by 0.1 if val_loss doesn't improve for 3 epochs
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=3, factor=0.1, verbose=True
    )

    # ── Training History ───────────────────────────────────────
    history = {
        'train_loss': [],
        'val_loss': []
    }

    best_val_loss = float('inf')
    patience_count = 0
    best_model_path = os.path.join(MODEL_DIR, 'best_model.pth')

    print(f"\n Starting training for {NUM_EPOCHS} epochs...")
    print("=" * 60)

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n Epoch {epoch}/{NUM_EPOCHS}")

        # Train and validate
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)

        # Update scheduler
        scheduler.step(val_loss)

        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        print(f"  Train Loss : {train_loss:.4f}")
        print(f"  Val Loss   : {val_loss:.4f}")

        # ── Save Best Model ────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_count = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  Best model saved! (val_loss: {best_val_loss:.4f})")
        else:
            patience_count += 1
            print(f"  No improvement. Patience: {patience_count}/{PATIENCE}")

        # ── Early Stopping ─────────────────────────────────────
        if patience_count >= PATIENCE:
            print(f"\n Early stopping triggered at epoch {epoch}!")
            break

    print("\n" + "=" * 60)
    print(f" Training complete!")
    print(f" Best Val Loss : {best_val_loss:.4f}")
    print(f" Model saved   : {best_model_path}")

    # ── Plot Training Curves ───────────────────────────────────
    plt.figure(figsize=(8, 5))
    plt.plot(history['train_loss'], label='Train Loss', color='blue')
    plt.plot(history['val_loss'],   label='Val Loss',   color='red')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=150)
    plt.show()
    print(" Saved: outputs/training_curves.png")

    return model, history


# ─────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train()
