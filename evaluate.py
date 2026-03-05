# =============================================================
# evaluate.py — Model Evaluation
# This script loads the best model and evaluates it on the
# test set with detailed metrics for each disease.
# =============================================================

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, hamming_loss,
    roc_auc_score, roc_curve, f1_score,
    precision_score, recall_score
)
from tqdm import tqdm
from config import *
from dataset import get_dataloaders
from model import build_model


# ─────────────────────────────────────────────────────────────
# 1. LOAD MODEL & GET PREDICTIONS
# ─────────────────────────────────────────────────────────────

def get_predictions(model, loader, device, threshold=0.5):
    """
    Run model on all test images and collect predictions.
    threshold=0.5 means: if probability > 50% → disease present
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Evaluating"):
            images = images.to(device)
            outputs = model(images)

            # Convert logits → probabilities using sigmoid
            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs >= threshold).astype(int)

            all_probs.append(probs)
            all_preds.append(preds)
            all_labels.append(labels.numpy())

    all_probs = np.vstack(all_probs)
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    return all_probs, all_preds, all_labels


# ─────────────────────────────────────────────────────────────
# 2. MAIN EVALUATION
# ─────────────────────────────────────────────────────────────

def evaluate():
    device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"\n Evaluating on: {device}")
    print("=" * 60)

    # ── Load Data ─────────────────────────────────────────────
    print("\n Loading test data...")
    _, _, test_loader = get_dataloaders()

    # ── Load Best Model ───────────────────────────────────────
    print("\n Loading best model...")
    model = build_model().to(device)
    model_path = os.path.join(MODEL_DIR, 'best_model.pth')
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"  Loaded: {model_path}")

    # ── Get Predictions ───────────────────────────────────────
    print("\n Running predictions on test set...")
    all_probs, all_preds, all_labels = get_predictions(
        model, test_loader, device)

    # ─────────────────────────────────────────────────────────
    # 3. METRICS
    # ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" EVALUATION RESULTS")
    print("=" * 60)

    # Overall metrics
    h_loss = hamming_loss(all_labels, all_preds)
    f1_micro = f1_score(all_labels, all_preds,
                        average='micro',  zero_division=0)
    f1_macro = f1_score(all_labels, all_preds,
                        average='macro',  zero_division=0)
    precision = precision_score(
        all_labels, all_preds, average='micro', zero_division=0)
    recall = recall_score(all_labels, all_preds,
                          average='micro',    zero_division=0)

    print(f"\n  Hamming Loss     : {h_loss:.4f}  (lower is better)")
    print(f"  F1 Score (micro) : {f1_micro:.4f} (higher is better)")
    print(f"  F1 Score (macro) : {f1_macro:.4f}")
    print(f"  Precision        : {precision:.4f}")
    print(f"  Recall           : {recall:.4f}")

    # Per-disease F1 scores
    f1_per_class = f1_score(all_labels, all_preds,
                            average=None, zero_division=0)
    per_class_df = pd.DataFrame({
        'Disease': DISEASE_CLASSES,
        'F1 Score': f1_per_class
    }).sort_values('F1 Score', ascending=False)

    print(f"\n── Per-Disease F1 Scores (Top 10) ──")
    print(per_class_df.head(10).to_string(index=False))

    # Save to CSV
    per_class_df.to_csv(os.path.join(
        OUTPUT_DIR, 'per_disease_metrics.csv'), index=False)
    print(f"\n Saved: outputs/per_disease_metrics.csv")

    # ─────────────────────────────────────────────────────────
    # 4. PLOT: Per-Disease F1 Score
    # ─────────────────────────────────────────────────────────
    plt.figure(figsize=(16, 6))
    colors = ['green' if f >= 0.5 else 'red' for f in per_class_df['F1 Score']]
    plt.bar(per_class_df['Disease'], per_class_df['F1 Score'],
            color=colors, edgecolor='black')
    plt.axhline(y=0.5, color='blue', linestyle='--', label='0.5 threshold')
    plt.title('F1 Score per Disease', fontsize=16)
    plt.xlabel('Disease')
    plt.ylabel('F1 Score')
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'f1_per_disease.png'), dpi=150)
    plt.show()
    print(" Saved: outputs/f1_per_disease.png")

    # ─────────────────────────────────────────────────────────
    # 5. PLOT: ROC Curves for top 5 diseases
    # ─────────────────────────────────────────────────────────
    print("\n Plotting ROC curves for top 5 diseases...")
    top5_diseases = ['DR', 'MH', 'ODC', 'TSLN', 'DN']

    plt.figure(figsize=(10, 7))
    for disease in top5_diseases:
        idx = DISEASE_CLASSES.index(disease)
        fpr, tpr, _ = roc_curve(all_labels[:, idx], all_probs[:, idx])
        try:
            auc = roc_auc_score(all_labels[:, idx], all_probs[:, idx])
            plt.plot(fpr, tpr, label=f"{disease} (AUC={auc:.2f})")
        except:
            pass

    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.title('ROC Curves - Top 5 Diseases', fontsize=14)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'roc_curves.png'), dpi=150)
    plt.show()
    print(" Saved: outputs/roc_curves.png")

    # ─────────────────────────────────────────────────────────
    # 6. PLOT: Prediction Heatmap (sample of 20 images)
    # ─────────────────────────────────────────────────────────
    print("\n Plotting prediction heatmap...")
    sample_probs = all_probs[:20]
    sample_labels = all_labels[:20]

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    sns.heatmap(sample_labels, ax=axes[0], cmap='Blues',
                xticklabels=DISEASE_CLASSES, yticklabels=range(1, 21))
    axes[0].set_title('Ground Truth', fontsize=13)
    axes[0].set_xlabel('Disease')
    axes[0].set_ylabel('Image')
    axes[0].tick_params(axis='x', rotation=90)

    sns.heatmap(sample_probs, ax=axes[1], cmap='Reds',
                xticklabels=DISEASE_CLASSES, yticklabels=range(1, 21))
    axes[1].set_title('Model Predictions (Probability)', fontsize=13)
    axes[1].set_xlabel('Disease')
    axes[1].tick_params(axis='x', rotation=90)

    plt.suptitle('Ground Truth vs Predictions (20 samples)', fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'prediction_heatmap.png'), dpi=150)
    plt.show()
    print(" Saved: outputs/prediction_heatmap.png")

    print("\n" + "=" * 60)
    print(" Evaluation Complete!")
    print("=" * 60)


if __name__ == "__main__":
    evaluate()
