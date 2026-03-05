# =============================================================
# predict.py — Predict diseases from a single retinal image
# Usage: python predict.py --image path/to/image.png
# =============================================================

import os
import sys
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from torchvision import transforms
from config import *
from model import build_model


# ─────────────────────────────────────────────────────────────
# 1. FULL DISEASE NAMES (for better display)
# ─────────────────────────────────────────────────────────────

DISEASE_FULL_NAMES = {
    'DR': 'Diabetic Retinopathy',
    'ARMD': 'Age-Related Macular Degeneration',
    'MH': 'Macular Hole',
    'DN': 'Drusen',
    'MYA': 'Myopia',
    'BRVO': 'Branch Retinal Vein Occlusion',
    'TSLN': 'Tessellation',
    'ERM': 'Epiretinal Membrane',
    'LS': 'Laser Scars',
    'MS': 'Media Haze',
    'CSR': 'Central Serous Retinopathy',
    'ODC': 'Optic Disc Cupping',
    'CRVO': 'Central Retinal Vein Occlusion',
    'TV': 'Tortuous Vessels',
    'AH': 'Asteroid Hyalosis',
    'ODP': 'Optic Disc Pallor',
    'ODE': 'Optic Disc Edema',
    'ST': 'Sheathing of Vessels',
    'AION': 'Anterior Ischemic Optic Neuropathy',
    'PT': 'Parafoveal Telangiectasia',
    'RT': 'Retinal Traction',
    'RS': 'Retinitis',
    'CRS': 'Chorioretinitis',
    'EDN': 'Exudates',
    'RPEC': 'Retinal Pigment Epithelium Changes',
    'MHL': 'Macular Hole (Large)',
    'RP': 'Retinitis Pigmentosa',
    'CWS': 'Cotton Wool Spots',
    'CB': 'Coloboma',
    'ODPM': 'Optic Disc Pit Maculopathy',
    'PRH': 'Preretinal Hemorrhage',
    'MNF': 'Myelinated Nerve Fibers',
    'HR': 'Hemorrhagic Retinopathy',
    'CRAO': 'Central Retinal Artery Occlusion',
    'TD': 'Tilted Disc',
    'CME': 'Cystoid Macular Edema',
    'PTCR': 'Post Traumatic Choroidal Rupture',
    'CF': 'Choroidal Folds',
    'VH': 'Vitreous Hemorrhage',
    'MCA': 'Macular Capillary Abnormality',
    'VS': 'Vitreomacular Traction Syndrome',
    'BRAO': 'Branch Retinal Artery Occlusion',
    'PLQ': 'Plaque',
    'HPED': 'Hemorrhagic Pigment Epithelium Detachment',
    'CL': 'Chorioretinal Lesion',
}


# ─────────────────────────────────────────────────────────────
# 2. IMAGE TRANSFORM (same as validation)
# ─────────────────────────────────────────────────────────────

predict_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────────────────────
# 3. PREDICTION FUNCTION
# ─────────────────────────────────────────────────────────────

def predict(image_path, threshold=0.5):
    """
    Predict diseases from a retinal fundus image.

    Args:
        image_path : path to the image file
        threshold  : confidence threshold (default 0.5 = 50%)
    """

    # ── Load model ────────────────────────────────────────────
    device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
    model = build_model().to(device)
    model_path = os.path.join(MODEL_DIR, 'best_model.pth')
    model.load_state_dict(torch.load(
        model_path, map_location=device, weights_only=False))
    model.eval()

    # ── Load & preprocess image ───────────────────────────────
    image = Image.open(image_path).convert('RGB')
    input_tensor = predict_transform(image).unsqueeze(
        0).to(device)  # add batch dim

    # ── Run prediction ────────────────────────────────────────
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.sigmoid(output).cpu().numpy()[
            0]  # convert to probabilities

    # ── Collect results ───────────────────────────────────────
    results = []
    for i, disease in enumerate(DISEASE_CLASSES):
        results.append({
            'code': disease,
            'name': DISEASE_FULL_NAMES.get(disease, disease),
            'probability': probs[i],
            'detected': probs[i] >= threshold
        })

    # Sort by probability (highest first)
    results.sort(key=lambda x: x['probability'], reverse=True)

    return image, results, probs


# ─────────────────────────────────────────────────────────────
# 4. DISPLAY RESULTS
# ─────────────────────────────────────────────────────────────

def display_results(image_path, threshold=0.5):

    print("\n" + "=" * 60)
    print(" RETINAL DISEASE PREDICTION")
    print("=" * 60)
    print(f" Image     : {image_path}")
    print(f" Threshold : {threshold * 100:.0f}%")

    image, results, probs = predict(image_path, threshold)

    # Filter detected diseases
    detected = [r for r in results if r['detected']]

    print(f"\n Diseases Detected: {len(detected)}")
    print("-" * 60)

    if detected:
        for r in detected:
            bar = '█' * int(r['probability'] * 20)
            print(
                f"  {r['code']:6} | {r['probability']*100:5.1f}% | {bar:20} | {r['name']}")
    else:
        print("  No diseases detected — image appears NORMAL ✅")

    print("\n Top 5 Probabilities (all diseases):")
    print("-" * 60)
    for r in results[:5]:
        bar = '█' * int(r['probability'] * 20)
        print(
            f"  {r['code']:6} | {r['probability']*100:5.1f}% | {bar:20} | {r['name']}")

    # ── Plot ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Show image
    axes[0].imshow(image)
    axes[0].set_title('Retinal Fundus Image', fontsize=13)
    axes[0].axis('off')

    # Show top 10 predictions as bar chart
    top10 = results[:10]
    names = [f"{r['code']}\n{r['name'][:20]}" for r in top10]
    probs10 = [r['probability'] for r in top10]
    colors = ['red' if r['detected'] else 'steelblue' for r in top10]

    axes[1].barh(names[::-1], probs10[::-1],
                 color=colors[::-1], edgecolor='black')
    axes[1].axvline(x=threshold, color='black', linestyle='--',
                    label=f'Threshold ({threshold})')
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel('Confidence Score')
    axes[1].set_title('Top 10 Disease Probabilities', fontsize=13)

    red_patch = mpatches.Patch(color='red',      label='Detected')
    blue_patch = mpatches.Patch(color='steelblue', label='Not Detected')
    axes[1].legend(handles=[red_patch, blue_patch])

    plt.suptitle('Retinal Disease Classification Result', fontsize=15)
    plt.tight_layout()

    # Save result
    out_path = os.path.join(OUTPUT_DIR, 'prediction_result.png')
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"\n Saved: {out_path}")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────
# 5. RUN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Retinal Disease Predictor')
    parser.add_argument('--image',     type=str,
                        required=True,  help='Path to retinal image')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Detection threshold (default: 0.5)')
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f" Error: Image not found: {args.image}")
        sys.exit(1)

    display_results(args.image, args.threshold)
