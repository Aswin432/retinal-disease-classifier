# =============================================================
# eda.py — Exploratory Data Analysis
# Run this to understand the dataset before training.
# =============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
from config import *

# ── 1. Load the CSV ───────────────────────────────────────────
print("=" * 60)
print("RETINAL DISEASE DATASET - EDA")
print("=" * 60)

train_df = pd.read_csv(TRAIN_CSV)

print(f"\n Total training samples : {len(train_df)}")
print(f" Total disease classes  : {NUM_CLASSES}")
print(f" Columns                : {train_df.shape[1]}")

# ── 2. Check Disease Risk Distribution ───────────────────────
print("\n── Disease Risk Distribution ──")
risk_counts = train_df['Disease_Risk'].value_counts()
print(f"  Healthy (0) : {risk_counts.get(0, 0)} images")
print(f"  At Risk (1) : {risk_counts.get(1, 0)} images")

# ── 3. Count how many images have each disease ───────────────
print("\n── Disease Frequency (Top 15) ──")
disease_counts = train_df[DISEASE_CLASSES].sum().sort_values(ascending=False)
print(disease_counts.head(15).to_string())

# ── 4. Plot Disease Distribution ─────────────────────────────
plt.figure(figsize=(16, 6))
disease_counts.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Number of Images per Disease', fontsize=16)
plt.xlabel('Disease', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'disease_distribution.png'), dpi=150)
plt.show()
print("\n Saved: outputs/disease_distribution.png")

# ── 5. Plot Healthy vs At Risk ────────────────────────────────
plt.figure(figsize=(6, 5))
risk_counts.plot(kind='bar', color=['green', 'red'], edgecolor='black')
plt.title('Healthy vs At Risk', fontsize=14)
plt.xticks([0, 1], ['Healthy', 'At Risk'], rotation=0)
plt.ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'risk_distribution.png'), dpi=150)
plt.show()
print(" Saved: outputs/risk_distribution.png")

# ── 6. Show Sample Retinal Images ────────────────────────────
print("\n── Sample Retinal Images ──")
sample_ids = train_df['ID'].head(9).tolist()

fig, axes = plt.subplots(3, 3, figsize=(12, 10))
fig.suptitle('Sample Retinal Fundus Images', fontsize=16)

for i, ax in enumerate(axes.flat):
    img_path = os.path.join(TRAIN_IMG_DIR, f"{sample_ids[i]}.png")
    if os.path.exists(img_path):
        img = mpimg.imread(img_path)
        ax.imshow(img)
        # Show which diseases this image has
        row = train_df[train_df['ID'] == sample_ids[i]].iloc[0]
        diseases = [d for d in DISEASE_CLASSES if row[d] == 1]
        label = ', '.join(diseases[:3]) if diseases else 'Healthy'
        ax.set_title(f"ID:{sample_ids[i]}\n{label}", fontsize=8)
    ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sample_images.png'), dpi=150)
plt.show()
print(" Saved: outputs/sample_images.png")

# ── 7. Multi-label statistics ─────────────────────────────────
print("\n── Multi-label Statistics ──")
train_df['num_diseases'] = train_df[DISEASE_CLASSES].sum(axis=1)
print(train_df['num_diseases'].value_counts().sort_index().to_string())

plt.figure(figsize=(8, 5))
train_df['num_diseases'].value_counts().sort_index().plot(
    kind='bar', color='coral', edgecolor='black'
)
plt.title('Number of Diseases per Image', fontsize=14)
plt.xlabel('Number of Diseases')
plt.ylabel('Number of Images')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'diseases_per_image.png'), dpi=150)
plt.show()
print(" Saved: outputs/diseases_per_image.png")

print("\n EDA Complete! Check the outputs/ folder for all plots.")
