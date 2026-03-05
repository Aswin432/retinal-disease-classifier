# =============================================================
# config.py — Central configuration for the entire project
# All paths, hyperparameters, and settings are defined here.
# Change values here and they apply everywhere automatically.
# =============================================================

import os

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

TRAIN_IMG_DIR = os.path.join(
    DATA_DIR, "Training_Set", "Training_Set", "Training")
TRAIN_CSV = os.path.join(DATA_DIR, "Training_Set",
                         "Training_Set", "RFMiD_Training_Labels.csv")

TEST_IMG_DIR = os.path.join(DATA_DIR, "Test_Set", "Test_Set", "Test")
TEST_CSV = os.path.join(DATA_DIR, "Test_Set", "Test_Set",
                        "RFMiD_Testing_Labels.csv")

EVAL_IMG_DIR = os.path.join(
    DATA_DIR, "Evaluation_Set", "Evaluation_Set", "Validation")
EVAL_CSV = os.path.join(DATA_DIR, "Evaluation_Set",
                        "Evaluation_Set", "RFMiD_Validation_Labels.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ── Disease Labels ─────────────────────────────────────────────
# These are the 45 disease columns from the CSV
DISEASE_CLASSES = [
    'DR', 'ARMD', 'MH', 'DN', 'MYA', 'BRVO', 'TSLN', 'ERM', 'LS', 'MS',
    'CSR', 'ODC', 'CRVO', 'TV', 'AH', 'ODP', 'ODE', 'ST', 'AION', 'PT',
    'RT', 'RS', 'CRS', 'EDN', 'RPEC', 'MHL', 'RP', 'CWS', 'CB', 'ODPM',
    'PRH', 'MNF', 'HR', 'CRAO', 'TD', 'CME', 'PTCR', 'CF', 'VH', 'MCA',
    'VS', 'BRAO', 'PLQ', 'HPED', 'CL'
]
NUM_CLASSES = len(DISEASE_CLASSES)  # 45

# ── Image Settings ─────────────────────────────────────────────
IMG_SIZE = 224      # EfficientNet expects 224x224
CHANNELS = 3        # RGB images

# ── Training Hyperparameters ───────────────────────────────────
BATCH_SIZE = 16        # Keep low because GTX 1650 has 4GB VRAM
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 5         # Stop early if no improvement after 5 epochs
VAL_SPLIT = 0.2       # 20% of training data used for validation

# ── Model ──────────────────────────────────────────────────────
MODEL_NAME = "efficientnet_b0"  # Lightweight, great for limited VRAM
PRETRAINED = True
# Fine-tune entire network            # Use ImageNet weights (transfer learning)
FREEZE_BACKBONE = False

# ── Device ─────────────────────────────────────────────────────
DEVICE = "cuda"   # Will automatically use GPU (GTX 1650)

# ── Misc ───────────────────────────────────────────────────────
SEED = 42
NUM_WORKERS = 0   # Must be 0 on Windows to avoid multiprocessing errors

# Create output directories if they don't exist
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
