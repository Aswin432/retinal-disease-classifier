# =============================================================
# app.py — Premium Streamlit UI for Retinal Disease Classifier
# Run with: streamlit run app.py
# =============================================================

import os
import torch
import numpy as np
import streamlit as st
from PIL import Image
from torchvision import transforms
from config import *
from model import build_model

st.set_page_config(
    page_title="RetinalAI — Disease Classifier",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 50%, #0a1628 100%); color: #ffffff; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
    .hero {
        background: linear-gradient(135deg, #1a237e 0%, #0d47a1 50%, #01579b 100%);
        border-radius: 20px; padding: 40px; text-align: center; margin-bottom: 30px;
        box-shadow: 0 10px 40px rgba(13,71,161,0.5); border: 1px solid rgba(255,255,255,0.1);
    }
    .hero h1 { font-size: 3rem; font-weight: 800; color: white; margin: 0; }
    .hero p { font-size: 1.1rem; color: rgba(255,255,255,0.85); margin-top: 10px; }
    .stat-card {
        background: linear-gradient(135deg, #1e3a5f, #0d2137);
        border-radius: 15px; padding: 20px; text-align: center;
        border: 1px solid rgba(100,181,246,0.3); box-shadow: 0 4px 20px rgba(0,0,0,0.3); margin: 5px;
    }
    .stat-number { font-size: 2.2rem; font-weight: 800; color: #64b5f6; }
    .stat-label { font-size: 0.85rem; color: rgba(255,255,255,0.7); margin-top: 5px; }
    .section-header {
        font-size: 1.3rem; font-weight: 700; color: #64b5f6;
        border-bottom: 2px solid rgba(100,181,246,0.3); padding-bottom: 8px; margin-bottom: 15px;
    }
    .disease-detected {
        background: linear-gradient(135deg, #b71c1c, #7f0000);
        border-radius: 10px; padding: 15px; margin: 8px 0; border-left: 4px solid #ef5350;
    }
    .disease-normal {
        background: linear-gradient(135deg, #1b5e20, #2e7d32);
        border-radius: 10px; padding: 15px; margin: 8px 0; border-left: 4px solid #66bb6a;
    }
    .info-box {
        background: rgba(100,181,246,0.1); border-radius: 10px; padding: 15px;
        border: 1px solid rgba(100,181,246,0.3); margin: 10px 0;
    }
    .disclaimer {
        background: rgba(255,152,0,0.1); border-radius: 10px; padding: 15px;
        border: 1px solid rgba(255,152,0,0.4); color: #ffcc02; font-size: 0.85rem; margin-top: 20px;
    }
    .stTabs [data-baseweb="tab-list"] { background: rgba(255,255,255,0.05); border-radius: 10px; padding: 5px; }
    .stTabs [data-baseweb="tab"] { color: rgba(255,255,255,0.7); border-radius: 8px; }
    .stTabs [aria-selected="true"] { background: linear-gradient(135deg, #1565c0, #42a5f5) !important; color: white !important; }
</style>
""", unsafe_allow_html=True)

DISEASE_FULL_NAMES = {
    'DR': 'Diabetic Retinopathy', 'ARMD': 'Age-Related Macular Degeneration', 'MH': 'Macular Hole',
    'DN': 'Drusen', 'MYA': 'Myopia', 'BRVO': 'Branch Retinal Vein Occlusion', 'TSLN': 'Tessellation',
    'ERM': 'Epiretinal Membrane', 'LS': 'Laser Scars', 'MS': 'Media Haze', 'CSR': 'Central Serous Retinopathy',
    'ODC': 'Optic Disc Cupping', 'CRVO': 'Central Retinal Vein Occlusion', 'TV': 'Tortuous Vessels',
    'AH': 'Asteroid Hyalosis', 'ODP': 'Optic Disc Pallor', 'ODE': 'Optic Disc Edema',
    'ST': 'Sheathing of Vessels', 'AION': 'Anterior Ischemic Optic Neuropathy', 'PT': 'Parafoveal Telangiectasia',
    'RT': 'Retinal Traction', 'RS': 'Retinitis', 'CRS': 'Chorioretinitis', 'EDN': 'Exudates',
    'RPEC': 'Retinal Pigment Epithelium Changes', 'MHL': 'Macular Hole (Large)', 'RP': 'Retinitis Pigmentosa',
    'CWS': 'Cotton Wool Spots', 'CB': 'Coloboma', 'ODPM': 'Optic Disc Pit Maculopathy',
    'PRH': 'Preretinal Hemorrhage', 'MNF': 'Myelinated Nerve Fibers', 'HR': 'Hemorrhagic Retinopathy',
    'CRAO': 'Central Retinal Artery Occlusion', 'TD': 'Tilted Disc', 'CME': 'Cystoid Macular Edema',
    'PTCR': 'Post Traumatic Choroidal Rupture', 'CF': 'Choroidal Folds', 'VH': 'Vitreous Hemorrhage',
    'MCA': 'Macular Capillary Abnormality', 'VS': 'Vitreomacular Traction Syndrome',
    'BRAO': 'Branch Retinal Artery Occlusion', 'PLQ': 'Plaque',
    'HPED': 'Hemorrhagic Pigment Epithelium Detachment', 'CL': 'Chorioretinal Lesion',
}


@st.cache_resource
def load_model():
    device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
    model = build_model().to(device)
    model_path = os.path.join(MODEL_DIR, 'best_model.pth')
    model.load_state_dict(torch.load(
        model_path, map_location=device, weights_only=False))
    model.eval()
    return model, device


def predict(image, model, device, threshold):
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(tensor)).cpu().numpy()[0]
    results = [{'code': d, 'name': DISEASE_FULL_NAMES.get(d, d), 'probability': float(probs[i]), 'detected': float(probs[i]) >= threshold}
               for i, d in enumerate(DISEASE_CLASSES)]
    results.sort(key=lambda x: x['probability'], reverse=True)
    return results


# ── HERO ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>👁️ RetinalAI</h1>
    <p>Deep Learning-Powered Retinal Disease Detection System</p>
    <p style="font-size:0.9rem;opacity:0.7;">EfficientNet-B0 &nbsp;·&nbsp; 45 Disease Classes &nbsp;·&nbsp; GPU Accelerated</p>
</div>""", unsafe_allow_html=True)

# ── STATS ─────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
for col, num, label in zip(
    [c1, c2, c3, c4],
    ["45", "1,920", "78.6%", "98.5%"],
    ["Disease Classes", "Training Images", "Precision", "Label Accuracy"]
):
    col.markdown(
        f'<div class="stat-card"><div class="stat-number">{num}</div><div class="stat-label">{label}</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔬  Diagnose", "📊  Model Info", "ℹ️  About"])

# ══════════════════════════════════════════════════════════════
# TAB 1 — DIAGNOSE
# ══════════════════════════════════════════════════════════════
with tab1:
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown(
            '<div class="section-header">📤 Upload Fundus Image</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Drag & drop or click to upload", type=[
                                         "png", "jpg", "jpeg"], label_visibility="collapsed")
        threshold = st.slider("🎚️ Detection Threshold", 0.1, 0.9, 0.5,
                              0.05, help="Lower = more sensitive | Higher = more specific")
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="📷 Uploaded Retinal Image",
                     use_container_width=True)
        else:
            st.markdown("""<div class="info-box">
                <b>📌 How to use:</b><br>
                1. Upload a retinal fundus image (PNG/JPG)<br>
                2. Adjust detection threshold if needed<br>
                3. View detected diseases and confidence scores<br><br>
                <b>💡 Tip:</b> Use proper fundus camera images for best results.
            </div>""", unsafe_allow_html=True)

    with right:
        st.markdown(
            '<div class="section-header">🔍 Analysis Results</div>', unsafe_allow_html=True)
        if uploaded_file:
            with st.spinner("🤖 Analyzing retinal image..."):
                model, device = load_model()
                results = predict(image, model, device, threshold)
            detected = [r for r in results if r['detected']]

            if detected:
                st.markdown(
                    f'<div class="disease-detected"><b style="font-size:1.1rem;">⚠️ {len(detected)} Disease(s) Detected</b><br><span style="opacity:0.8;font-size:0.9rem;">Please consult an ophthalmologist</span></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="disease-normal"><b style="font-size:1.1rem;">✅ No Diseases Detected</b><br><span style="opacity:0.8;font-size:0.9rem;">Retina appears normal</span></div>', unsafe_allow_html=True)

            if detected:
                st.markdown("**🔴 Detected Diseases:**")
                for r in detected:
                    a, b = st.columns([3, 1])
                    with a:
                        st.markdown(f"**{r['code']}** — {r['name']}")
                        st.progress(r['probability'])
                    with b:
                        st.markdown(
                            f"<br><b style='color:#ef5350'>{r['probability']*100:.1f}%</b>", unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("**📈 Top 10 Probabilities:**")
            for r in results[:10]:
                color = "#ef5350" if r['detected'] else "#64b5f6"
                icon = "🔴" if r['detected'] else "🔵"
                a, b = st.columns([3, 1])
                with a:
                    st.markdown(f"{icon} **{r['code']}** — {r['name']}")
                    st.progress(r['probability'])
                with b:
                    st.markdown(
                        f"<br><b style='color:{color}'>{r['probability']*100:.1f}%</b>", unsafe_allow_html=True)

            st.markdown('<div class="disclaimer">⚠️ <b>Medical Disclaimer:</b> This AI tool is for educational and research purposes only. Always consult a qualified ophthalmologist.</div>', unsafe_allow_html=True)
        else:
            st.markdown("""<div style="text-align:center;padding:60px 20px;opacity:0.5;">
                <div style="font-size:4rem;">👁️</div>
                <div style="font-size:1.1rem;margin-top:15px;">Upload an image to begin analysis</div>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — MODEL INFO
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">🧠 Model Architecture</div>',
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**Base Model:** EfficientNet-B0
- Pre-trained on ImageNet (1M+ images)
- Fine-tuned on RFMiD retinal dataset
- Transfer Learning approach

**Custom Classifier Head:**
```
EfficientNet Backbone
      ↓
Dropout (0.4)
      ↓
Linear (1280 → 512)
      ↓
ReLU Activation
      ↓
Dropout (0.3)
      ↓
Linear (512 → 45)
      ↓
Sigmoid Output
```""")
    with col2:
        st.markdown("""
**Training Configuration:**
| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Batch Size | 16 |
| Epochs | 20 |
| Loss Function | BCEWithLogitsLoss |
| Image Size | 224 × 224 |

**Performance Metrics:**
| Metric | Score |
|--------|-------|
| Precision | 78.6% |
| Recall | 50.5% |
| F1 Score | 61.5% |
| Hamming Loss | 1.47% |
| Label Accuracy | 98.5% |
""")

    st.markdown('<div class="section-header">📊 Dataset Overview</div>',
                unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown(
            "**Training Set**\n- 1,920 fundus images\n- 1,536 for training\n- 384 for validation")
    with d2:
        st.markdown(
            "**Test Set**\n- 640 fundus images\n- Unseen during training\n- Final evaluation")
    with d3:
        st.markdown(
            "**Top Diseases**\n- DR: 376 cases\n- MH: 317 cases\n- ODC: 282 cases\n- TSLN: 186 cases")

# ══════════════════════════════════════════════════════════════
# TAB 3 — ABOUT
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">👁️ About RetinalAI</div>',
                unsafe_allow_html=True)
    st.markdown("""
**RetinalAI** is a deep learning-based retinal disease classification system developed as a final year college project.

**Problem Statement:**
Retinal diseases such as Diabetic Retinopathy, Macular Degeneration, and Glaucoma are leading causes of blindness worldwide.
Early detection is critical but requires expert ophthalmologists who may not be available everywhere.

**Our Solution:**
An AI-powered system that analyzes fundus images and detects 45 different retinal conditions automatically,
providing confidence scores to assist doctors in diagnosis.

**Technology Stack:**
- 🧠 PyTorch — Deep Learning Framework
- 🏗️ EfficientNet-B0 — Model Architecture
- 📊 Scikit-learn — Evaluation Metrics
- 🌐 Streamlit — Web Interface
- 🖼️ RFMiD Dataset — Training Data
    """)

    st.markdown('<div class="section-header">🔬 All 45 Disease Classes</div>',
                unsafe_allow_html=True)
    cols = st.columns(3)
    items = list(DISEASE_FULL_NAMES.items())
    chunk = len(items) // 3
    for i, col in enumerate(cols):
        with col:
            for code, name in items[i*chunk:(i+1)*chunk]:
                st.markdown(f"• **{code}** — {name}")

    st.markdown('<div class="disclaimer">⚠️ <b>Disclaimer:</b> This project is for educational purposes only. Not a substitute for professional medical diagnosis.</div>', unsafe_allow_html=True)
