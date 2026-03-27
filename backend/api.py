"""
api.py  —  KisaanAI v2  FastAPI Backend
========================================
Endpoints:
  GET  /                          health check + manifest
  GET  /crops                     list of all supported crops + fruits
  GET  /districts                 HP district info
  POST /disease/predict           leaf image → disease + treatment (PyTorch ResNet9)
  GET  /disease/classes           list all disease classes
  POST /cost/predict              crop inputs → full cost prediction (ML)
  GET  /cost/benchmark            average stats per crop from 20k dataset
  GET  /cost/crops                crops available for cost estimation

Run:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000

Notes:
  - Place model files in ./models/:
      plant-disease-resnet9-best.pth
      model_config.json
      class_names.json
      cost_estimator_gbm.joblib
      cost_estimator_gbm_meta.json
      crop_meta.json
  - The disease model uses PyTorch; cost model uses scikit-learn / joblib.
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

# ─── Paths ─────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent
MODELS_DIR = ROOT.parent / "ml" / "models"

# ─── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Import crop_cost_ml helpers ───────────────────────────────────────────
sys.path.insert(0, str(ROOT))
from ml.crop_cost_ml import (
    CROPS_AND_FRUITS, HP_DISTRICTS, IRRIGATION_TYPES, TRACTOR_MODES,
    ALTITUDE_COST_FACTOR, SUBSIDY_OPTS, SOIL_TYPES, SEASONS,
    predict_cost as _predict_cost,
    add_features, DROP_COLS, CAT_COLS,
)

# ─────────────────────────────────────────────────────────────────────────────
#  DISEASE MODEL  —  PyTorch ResNet9
# ─────────────────────────────────────────────────────────────────────────────

# These are loaded lazily on first request
_disease_model   = None
_disease_classes: list[str] = []
_disease_cfg: dict = {}

DISEASE_AVAILABLE = False

def _load_disease_model():
    global _disease_model, _disease_classes, _disease_cfg, DISEASE_AVAILABLE
    if _disease_model is not None:
        return True

    cfg_path    = MODELS_DIR / "model_config.json"
    cls_path    = MODELS_DIR / "class_names.json"
    model_path  = MODELS_DIR / "plant-disease-resnet9-best.pth"

    if not all(p.exists() for p in [cfg_path, cls_path, model_path]):
        missing = [str(p) for p in [cfg_path, cls_path, model_path] if not p.exists()]
        log.warning("Disease model files missing: %s", missing)
        return False

    try:
        import torch
        import torch.nn as nn
        import torchvision.transforms as T

        with open(cfg_path) as f:
            _disease_cfg = json.load(f)
        with open(cls_path) as f:
            _disease_classes = json.load(f)

        num_classes = _disease_cfg.get("num_classes", len(_disease_classes))
        img_size    = _disease_cfg.get("img_size", 224)

        # ── ResNet9 definition (must match training) ──────────────────────
        def conv_block(in_ch, out_ch, pool=False):
            layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1),
                      nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
            if pool: layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        class ResNet9(nn.Module):
            def __init__(self, in_channels, num_diseases):
                super().__init__()
                self.conv1 = conv_block(in_channels, 64)
                self.conv2 = conv_block(64, 128, pool=True)
                self.res1  = nn.Sequential(conv_block(128, 128), conv_block(128, 128))
                self.conv3 = conv_block(128, 256, pool=True)
                self.conv4 = conv_block(256, 512, pool=True)
                self.res2  = nn.Sequential(conv_block(512, 512), conv_block(512, 512))
                self.classifier = nn.Sequential(
                nn.AdaptiveMaxPool2d(1),
                nn.Flatten(),
                nn.Dropout(0.2),
                nn.Linear(512, num_diseases),
                )
            def forward(self, x):
                out = self.conv2(self.conv1(x))
                out = self.res1(out) + out
                out = self.conv4(self.conv3(out))
                out = self.res2(out) + out
                return self.classifier(out)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model  = ResNet9(3, num_classes).to(device)
        state  = torch.load(model_path, map_location=device)
        # Handle both raw state_dict and wrapped checkpoint
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        model.eval()

        _disease_cfg["_model"]   = model
        _disease_cfg["_device"]  = device
        _disease_cfg["_img_size"]= img_size
        _disease_cfg["_transforms"] = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std =[0.229, 0.224, 0.225]),
        ])

        _disease_model  = model
        DISEASE_AVAILABLE = True
        log.info("Disease model loaded  (%d classes, device=%s)", num_classes, device)
        return True

    except Exception as exc:
        log.warning("Disease model load error: %s", exc)
        return False


def _infer_disease(img_bytes: bytes) -> dict:
    """Run inference on raw image bytes. Returns top-5 predictions."""
    from PIL import Image
    import torch
    import torch.nn.functional as F

    ok = _load_disease_model()
    if not ok:
        raise HTTPException(503, detail=(
            "Disease model not loaded. Place plant-disease-resnet9-best.pth, "
            "model_config.json and class_names.json in ./models/ and restart."
        ))

    model     = _disease_cfg["_model"]
    device    = _disease_cfg["_device"]
    tfm       = _disease_cfg["_transforms"]

    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x   = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs  = F.softmax(logits, dim=1)[0].cpu().numpy()

    top5_idx = np.argsort(probs)[::-1][:5]
    predictions = [
        {"class_index": int(i),
         "class_name" : _disease_classes[i],
         "confidence" : round(float(probs[i]), 6)}
        for i in top5_idx
    ]
    return {"predictions": predictions, "top_class": predictions[0]["class_name"],
            "top_confidence": predictions[0]["confidence"]}


# ─────────────────────────────────────────────────────────────────────────────
#  TREATMENT DATABASE  —  HP-specific recommendations
# ─────────────────────────────────────────────────────────────────────────────

TREATMENT_DB: dict[str, dict] = {
    # TOMATO
    "Tomato___Bacterial_spot": {
        "disease_name":"Bacterial Spot","local_name":"Bacterial Dhabb","severity":"High",
        "recovery_days":"21–35","cause":"Bacterial (Xanthomonas campestris)",
        "steps":["Remove infected leaves immediately",
                 "Spray Copper Oxychloride (Blitox) 2.5g/L every 10 days × 3 sprays",
                 "Apply Streptomycin+Tetracycline (Agrimycin-100) 0.5g/L every 15 days × 2",
                 "Switch to drip irrigation — avoid wetting foliage",
                 "Disinfect tools with 1% bleach after every use"],
        "products":[
            {"name":"Copper Oxychloride 50% WP (Blitox)","dose":"2.5 g/L","frequency":"Every 10 days × 3",
             "pack_size":"500g","price_inr":180,"coverage":"200L spray"},
            {"name":"Streptomycin+Tetracycline (Agrimycin-100)","dose":"0.5 g/L","frequency":"Every 15 days × 2",
             "pack_size":"100g","price_inr":320,"coverage":"200L spray"},
        ],
        "organic":"Neem oil 3ml/L + soap 1ml/L every 7 days",
        "prevention":["Use certified disease-free seeds","Maintain 45–60cm plant spacing","Never work in wet field"],
        "spray_schedule":"Week1: Copper → Week2: Streptomycin → Week3: Copper → Week4: Observe",
        "cost_per_bigha":650,"cost_per_acre":2200,
    },
    "Tomato___Early_blight": {
        "disease_name":"Early Blight","local_name":"Ageti Jhulsa","severity":"Medium",
        "recovery_days":"14–21","cause":"Fungal (Alternaria solani)",
        "steps":["Remove infected lower leaves",
                 "Spray Mancozeb 75% WP (Dithane M-45) 2.5g/L every 7–10 days × 3",
                 "Follow with Azoxystrobin 23% SC (Amistar) 1ml/L × 2",
                 "Apply mulch to reduce soil splash onto leaves"],
        "products":[
            {"name":"Mancozeb 75% WP (Dithane M-45)","dose":"2.5 g/L","frequency":"Every 7–10 days × 3",
             "pack_size":"1kg","price_inr":220,"coverage":"400L"},
            {"name":"Azoxystrobin 23% SC (Amistar)","dose":"1 ml/L","frequency":"Every 10 days × 2",
             "pack_size":"100ml","price_inr":580,"coverage":"100L"},
        ],
        "organic":"1% Bordeaux mixture every 10 days",
        "prevention":["Crop rotation — no tomato/potato back-to-back","Use resistant variety Pusa Ruby / Naveen"],
        "spray_schedule":"Day1: Mancozeb → Day8: Mancozeb → Day16: Azoxystrobin → Day24: Review",
        "cost_per_bigha":480,"cost_per_acre":1600,
    },
    "Tomato___Late_blight": {
        "disease_name":"Late Blight","local_name":"Picheti Jhulsa","severity":"Very High",
        "recovery_days":"21–42 (crop loss if untreated)","cause":"Oomycete (Phytophthora infestans)",
        "steps":["⚠️ URGENT — start spray within 24 hours",
                 "Remove and burn severely infected plants",
                 "Spray Cymoxanil+Mancozeb (Curzate M8) 2.5g/L every 7 days × 4",
                 "Alternate with Metalaxyl+Mancozeb (Ridomil Gold) 2g/L × 3",
                 "Reduce irrigation, improve field drainage"],
        "products":[
            {"name":"Cymoxanil 8%+Mancozeb 64% WP (Curzate M8)","dose":"2.5 g/L","frequency":"Every 7 days × 4",
             "pack_size":"500g","price_inr":420,"coverage":"200L"},
            {"name":"Metalaxyl 8%+Mancozeb 64% WP (Ridomil Gold MZ)","dose":"2 g/L","frequency":"Every 7 days × 3",
             "pack_size":"500g","price_inr":680,"coverage":"250L"},
        ],
        "organic":"3% Bordeaux mixture + Trichoderma viride soil drench",
        "prevention":["Avoid low-lying waterlogged fields","Plant early-maturing variety in monsoon",
                      "Watch weather forecast — spray before rain"],
        "spray_schedule":"Day1: Curzate → Day7: Ridomil → Day14: Curzate → Day21: Assess",
        "cost_per_bigha":980,"cost_per_acre":3200,
    },
    "Tomato___Leaf_Mold": {
        "disease_name":"Leaf Mold","local_name":"Patti Mold","severity":"Medium",
        "recovery_days":"14–28","cause":"Fungal (Fulvia fulva)",
        "steps":["Increase ventilation in polyhouse",
                 "Spray Chlorothalonil 75% WP (Kavach) 2g/L every 10 days × 3",
                 "Apply Propiconazole 25% EC (Tilt) 1ml/L for severe infection"],
        "products":[
            {"name":"Chlorothalonil 75% WP (Kavach)","dose":"2 g/L","frequency":"Every 10 days × 3",
             "pack_size":"500g","price_inr":260,"coverage":"250L"},
            {"name":"Propiconazole 25% EC (Tilt)","dose":"1 ml/L","frequency":"Every 14 days × 2",
             "pack_size":"250ml","price_inr":480,"coverage":"250L"},
        ],
        "organic":"Diluted whey (1:9) spray every 5 days",
        "prevention":["Keep humidity below 85%","Space plants at 60 cm"],
        "spray_schedule":"Week1&2: Chlorothalonil → Week3: Propiconazole if needed",
        "cost_per_bigha":520,"cost_per_acre":1750,
    },
    "Tomato___Septoria_leaf_spot": {
        "disease_name":"Septoria Leaf Spot","local_name":"Septoria Dhabb","severity":"Medium",
        "recovery_days":"14–28","cause":"Fungal (Septoria lycopersici)",
        "steps":["Remove lower infected leaves","Spray Mancozeb 2.5g/L every 7 days","Alternate with Copper Oxychloride"],
        "products":[
            {"name":"Mancozeb 75% WP (Dithane M-45)","dose":"2.5 g/L","frequency":"Every 7 days × 3",
             "pack_size":"1kg","price_inr":220,"coverage":"400L"},
        ],
        "organic":"Neem oil 3ml/L every 7 days",
        "prevention":["Avoid wetting foliage","Mulch around plant base"],
        "spray_schedule":"Week1: Mancozeb → Week2: Copper → Week3: Mancozeb",
        "cost_per_bigha":380,"cost_per_acre":1280,
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "disease_name":"Spider Mite Infestation","local_name":"Makdi Kida","severity":"Medium-High",
        "recovery_days":"10–18","cause":"Pest (Tetranychus urticae)",
        "steps":["Spray strong water jet on leaf undersides","Apply Abamectin 1.9% EC (Vertimec) 0.5ml/L × 2",
                 "Follow with Spiromesifen (Oberon) 1ml/L","Repeat after 7 days if needed"],
        "products":[
            {"name":"Abamectin 1.9% EC (Vertimec)","dose":"0.5 ml/L","frequency":"Every 7 days × 2",
             "pack_size":"250ml","price_inr":880,"coverage":"500L"},
            {"name":"Dicofol 18.5% EC (Kelthane)","dose":"2 ml/L","frequency":"Every 10 days × 2",
             "pack_size":"500ml","price_inr":320,"coverage":"250L"},
        ],
        "organic":"Neem oil 5ml/L + soap 2ml/L; release predatory mites",
        "prevention":["Avoid excess nitrogen fertilizer","Monitor with magnifier weekly"],
        "spray_schedule":"Day1: Abamectin → Day7: Dicofol → Day14: Review",
        "cost_per_bigha":720,"cost_per_acre":2400,
    },
    "Tomato___Target_Spot": {
        "disease_name":"Target Spot","local_name":"Nishana Dhabb","severity":"Medium",
        "recovery_days":"14–25","cause":"Fungal (Corynespora cassiicola)",
        "steps":["Spray Azoxystrobin 23% SC 1ml/L every 10 days","Follow with Tebuconazole 25.9% EC 1ml/L"],
        "products":[
            {"name":"Azoxystrobin 23% SC (Amistar)","dose":"1 ml/L","frequency":"Every 10 days × 3",
             "pack_size":"100ml","price_inr":580,"coverage":"100L"},
        ],
        "organic":"1% Bordeaux mixture every 10 days",
        "prevention":["Good field drainage","Remove crop debris after harvest"],
        "spray_schedule":"Week1: Azoxystrobin → Week2: Tebuconazole",
        "cost_per_bigha":560,"cost_per_acre":1850,
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "disease_name":"Yellow Leaf Curl Virus (TYLCV)","local_name":"Peela Marod Rog","severity":"Very High",
        "recovery_days":"No cure — control vector; 30–45 days for new growth protection",
        "cause":"Viral (Begomovirus via whitefly)",
        "steps":["⚠️ REMOVE infected plants immediately",
                 "Control whitefly: spray Imidacloprid 17.8% SL (Confidor) 0.5ml/L every 7 days × 3",
                 "Install yellow sticky traps — 10 per bigha",
                 "Apply reflective silver mulch to repel whitefly",
                 "Next season: plant resistant variety Avtar / Naveen / Pusa Rohini"],
        "products":[
            {"name":"Imidacloprid 17.8% SL (Confidor)","dose":"0.5 ml/L","frequency":"Every 7 days × 3",
             "pack_size":"250ml","price_inr":560,"coverage":"500L"},
            {"name":"Thiamethoxam 25% WG (Actara)","dose":"0.3 g/L","frequency":"Every 10 days × 2",
             "pack_size":"100g","price_inr":480,"coverage":"333L"},
        ],
        "organic":"Neem oil 5ml/L to repel whitefly; remove infected plants",
        "prevention":["Use virus-free transplants","Install insect-proof net in nursery","Rogue immediately"],
        "spray_schedule":"Preventive weekly whitefly control from transplanting",
        "cost_per_bigha":820,"cost_per_acre":2750,
    },
    "Tomato___Tomato_mosaic_virus": {
        "disease_name":"Tomato Mosaic Virus (ToMV)","local_name":"Mozaik Rog","severity":"High",
        "recovery_days":"No cure — protect remaining crop over 30 days","cause":"Viral (Tobamovirus — contact spread)",
        "steps":["Remove and burn infected plants — do NOT compost",
                 "Disinfect hands and all tools with soap before working",
                 "Control aphid vector with Dimethoate 30% EC (Rogor) 2ml/L × 2"],
        "products":[
            {"name":"Dimethoate 30% EC (Rogor / Tafgor)","dose":"2 ml/L","frequency":"Every 10 days × 2",
             "pack_size":"500ml","price_inr":240,"coverage":"250L"},
        ],
        "organic":"Milk spray (1:9 dilution) on leaves as mild anti-viral coat",
        "prevention":["Use virus-tested seeds","Avoid tobacco plants near tomato"],
        "spray_schedule":"Preventive aphid control every 10 days",
        "cost_per_bigha":420,"cost_per_acre":1400,
    },
    "Tomato___healthy": {
        "disease_name":"Healthy","local_name":"Swasth Paudha","severity":"None",
        "recovery_days":"N/A","cause":"None",
        "steps":["No treatment needed. Continue regular crop management."],
        "products":[],"organic":"Preventive neem oil spray once a month",
        "prevention":["Water at base not on leaves","Monitor weekly","Balanced NPK as per soil test"],
        "spray_schedule":"Monthly preventive neem spray",
        "cost_per_bigha":80,"cost_per_acre":270,
    },
    # APPLE
    "Apple___Apple_scab": {
        "disease_name":"Apple Scab","local_name":"Seb ki Kharish","severity":"High",
        "recovery_days":"28–45","cause":"Fungal (Venturia inaequalis)",
        "steps":["Begin spray at green-tip/pink-bud stage (critical in HP)",
                 "Spray Captan 50% WP (Orthocide) 3g/L at 10-day intervals × 5–6",
                 "Apply Myclobutanil 10% WP (Systhane) 0.5g/L every 14 days × 3",
                 "Rake and burn fallen infected leaves every autumn"],
        "products":[
            {"name":"Captan 50% WP (Orthocide / Hicap)","dose":"3 g/L","frequency":"Every 10 days × 5–6",
             "pack_size":"1kg","price_inr":380,"coverage":"333L"},
            {"name":"Myclobutanil 10% WP (Systhane)","dose":"0.5 g/L","frequency":"Every 14 days × 3",
             "pack_size":"250g","price_inr":920,"coverage":"500L"},
        ],
        "organic":"Sulphur dust 25kg/acre; lime-sulphur spray in dormant season",
        "prevention":["Plant scab-resistant variety Scarlet Spur / Prima",
                      "Prune for open canopy to reduce humidity"],
        "spray_schedule":"Green-tip → Pink-bud → Full bloom → Petal-fall → +10 → +20 days (Captan)",
        "cost_per_bigha":2200,"cost_per_acre":7500,
    },
    "Apple___Black_rot": {
        "disease_name":"Black Rot","local_name":"Kala Sadna","severity":"High",
        "recovery_days":"30–50","cause":"Fungal (Botryosphaeria obtusa)",
        "steps":["Prune diseased branches 15cm below infection; seal cuts with copper paste",
                 "Spray Captan 50% WP 3g/L × 4","Apply Thiophanate-methyl 70% WP (Topsin-M) 1g/L × 2"],
        "products":[
            {"name":"Captan 50% WP (Orthocide)","dose":"3 g/L","frequency":"Every 10 days × 4",
             "pack_size":"1kg","price_inr":380,"coverage":"333L"},
            {"name":"Thiophanate-methyl 70% WP (Topsin-M)","dose":"1 g/L","frequency":"Every 14 days × 2",
             "pack_size":"500g","price_inr":560,"coverage":"500L"},
        ],
        "organic":"Bordeaux mixture 2% on wounds and branches",
        "prevention":["Remove mummified fruit from tree","Avoid wounding during harvest"],
        "spray_schedule":"Post-pruning Bordeaux → Week2: Captan → Week4: Topsin-M",
        "cost_per_bigha":1800,"cost_per_acre":6000,
    },
    "Apple___Cedar_apple_rust": {
        "disease_name":"Cedar Apple Rust","local_name":"Seb ka Zang","severity":"Medium",
        "recovery_days":"21–35","cause":"Fungal (Gymnosporangium juniperi-virginianae)",
        "steps":["Remove nearby juniper/cedar trees if possible (alternate host)",
                 "Spray Myclobutanil 10% WP 0.5g/L from pink-bud stage × 3",
                 "Alternate with Mancozeb 75% WP 2.5g/L"],
        "products":[
            {"name":"Myclobutanil 10% WP (Systhane)","dose":"0.5 g/L","frequency":"Every 14 days × 3",
             "pack_size":"250g","price_inr":920,"coverage":"500L"},
        ],
        "organic":"Neem oil 3ml/L + sulphur dust",
        "prevention":["Plant rust-resistant varieties","Remove galls from juniper in March"],
        "spray_schedule":"Pink-bud → Full-bloom → Petal-fall: Myclobutanil",
        "cost_per_bigha":1400,"cost_per_acre":4700,
    },
    "Apple___healthy": {
        "disease_name":"Healthy","local_name":"Swasth Ped","severity":"None",
        "recovery_days":"N/A","cause":"None",
        "steps":["Continue regular orchard management"],
        "products":[],"organic":"Dormant season oil spray for pest prevention",
        "prevention":["Annual pruning Dec–Jan","Soil test every 2 years"],
        "spray_schedule":"Preventive dormant spray + seasonal scab calendar",
        "cost_per_bigha":500,"cost_per_acre":1700,
    },
    # POTATO
    "Potato___Early_blight": {
        "disease_name":"Early Blight","local_name":"Ageti Jhulsa","severity":"Medium",
        "recovery_days":"14–21","cause":"Fungal (Alternaria solani)",
        "steps":["Spray Mancozeb 75% WP 2.5g/L every 7–10 days × 3",
                 "Alternate Chlorothalonil 75% WP 2g/L","Ensure proper earthing up"],
        "products":[
            {"name":"Mancozeb 75% WP (Dithane M-45)","dose":"2.5 g/L","frequency":"Every 7 days × 3",
             "pack_size":"1kg","price_inr":220,"coverage":"400L"},
        ],
        "organic":"1% Bordeaux mixture",
        "prevention":["Certified seed potato from HP Seed Corp","3-year crop rotation"],
        "spray_schedule":"Week1&2: Mancozeb → Week3: Chlorothalonil",
        "cost_per_bigha":420,"cost_per_acre":1400,
    },
    "Potato___Late_blight": {
        "disease_name":"Late Blight","local_name":"Picheti Jhulsa","severity":"Very High",
        "recovery_days":"21–35 (can wipe out crop in 10 days)","cause":"Oomycete (Phytophthora infestans)",
        "steps":["⚠️ EMERGENCY — spray within 24 hours of first sign",
                 "Apply Metalaxyl+Mancozeb (Ridomil Gold MZ) 2.5g/L × 3–4",
                 "Alternate Dimethomorph 50% WP (Acrobat) 1g/L",
                 "Earth up tubers to prevent spread","Burn severely infected plants"],
        "products":[
            {"name":"Metalaxyl 8%+Mancozeb 64% WP (Ridomil Gold MZ)","dose":"2.5 g/L","frequency":"Every 7 days × 3–4",
             "pack_size":"500g","price_inr":680,"coverage":"200L"},
            {"name":"Cymoxanil 8%+Mancozeb 64% WP (Curzate M8)","dose":"2.5 g/L","frequency":"Every 7 days × 3",
             "pack_size":"500g","price_inr":420,"coverage":"200L"},
        ],
        "organic":"Copper-based spray Bordeaux 3%; good field drainage",
        "prevention":["Watch weather — blight strikes in cool wet conditions",
                      "Plant tolerant variety Kufri Jyoti / Kufri Himalini"],
        "spray_schedule":"Day1: Ridomil → Day7: Curzate → Day14: Ridomil → Day21: Assess",
        "cost_per_bigha":1100,"cost_per_acre":3700,
    },
    "Potato___healthy": {
        "disease_name":"Healthy","local_name":"Swasth Alu","severity":"None",
        "recovery_days":"N/A","cause":"None",
        "steps":["Continue normal crop management"],
        "products":[],"organic":"Preventive Mancozeb spray at 45 DAS",
        "prevention":["Certified seed from HP Seed Corporation","Prophylactic spray in monsoon"],
        "spray_schedule":"Preventive at 45 DAS and 60 DAS",
        "cost_per_bigha":100,"cost_per_acre":340,
    },
    # PEPPER / CAPSICUM
    "Pepper,_bell___Bacterial_spot": {
        "disease_name":"Bacterial Spot","local_name":"Simla Mirch Bacterial Dhabb","severity":"High",
        "recovery_days":"21–35","cause":"Bacterial (Xanthomonas euvesicatoria)",
        "steps":["Remove infected material",
                 "Spray Copper Oxychloride 2.5g/L every 10 days × 3",
                 "Apply Kasugamycin 3% SL (Kasu-B) 2ml/L × 2"],
        "products":[
            {"name":"Copper Oxychloride 50% WP (Blitox)","dose":"2.5 g/L","frequency":"Every 10 days × 3",
             "pack_size":"500g","price_inr":180,"coverage":"200L"},
            {"name":"Kasugamycin 3% SL (Kasu-B)","dose":"2 ml/L","frequency":"Every 15 days × 2",
             "pack_size":"250ml","price_inr":420,"coverage":"125L"},
        ],
        "organic":"Neem cake soil application + copper spray",
        "prevention":["Disease-free transplants","Avoid working in wet field"],
        "spray_schedule":"Week1&3: Copper → Week2: Kasugamycin",
        "cost_per_bigha":580,"cost_per_acre":1950,
    },
    "Pepper,_bell___healthy": {
        "disease_name":"Healthy","local_name":"Swasth Simla Mirch","severity":"None",
        "recovery_days":"N/A","cause":"None",
        "steps":["Continue regular care"],
        "products":[],"organic":"Monthly neem spray preventive",
        "prevention":["Stake plants for support","Balanced NPK feeding"],
        "spray_schedule":"Monthly preventive",
        "cost_per_bigha":80,"cost_per_acre":270,
    },
}

# Fallback for classes not in treatment DB
def _get_treatment(class_name: str) -> dict:
    if class_name in TREATMENT_DB:
        return TREATMENT_DB[class_name]
    # Construct minimal fallback
    parts = class_name.split("___")
    crop  = parts[0].replace("_"," ") if parts else "Unknown"
    cond  = parts[1].replace("_"," ") if len(parts) > 1 else "Unknown condition"
    is_healthy = "healthy" in class_name.lower()
    return {
        "disease_name": "Healthy" if is_healthy else cond,
        "local_name": "N/A", "severity": "None" if is_healthy else "Unknown",
        "recovery_days": "N/A" if is_healthy else "Consult KVK",
        "cause": "None" if is_healthy else "Unknown",
        "steps": ["Plant appears healthy — continue regular care."] if is_healthy else
                 ["Contact nearest Krishi Vigyan Kendra (KVK) for guidance."],
        "products": [],
        "organic": "Monthly neem oil spray as preventive.",
        "prevention": ["Regular monitoring","Field hygiene"],
        "spray_schedule": "Monthly preventive spray",
        "cost_per_bigha": 80 if is_healthy else 500,
        "cost_per_acre":  270 if is_healthy else 1700,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  PYDANTIC SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────

class CostRequest(BaseModel):
    crop_name:              str   = Field("tomato",   description="e.g. tomato, apple, strawberry")
    district:               str   = Field("Shimla",   description="HP district name")
    land_area_acre:         float = Field(1.0,    gt=0, le=50)
    duration_months:        Optional[int]   = Field(None, ge=2, le=12,
                                description="Leave null to use crop default")
    land_owned:             int   = Field(0,  ge=0, le=1, description="1=owned 0=rented")
    rent_per_acre_year:     float = Field(0,  ge=0,  description="Annual rent if not owned (₹)")
    hired_workers:          int   = Field(2,  ge=0, le=30)
    family_workers:         int   = Field(2,  ge=0, le=20)
    daily_wage_inr:         float = Field(350, ge=100, le=800)
    self_work_hrs_per_day:  float = Field(3,  ge=0, le=10)
    seed_quantity:          Optional[int]   = Field(None, ge=1)
    water_hrs_per_day:      float = Field(4,  ge=0, le=12)
    irrigation_type:        str   = Field("borewell")
    fertilizer_cost_inr:    Optional[float] = Field(None, ge=0,
                                description="Leave null to use crop average")
    organic_fertilizer_used:int   = Field(0, ge=0, le=1)
    organic_fert_cost_inr:  float = Field(0, ge=0)
    pesticide_sprays:       int   = Field(5, ge=0, le=20)
    pesticide_cost_inr:     Optional[float] = Field(None, ge=0)
    insecticide_cost_inr:   Optional[float] = Field(None, ge=0)
    spray_cost_inr:         Optional[float] = Field(None, ge=0)
    tractor_mode:           str   = Field("rented")
    tractor_hours:          float = Field(10, ge=0, le=100)
    harvesting_cost_inr:    Optional[float] = Field(None, ge=0)
    storage_cost_inr:       float = Field(1500, ge=0)
    transport_to_market_inr:Optional[float] = Field(None, ge=0)
    mandi_commission_pct:   float = Field(2.0, ge=0, le=10)
    misc_cost_inr:          float = Field(6000, ge=0)
    insurance_taken:        int   = Field(0, ge=0, le=1)
    insurance_cost_inr:     float = Field(0, ge=0)
    subsidy_scheme:         str   = Field("none")
    subsidy_amount_inr:     float = Field(0, ge=0)
    season:                 str   = Field("kharif")
    soil_type:              str   = Field("loamy")

    @field_validator("crop_name")
    @classmethod
    def val_crop(cls, v):
        v = v.lower().strip()
        if v not in CROPS_AND_FRUITS:
            raise ValueError(f"Unknown crop '{v}'. Valid: {list(CROPS_AND_FRUITS.keys())}")
        return v

    @field_validator("district")
    @classmethod
    def val_dist(cls, v):
        if v not in HP_DISTRICTS:
            raise ValueError(f"Unknown district '{v}'. Valid: {list(HP_DISTRICTS.keys())}")
        return v

    @field_validator("irrigation_type")
    @classmethod
    def val_irr(cls, v):
        if v not in IRRIGATION_TYPES:
            raise ValueError(f"Unknown irrigation '{v}'. Valid: {list(IRRIGATION_TYPES.keys())}")
        return v

    @field_validator("tractor_mode")
    @classmethod
    def val_tractor(cls, v):
        if v not in TRACTOR_MODES:
            raise ValueError(f"Unknown tractor mode '{v}'. Valid: {list(TRACTOR_MODES.keys())}")
        return v

    @field_validator("subsidy_scheme")
    @classmethod
    def val_subsidy(cls, v):
        if v not in SUBSIDY_OPTS:
            raise ValueError(f"Unknown subsidy '{v}'. Valid: {SUBSIDY_OPTS}")
        return v


# ─────────────────────────────────────────────────────────────────────────────
#  FastAPI APP
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title        = "KisaanAI API v2",
    description  = (
        "## 🌿 KisaanAI — Himachal Pradesh Agricultural Intelligence\n\n"
        "**Disease Detection**: ResNet9 CNN trained on New Plant Diseases Dataset "
        "(38+ classes, 99.39% accuracy).\n\n"
        "**Crop Cost Estimator**: GBM model trained on 20,000 HP records "
        "(R²=0.99, MAPE≈3.9%). Predicts **TOTAL cost for complete growing season** "
        "covering vegetables AND fruits.\n\n"
        "**Crops**: tomato, capsicum, potato, pea, maize, wheat, ginger, garlic, "
        "onion, cabbage, cauliflower\n\n"
        "**Fruits**: apple, mango, litchi, plum, peach, pear, strawberry, walnut, kiwi, cherry"
    ),
    version      = "2.0.0",
    docs_url     = "/docs",
    redoc_url    = "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ── Startup: pre-load models ─────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    log.info("Starting KisaanAI API v2 …")
    # pre-load cost model
    try:
        from ml.crop_cost_ml import _load as cost_load
        cost_load("gbm")
        log.info("Cost model loaded ✓")
    except Exception as e:
        log.warning("Cost model not pre-loaded: %s", e)
    # pre-load disease model (optional — will try)
    _load_disease_model()


# ─────────────────────────────────────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    return {
        "service"  : "KisaanAI API v2",
        "status"   : "running",
        "endpoints": {
            "disease_predict" : "POST /disease/predict  (upload leaf image)",
            "disease_classes" : "GET  /disease/classes",
            "cost_predict"    : "POST /cost/predict",
            "cost_benchmark"  : "GET  /cost/benchmark",
            "crops"           : "GET  /crops",
            "districts"       : "GET  /districts",
            "docs"            : "GET  /docs",
        },
        "disease_model_loaded": DISEASE_AVAILABLE,
    }


@app.get("/crops", tags=["Info"])
def list_crops():
    """All crops + fruits supported by the cost estimator."""
    result = {}
    for name, info in CROPS_AND_FRUITS.items():
        result[name] = {
            "type"             : info["type"],
            "duration_months"  : {"min": info["dur"][0], "max": info["dur"][1]},
            "yield_quintal"    : {"min": info["yield_q"][0], "max": info["yield_q"][1]},
            "market_price_inr" : {"min": info["price_q"][0], "max": info["price_q"][1]},
            "seed_unit_cost_inr": info["seed_unit"],
        }
    return result


@app.get("/districts", tags=["Info"])
def list_districts():
    """HP districts with labour rate, rent range and altitude zone."""
    return {
        name: {
            "rent_per_acre_year_inr": {"min": info["rent_acre"][0], "max": info["rent_acre"][1]},
            "labor_wage_per_day_inr": {"min": info["labor_day"][0], "max": info["labor_day"][1]},
            "altitude_zone"         : info["altitude"],
            "market_access_factor"  : info["mkt_factor"],
            "altitude_cost_factor"  : ALTITUDE_COST_FACTOR[info["altitude"]],
        }
        for name, info in HP_DISTRICTS.items()
    }


# ─── Disease Detection ───────────────────────────────────────────────────────

@app.post("/disease/predict", tags=["Disease Detection"])
async def disease_predict(file: UploadFile = File(..., description="Leaf image (JPG/PNG)")):
    """
    ## Leaf Disease Detection

    Upload a leaf photo → get:
    - Top-5 class predictions with confidence
    - Disease name, severity, recovery time
    - Complete HP-specific treatment protocol
    - Pesticide recommendations with prices (₹)
    - Spray schedule
    - Estimated treatment cost per bigha / acre

    **Model**: ResNet9 | **Accuracy**: 99.39% | **Classes**: 38+
    """
    if file.content_type not in {"image/jpeg","image/jpg","image/png","image/webp"}:
        raise HTTPException(400, detail=f"Invalid file type: {file.content_type}. Use JPEG/PNG.")

    img_bytes = await file.read()
    if len(img_bytes) < 1000:
        raise HTTPException(400, detail="File too small or empty.")
    if len(img_bytes) > 15 * 1024 * 1024:
        raise HTTPException(400, detail="File too large (max 15 MB).")

    try:
        result = _infer_disease(img_bytes)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, detail=f"Inference error: {e}")

    top_class = result["top_class"]
    treatment = _get_treatment(top_class)

    return {
        "status"          : "success",
        "filename"        : file.filename,
        "model"           : "ResNet9",
        "accuracy"        : "99.39%",
        "top_predictions" : result["predictions"],
        "detected_class"  : top_class,
        "confidence"      : round(result["top_confidence"] * 100, 2),
        "treatment"       : {
            "disease_name"         : treatment["disease_name"],
            "local_name"           : treatment["local_name"],
            "severity"             : treatment["severity"],
            "estimated_recovery"   : treatment["recovery_days"],
            "cause"                : treatment["cause"],
            "treatment_steps"      : treatment["steps"],
            "recommended_products" : treatment["products"],
            "organic_alternative"  : treatment["organic"],
            "preventive_tips"      : treatment["prevention"],
            "spray_schedule"       : treatment["spray_schedule"],
            "estimated_cost_inr"   : {
                "per_bigha": treatment["cost_per_bigha"],
                "per_acre" : treatment["cost_per_acre"],
            },
        }
    }


@app.get("/disease/classes", tags=["Disease Detection"])
def disease_classes():
    """List all disease classes the model can predict."""
    _load_disease_model()
    classes = _disease_classes or list(TREATMENT_DB.keys())
    return {
        "total": len(classes),
        "classes": [
            {
                "index"    : i,
                "class_name": c,
                "has_treatment": c in TREATMENT_DB,
                "severity" : TREATMENT_DB.get(c, {}).get("severity", "N/A"),
            }
            for i, c in enumerate(classes)
        ]
    }


# ─── Cost Prediction ─────────────────────────────────────────────────────────

@app.post("/cost/predict", tags=["Cost Estimator"])
def cost_predict(req: CostRequest):
    """
    ## Full Crop / Fruit Growing Cost Prediction

    Predicts **TOTAL cost for the complete growing season** (not monthly).

    Example: 5-month tomato season → returns full 5-month cost.

    Returns:
    - Predicted total cost (₹)
    - Cost per acre, cost per month
    - Itemised breakdown (labour, seeds, irrigation, fertilizer, pesticides, ...)
    - Monthly cash-flow spread
    - Revenue & profit estimate
    - Model R² and confidence

    **Model**: GradientBoosting | **R² = 0.99** | **MAPE ≈ 3.9%**
    """
    inp = req.model_dump()

    # Fill in duration default from crop if not provided
    if inp.get("duration_months") is None:
        crop = CROPS_AND_FRUITS[inp["crop_name"]]
        inp["duration_months"] = (crop["dur"][0] + crop["dur"][1]) // 2

    try:
        result = _predict_cost(inp, model_type="gbm")
    except FileNotFoundError as e:
        raise HTTPException(503, detail=str(e))
    except Exception as e:
        raise HTTPException(500, detail=f"Prediction error: {e}")

    # Load meta for model stats
    meta_path = MODELS_DIR / "cost_estimator_gbm_meta.json"
    model_r2   = 0.99
    model_mape = 3.85
    if meta_path.exists():
        with open(meta_path) as f:
            m = json.load(f)
            model_r2   = m.get("test_r2",  0.99)
            model_mape = m.get("test_mape", 3.85)

    crop_info = CROPS_AND_FRUITS[req.crop_name]
    return {
        "status"          : "success",
        "model"           : "GradientBoosting",
        "model_r2"        : round(model_r2, 4),
        "model_mape_pct"  : round(model_mape, 2),
        "inputs_summary"  : {
            "crop"            : req.crop_name,
            "crop_type"       : crop_info["type"],
            "district"        : req.district,
            "land_area_acre"  : req.land_area_acre,
            "duration_months" : inp["duration_months"],
            "total_working_days": inp["duration_months"] * 26,
            "season"          : req.season,
        },
        "prediction"      : {
            "total_cost_inr"        : result["predicted_total_cost_inr"],
            "cost_per_acre_inr"     : result["cost_per_acre_inr"],
            "cost_per_month_inr"    : result["cost_per_month_inr"],
            "confidence_range_inr"  : {
                "low" : round(result["predicted_total_cost_inr"] * 0.92),
                "high": round(result["predicted_total_cost_inr"] * 1.08),
            },
        },
        "revenue_estimate": {
            "estimated_revenue_inr" : result["estimated_revenue_inr"],
            "estimated_profit_inr"  : result["estimated_profit_inr"],
            "roi_percent"           : result["roi_percent"],
            "market_price_range_inr": {
                "min": crop_info["price_q"][0],
                "max": crop_info["price_q"][1],
            },
            "yield_range_quintal"   : {
                "min": crop_info["yield_q"][0],
                "max": crop_info["yield_q"][1],
            },
        },
        "cost_breakdown_inr" : result["breakdown_inr"],
        "monthly_cashflow_inr": result["monthly_cashflow_inr"],
    }


@app.get("/cost/benchmark", tags=["Cost Estimator"])
def cost_benchmark(crop: Optional[str] = Query(None, description="Filter by crop name")):
    """
    Average cost, yield, price and profitability benchmarks
    derived from the 20,000-record HP dataset.
    """
    csv_path = DATA_DIR / "himachal_crop_cost_20k.csv"
    if not csv_path.exists():
        raise HTTPException(503, detail="Dataset not generated. Run crop_cost_ml.py first.")

    df = pd.read_csv(csv_path)
    if crop:
        crop = crop.lower().strip()
        df = df[df["crop_name"] == crop]
        if df.empty:
            raise HTTPException(404, detail=f"Crop '{crop}' not found in dataset.")

    grp = df.groupby("crop_name").agg(
        avg_total_cost         =("total_cost_inr",           "mean"),
        avg_cost_per_acre      =("cost_per_acre_inr",        "mean"),
        median_cost            =("total_cost_inr",           "median"),
        avg_yield_quintal      =("expected_yield_quintal",   "mean"),
        avg_market_price       =("market_price_per_quintal_inr","mean"),
        avg_revenue            =("gross_revenue_inr",        "mean"),
        avg_profit             =("net_profit_inr",           "mean"),
        avg_roi_pct            =("roi_percent",              "mean"),
        profitable_pct         =("net_profit_inr",    lambda x: (x>0).mean()*100),
        avg_duration_months    =("duration_months",          "mean"),
        n_records              =("total_cost_inr",           "count"),
        crop_type              =("crop_type",                "first"),
    ).reset_index().round(2)

    records = grp.to_dict(orient="records")
    return {
        "note"    : "Based on 20,000 synthetic records calibrated to HP 2024-25 prices. "
                    "Total cost = complete growing season (not monthly).",
        "records" : records,
        "total_crops": len(records),
    }


@app.get("/cost/crops", tags=["Cost Estimator"])
def cost_crops():
    """All crops and fruits available for cost estimation with valid input ranges."""
    result = {}
    for name, info in CROPS_AND_FRUITS.items():
        dist_sample = HP_DISTRICTS["Shimla"]
        result[name] = {
            "type"               : info["type"],
            "duration_months"    : {"min": info["dur"][0], "max": info["dur"][1]},
            "yield_quintal_acre" : {"min": info["yield_q"][0], "max": info["yield_q"][1]},
            "market_price_inr"   : {"min": info["price_q"][0], "max": info["price_q"][1]},
            "seed_unit_cost_inr" : info["seed_unit"],
            "irrigation_types"   : list(IRRIGATION_TYPES.keys()),
            "tractor_modes"      : list(TRACTOR_MODES.keys()),
            "subsidy_schemes"    : SUBSIDY_OPTS,
            "districts"          : list(HP_DISTRICTS.keys()),
        }
    return result
