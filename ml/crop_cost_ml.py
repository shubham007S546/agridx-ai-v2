"""
crop_cost_ml.py  —  KisaanAI v2
================================
Himachal Pradesh Crop + Fruit Production Cost Estimator.

KEY FIX vs v1:
  - ALL costs are for the COMPLETE growing cycle (not per-month).
  - e.g. irrigation = water_hrs * cost_per_hr * total_working_days_in_season
  - labour       = hired_workers * daily_wage * total_working_days
  - This means the prediction = "how much money do I need to grow this crop start to finish"

Covers:
  Crops  : tomato, capsicum, potato, pea, maize, wheat, ginger, garlic, onion, cabbage, cauliflower
  Fruits : apple, mango, litchi, plum, peach, pear, strawberry, walnut, kiwi, cherry

Run:
    python crop_cost_ml.py                          # default 20k rows, GBM
    python crop_cost_ml.py --rows 30000 --model rf  # RF
"""
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# ─── Paths ─────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATA_DIR   = ROOT / "data"
MODELS_DIR.mkdir(exist_ok=True, parents=True)
DATA_DIR.mkdir(exist_ok=True,   parents=True)

# ─── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  DOMAIN DATA  —  All prices INR, HP 2024-25 calibrated
# ─────────────────────────────────────────────────────────────────────────────

# dur            = (min_months, max_months) for ONE full growing cycle
# seed_unit_cost = cost per unit (packet/kg/sapling) — used * qty * area
# fert_season    = (min, max) TOTAL fertilizer spend for the full season per acre
# pest_season    = (min, max) TOTAL pesticide + spray spend per season per acre
# yield_q        = quintals per acre per season
# price_q        = INR per quintal at mandi
# water_hr_day   = hours of irrigation per day during active growing period

CROPS_AND_FRUITS = {
    # ───── VEGETABLES / FIELD CROPS ─────────────────────────────────────────
    "tomato"     : dict(type="vegetable", dur=(4,7),  seed_unit=120,  seed_qty=(3,8),
                        fert_season=(12000,55000), pest_season=(6000,28000),
                        yield_q=(60,180),  price_q=(600,2800),  water_hr_day=(3,8)),
    "capsicum"   : dict(type="vegetable", dur=(4,7),  seed_unit=150,  seed_qty=(3,8),
                        fert_season=(14000,60000), pest_season=(7000,30000),
                        yield_q=(50,140),  price_q=(800,3500),  water_hr_day=(3,8)),
    "potato"     : dict(type="vegetable", dur=(3,5),  seed_unit=800,  seed_qty=(4,12),
                        fert_season=(15000,65000), pest_season=(8000,35000),
                        yield_q=(80,200),  price_q=(500,1800),  water_hr_day=(2,6)),
    "pea"        : dict(type="vegetable", dur=(3,5),  seed_unit=90,   seed_qty=(4,10),
                        fert_season=(8000,40000),  pest_season=(4000,18000),
                        yield_q=(30,80),   price_q=(1000,4000), water_hr_day=(2,5)),
    "maize"      : dict(type="field",     dur=(3,5),  seed_unit=180,  seed_qty=(2,5),
                        fert_season=(6000,30000),  pest_season=(2500,14000),
                        yield_q=(20,55),   price_q=(1400,2200), water_hr_day=(2,5)),
    "wheat"      : dict(type="field",     dur=(4,6),  seed_unit=25,   seed_qty=(40,60),
                        fert_season=(6000,28000),  pest_season=(2000,12000),
                        yield_q=(15,35),   price_q=(2015,2300), water_hr_day=(2,4)),
    "ginger"     : dict(type="vegetable", dur=(7,10), seed_unit=60,   seed_qty=(8,20),
                        fert_season=(12000,65000), pest_season=(10000,38000),
                        yield_q=(60,130),  price_q=(1500,4500), water_hr_day=(3,7)),
    "garlic"     : dict(type="vegetable", dur=(5,8),  seed_unit=70,   seed_qty=(6,15),
                        fert_season=(10000,50000), pest_season=(5000,24000),
                        yield_q=(40,100),  price_q=(1200,4000), water_hr_day=(2,6)),
    "onion"      : dict(type="vegetable", dur=(4,6),  seed_unit=100,  seed_qty=(3,8),
                        fert_season=(9000,42000),  pest_season=(5000,22000),
                        yield_q=(50,120),  price_q=(800,3500),  water_hr_day=(2,6)),
    "cabbage"    : dict(type="vegetable", dur=(3,5),  seed_unit=80,   seed_qty=(2,6),
                        fert_season=(8000,38000),  pest_season=(4000,18000),
                        yield_q=(60,150),  price_q=(600,2500),  water_hr_day=(2,5)),
    "cauliflower": dict(type="vegetable", dur=(3,5),  seed_unit=90,   seed_qty=(2,6),
                        fert_season=(9000,42000),  pest_season=(5000,20000),
                        yield_q=(50,130),  price_q=(700,3000),  water_hr_day=(2,5)),
    # ───── FRUITS ────────────────────────────────────────────────────────────
    "apple"      : dict(type="fruit",     dur=(6,9),  seed_unit=150,  seed_qty=(20,60),
                        fert_season=(18000,80000), pest_season=(20000,60000),
                        yield_q=(40,160),  price_q=(2500,7000), water_hr_day=(4,10)),
    "mango"      : dict(type="fruit",     dur=(5,7),  seed_unit=200,  seed_qty=(15,40),
                        fert_season=(14000,65000), pest_season=(12000,45000),
                        yield_q=(50,180),  price_q=(1500,5000), water_hr_day=(3,8)),
    "litchi"     : dict(type="fruit",     dur=(4,6),  seed_unit=180,  seed_qty=(15,35),
                        fert_season=(12000,60000), pest_season=(10000,40000),
                        yield_q=(30,100),  price_q=(2000,6000), water_hr_day=(3,7)),
    "plum"       : dict(type="fruit",     dur=(5,7),  seed_unit=160,  seed_qty=(15,40),
                        fert_season=(12000,55000), pest_season=(10000,38000),
                        yield_q=(35,100),  price_q=(1800,5500), water_hr_day=(3,7)),
    "peach"      : dict(type="fruit",     dur=(4,6),  seed_unit=150,  seed_qty=(15,40),
                        fert_season=(12000,55000), pest_season=(10000,38000),
                        yield_q=(40,120),  price_q=(1500,5000), water_hr_day=(3,7)),
    "pear"       : dict(type="fruit",     dur=(5,7),  seed_unit=160,  seed_qty=(15,40),
                        fert_season=(12000,58000), pest_season=(10000,40000),
                        yield_q=(35,110),  price_q=(1800,6000), water_hr_day=(3,7)),
    "strawberry" : dict(type="fruit",     dur=(4,6),  seed_unit=12,   seed_qty=(800,3000),
                        fert_season=(16000,70000), pest_season=(12000,45000),
                        yield_q=(30,100),  price_q=(3000,9000), water_hr_day=(3,7)),
    "walnut"     : dict(type="fruit",     dur=(6,9),  seed_unit=200,  seed_qty=(10,30),
                        fert_season=(10000,48000), pest_season=(8000,32000),
                        yield_q=(20,60),   price_q=(4000,12000),water_hr_day=(2,6)),
    "kiwi"       : dict(type="fruit",     dur=(6,9),  seed_unit=250,  seed_qty=(15,40),
                        fert_season=(15000,68000), pest_season=(12000,42000),
                        yield_q=(30,90),   price_q=(3500,10000),water_hr_day=(4,9)),
    "cherry"     : dict(type="fruit",     dur=(4,6),  seed_unit=180,  seed_qty=(15,35),
                        fert_season=(14000,60000), pest_season=(12000,40000),
                        yield_q=(20,70),   price_q=(5000,15000),water_hr_day=(3,7)),
}

HP_DISTRICTS = {
    "Shimla"      : dict(rent_acre=(12000,40000), labor_day=(300,450), altitude="high",     mkt_factor=0.80),
    "Kullu"       : dict(rent_acre=(10000,35000), labor_day=(280,420), altitude="high",     mkt_factor=0.75),
    "Mandi"       : dict(rent_acre=(8000,28000),  labor_day=(260,380), altitude="mid",      mkt_factor=0.65),
    "Kangra"      : dict(rent_acre=(14000,45000), labor_day=(250,360), altitude="low_mid",  mkt_factor=0.80),
    "Solan"       : dict(rent_acre=(16000,55000), labor_day=(280,400), altitude="mid",      mkt_factor=0.90),
    "Sirmaur"     : dict(rent_acre=(7000,25000),  labor_day=(240,350), altitude="mid",      mkt_factor=0.60),
    "Hamirpur"    : dict(rent_acre=(9000,30000),  labor_day=(230,340), altitude="low_mid",  mkt_factor=0.65),
    "Una"         : dict(rent_acre=(12000,42000), labor_day=(220,330), altitude="low",      mkt_factor=0.75),
    "Bilaspur"    : dict(rent_acre=(8000,28000),  labor_day=(220,330), altitude="low_mid",  mkt_factor=0.60),
    "Chamba"      : dict(rent_acre=(5000,18000),  labor_day=(260,380), altitude="high",     mkt_factor=0.45),
    "Lahaul_Spiti": dict(rent_acre=(3000,12000),  labor_day=(320,480), altitude="very_high",mkt_factor=0.30),
    "Kinnaur"     : dict(rent_acre=(6000,22000),  labor_day=(300,450), altitude="very_high",mkt_factor=0.50),
}

ALTITUDE_COST_FACTOR = {
    "low":1.00, "low_mid":1.04, "mid":1.08, "high":1.15, "very_high":1.25,
}

IRRIGATION_TYPES = {
    "borewell" : dict(cost_per_hr=(40,100)),
    "canal"    : dict(cost_per_hr=(15,45)),
    "drip"     : dict(cost_per_hr=(8,25)),
    "rain_fed" : dict(cost_per_hr=(0,5)),
    "tank_pond": dict(cost_per_hr=(20,60)),
}

TRACTOR_MODES = {
    "owned"  : dict(cost_per_hr=(150,250)),
    "rented" : dict(cost_per_hr=(400,700)),
    "bullock": dict(cost_per_hr=(120,200)),
    "none"   : dict(cost_per_hr=(0,0)),
}

SOIL_TYPES     = ["loamy","sandy_loam","clay_loam","red_laterite","alluvial"]
SEASONS        = ["rabi","kharif","zaid"]
SUBSIDY_OPTS   = ["none","PM_KISAN","RKVY","NHM","PMKSY"]


def _farm_size(acres: float) -> str:
    if acres < 1.0: return "marginal"
    if acres < 2.0: return "small"
    if acres < 5.0: return "medium"
    return "large"


# ─────────────────────────────────────────────────────────────────────────────
#  DATASET GENERATION  —  TOTAL-DURATION costs
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(n: int = 20_000, seed: int = 42) -> pd.DataFrame:
    log.info("Generating %d rows (seed=%d) …", n, seed)
    rng = np.random.RandomState(seed)

    crop_names  = rng.choice(list(CROPS_AND_FRUITS.keys()), n)
    dist_names  = rng.choice(list(HP_DISTRICTS.keys()), n)

    rows = []
    for i in range(n):
        ck   = crop_names[i]
        dk   = dist_names[i]
        crop = CROPS_AND_FRUITS[ck]
        dist = HP_DISTRICTS[dk]

        # ── Farm basics ────────────────────────────────────────────────────
        land_area_acre  = round(float(rng.uniform(0.25, 8.0)), 2)
        land_owned      = rng.random() < 0.55
        duration_months = int(rng.randint(*crop["dur"]))
        # Total days in the growing cycle (26 working days / month approx)
        total_days      = duration_months * 26
        season          = rng.choice(SEASONS)
        soil_type       = rng.choice(SOIL_TYPES)
        crop_type       = crop["type"]   # vegetable / field / fruit

        # ── Land rent (for FULL DURATION) ─────────────────────────────────
        # rent is per-acre per YEAR → prorate to duration
        rent_per_acre_year = float(rng.uniform(*dist["rent_acre"]))
        land_rent_inr = 0.0
        if not land_owned:
            land_rent_inr = round(rent_per_acre_year * land_area_acre * (duration_months / 12), 2)

        # ── Labour (TOTAL for season) ──────────────────────────────────────
        daily_wage          = round(float(rng.uniform(*dist["labor_day"])), 2)
        hired_workers       = int(rng.randint(0, 10))
        family_workers      = int(rng.randint(0, 6))
        self_hrs_per_day    = round(float(rng.uniform(0, 7)), 2)
        # Hired labour: workers × wage × total_days
        labor_cost_inr      = round(hired_workers * daily_wage * total_days, 2)
        # Self labour opportunity cost (₹80/hr assumed)
        self_labor_cost_inr = round(self_hrs_per_day * 80.0 * total_days, 2)

        # ── Seeds / Saplings (TOTAL for plot) ─────────────────────────────
        seed_qty            = int(rng.randint(*crop["seed_qty"]))
        seed_cost_inr       = round(seed_qty * crop["seed_unit"] * land_area_acre, 2)

        # ── Irrigation (TOTAL for season) ─────────────────────────────────
        irr_type            = rng.choice(list(IRRIGATION_TYPES.keys()))
        water_hrs_day       = round(float(rng.uniform(*crop["water_hr_day"])), 2)
        cost_per_hr         = round(float(rng.uniform(*IRRIGATION_TYPES[irr_type]["cost_per_hr"])), 2)
        # TOTAL = hrs/day × cost/hr × total_days × area
        water_cost_inr      = round(water_hrs_day * cost_per_hr * total_days * land_area_acre, 2)

        # ── Fertilizer (TOTAL for season per acre) ─────────────────────────
        fert_per_acre       = round(float(rng.uniform(*crop["fert_season"])), 2)
        fertilizer_cost_inr = round(fert_per_acre * land_area_acre, 2)
        organic_used        = rng.random() < 0.35
        organic_cost_inr    = round(float(rng.uniform(2000,15000)) * land_area_acre, 2) if organic_used else 0.0

        # ── Pesticides (TOTAL for season) ──────────────────────────────────
        pest_per_acre       = round(float(rng.uniform(*crop["pest_season"])), 2)
        pesticide_cost_inr  = round(pest_per_acre * land_area_acre, 2)
        insecticide_cost_inr= round(float(rng.uniform(500,8000)) * land_area_acre, 2)
        spray_cost_inr      = round(float(rng.uniform(500,6000)) * land_area_acre, 2)
        pesticide_sprays    = int(rng.randint(1,15))

        # ── Tractor (TOTAL hours in season) ───────────────────────────────
        tractor_mode        = rng.choice(list(TRACTOR_MODES.keys()))
        tractor_hours       = round(float(rng.uniform(0, 40)), 1)
        tractor_rate        = round(float(rng.uniform(*TRACTOR_MODES[tractor_mode]["cost_per_hr"])), 2)
        tractor_cost_inr    = round(tractor_hours * tractor_rate, 2)

        # ── Post-harvest & logistics ───────────────────────────────────────
        harvest_cost_inr    = round(float(rng.uniform(1000,18000)) * land_area_acre, 2)
        storage_cost_inr    = round(float(rng.uniform(0,8000)), 2)
        mkt_factor          = dist["mkt_factor"]
        transport_inr       = round(float(rng.uniform(800,16000)) / mkt_factor * land_area_acre, 2)
        mandi_comm_pct      = round(float(rng.uniform(1.5,3.0)), 2)

        # ── Misc & insurance ──────────────────────────────────────────────
        misc_cost_inr       = round(float(rng.uniform(1000,22000)), 2)
        insurance_taken     = rng.random() < 0.30
        insurance_inr       = round(float(rng.uniform(1500,8000)), 2) if insurance_taken else 0.0

        # ── Subsidy ───────────────────────────────────────────────────────
        subsidy_scheme      = rng.choice(SUBSIDY_OPTS, p=[0.50,0.20,0.10,0.10,0.10])
        sub_map = {"none":0,"PM_KISAN":2000,
                   "RKVY":float(rng.uniform(5000,25000)),
                   "NHM":float(rng.uniform(8000,40000)),
                   "PMKSY":float(rng.uniform(4000,20000))}
        subsidy_inr         = round(sub_map[subsidy_scheme], 2)

        # ── Revenue ───────────────────────────────────────────────────────
        alt_factor          = ALTITUDE_COST_FACTOR[dist["altitude"]]
        yield_qtl           = round(float(rng.uniform(*crop["yield_q"])) * land_area_acre, 2)
        mkt_price_qtl       = round(float(rng.uniform(*crop["price_q"])), 2)
        gross_revenue       = round(yield_qtl * mkt_price_qtl, 2)
        mandi_comm_inr      = round(gross_revenue * mandi_comm_pct / 100, 2)

        # ── TOTAL COST for FULL GROWING SEASON ────────────────────────────
        base_cost = (
            land_rent_inr + labor_cost_inr + self_labor_cost_inr +
            seed_cost_inr + water_cost_inr + fertilizer_cost_inr +
            organic_cost_inr + pesticide_cost_inr + insecticide_cost_inr +
            spray_cost_inr + tractor_cost_inr + harvest_cost_inr +
            storage_cost_inr + transport_inr + mandi_comm_inr +
            misc_cost_inr + insurance_inr
        )
        noise           = float(rng.normal(0, 6000))
        total_cost_inr  = max(20000.0, round((base_cost * alt_factor + noise) - subsidy_inr, 2))
        net_profit_inr  = round(gross_revenue - total_cost_inr, 2)
        roi_pct         = round(net_profit_inr / total_cost_inr * 100, 2) if total_cost_inr > 0 else 0.0

        # cost per acre (useful benchmark)
        cost_per_acre   = round(total_cost_inr / land_area_acre, 2)

        rows.append({
            # identifiers / categoricals
            "crop_name"                   : ck,
            "crop_type"                   : crop_type,
            "district"                    : dk,
            "season"                      : season,
            "soil_type"                   : soil_type,
            "farm_size_category"          : _farm_size(land_area_acre),
            "altitude_zone"               : dist["altitude"],
            "irrigation_type"             : irr_type,
            "tractor_mode"                : tractor_mode,
            "subsidy_scheme"              : subsidy_scheme,
            # land
            "land_area_acre"              : land_area_acre,
            "land_owned"                  : int(land_owned),
            "land_rent_inr"               : land_rent_inr,
            # time
            "duration_months"             : duration_months,
            "total_working_days"          : total_days,
            # seed
            "seed_quantity"               : seed_qty,
            "seed_unit_cost_inr"          : crop["seed_unit"],
            "seed_cost_inr"               : seed_cost_inr,
            # labour
            "hired_workers"               : hired_workers,
            "family_workers"              : family_workers,
            "daily_wage_inr"              : daily_wage,
            "self_work_hrs_per_day"       : self_hrs_per_day,
            "labor_cost_inr"              : labor_cost_inr,
            "self_labor_cost_inr"         : self_labor_cost_inr,
            # water
            "water_hrs_per_day"           : water_hrs_day,
            "water_cost_per_hr_inr"       : cost_per_hr,
            "water_total_cost_inr"        : water_cost_inr,
            # fertilizer
            "fertilizer_cost_inr"         : fertilizer_cost_inr,
            "organic_fertilizer_used"     : int(organic_used),
            "organic_fert_cost_inr"       : organic_cost_inr,
            # pest
            "pesticide_sprays"            : pesticide_sprays,
            "pesticide_cost_inr"          : pesticide_cost_inr,
            "insecticide_cost_inr"        : insecticide_cost_inr,
            "spray_cost_inr"              : spray_cost_inr,
            # tractor
            "tractor_hours"               : tractor_hours,
            "tractor_rate_per_hr_inr"     : tractor_rate,
            "tractor_cost_inr"            : tractor_cost_inr,
            # logistics
            "harvesting_cost_inr"         : harvest_cost_inr,
            "storage_cost_inr"            : storage_cost_inr,
            "transport_to_market_inr"     : transport_inr,
            "mandi_commission_pct"        : mandi_comm_pct,
            "mandi_commission_inr"        : mandi_comm_inr,
            # misc
            "misc_cost_inr"               : misc_cost_inr,
            "insurance_taken"             : int(insurance_taken),
            "insurance_cost_inr"          : insurance_inr,
            "subsidy_amount_inr"          : subsidy_inr,
            "altitude_cost_factor"        : alt_factor,
            # targets / outputs
            "expected_yield_quintal"      : yield_qtl,
            "market_price_per_quintal_inr": mkt_price_qtl,
            "gross_revenue_inr"           : gross_revenue,
            "total_cost_inr"              : total_cost_inr,
            "cost_per_acre_inr"           : cost_per_acre,
            "net_profit_inr"              : net_profit_inr,
            "roi_percent"                 : roi_pct,
        })

    df = pd.DataFrame(rows)
    log.info("Dataset shape: %s", df.shape)
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Per-acre ratios
    df["input_cost_per_acre"] = (
        df["fertilizer_cost_inr"] + df["pesticide_cost_inr"] +
        df["insecticide_cost_inr"] + df["spray_cost_inr"]
    ) / df["land_area_acre"]
    df["labor_cost_per_acre"]   = df["labor_cost_inr"]       / df["land_area_acre"]
    df["water_cost_per_acre"]   = df["water_total_cost_inr"]  / df["land_area_acre"]
    df["seed_cost_per_acre"]    = df["seed_cost_inr"]         / df["land_area_acre"]
    df["transport_per_acre"]    = df["transport_to_market_inr"]/ df["land_area_acre"]
    # Interaction features
    df["total_labor_days"]      = (df["hired_workers"] + df["family_workers"]) * df["total_working_days"]
    df["labor_input_ratio"]     = df["input_cost_per_acre"] / (df["labor_cost_per_acre"] + 1)
    df["water_x_duration"]      = df["water_hrs_per_day"] * df["duration_months"]
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL
# ─────────────────────────────────────────────────────────────────────────────

CAT_COLS = [
    "crop_name","crop_type","district","season","soil_type",
    "farm_size_category","altitude_zone","irrigation_type",
    "tractor_mode","subsidy_scheme",
]

# Columns that are outputs — never use as features
DROP_COLS = {
    "total_cost_inr","net_profit_inr","roi_percent","gross_revenue_inr",
    "mandi_commission_inr","expected_yield_quintal","market_price_per_quintal_inr",
    "altitude_cost_factor","cost_per_acre_inr",
}

TARGET = "total_cost_inr"


def build_pipeline(model_type: str = "gbm") -> Pipeline:
    pre = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)],
        remainder=RobustScaler(),
    )
    if model_type == "rf":
        est = RandomForestRegressor(n_estimators=300, max_features="sqrt",
                                    min_samples_leaf=3, n_jobs=-1, random_state=42)
    else:  # gbm (default — lower MAPE)
        est = GradientBoostingRegressor(n_estimators=500, learning_rate=0.04,
                                        max_depth=5, subsample=0.8, min_samples_leaf=4,
                                        random_state=42)
    return Pipeline([("pre", pre), ("model", est)])


def tolerance_acc(y_true, y_pred, tol=0.10):
    return np.mean(np.abs(np.array(y_true) - np.array(y_pred)) <= tol * np.array(y_true))


def train(df: pd.DataFrame, model_type: str = "gbm"):
    df_fe     = add_features(df)
    feat_cols = [c for c in df_fe.columns if c not in DROP_COLS]
    X, y      = df_fe[feat_cols], df_fe[TARGET]
    log.info("Feature count: %d", len(feat_cols))

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = build_pipeline(model_type)

    log.info("5-fold CV …")
    kf    = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_r2 = cross_val_score(pipe, X, y, cv=kf, scoring="r2", n_jobs=-1)
    cv_mae= cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
    log.info("CV  R² = %.4f±%.4f  |  MAE = ₹%.0f±₹%.0f",
             cv_r2.mean(), cv_r2.std(), (-cv_mae).mean(), (-cv_mae).std())

    log.info("Fitting final model …")
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    log.info("Fit time: %.1f s", time.perf_counter() - t0)

    y_pred = pipe.predict(X_te)
    errs   = np.abs(y_te - y_pred)

    metrics = {
        "cv_r2_mean" : float(cv_r2.mean()),
        "cv_r2_std"  : float(cv_r2.std()),
        "cv_mae_mean": float((-cv_mae).mean()),
        "test_r2"    : float(r2_score(y_te, y_pred)),
        "test_mae"   : float(mean_absolute_error(y_te, y_pred)),
        "test_mape"  : float(mean_absolute_percentage_error(y_te, y_pred) * 100),
        "within_50k" : float(np.mean(errs <= 50_000) * 100),
        "within_1L"  : float(np.mean(errs <= 100_000) * 100),
        "tol_10pct"  : float(tolerance_acc(y_te, y_pred, 0.10) * 100),
        "tol_15pct"  : float(tolerance_acc(y_te, y_pred, 0.15) * 100),
        "n_features" : len(feat_cols),
        "model_type" : model_type,
        "feature_names": feat_cols,
    }
    log.info("R²=%.4f  MAE=₹%.0f  MAPE=%.2f%%  ±10%%acc=%.1f%%",
             metrics["test_r2"], metrics["test_mae"],
             metrics["test_mape"], metrics["tol_10pct"])
    return pipe, metrics, feat_cols


def save_artifacts(pipe, metrics, df, feat_cols, model_type="gbm"):
    model_path = MODELS_DIR / f"cost_estimator_{model_type}.joblib"
    joblib.dump({"pipeline": pipe, "feature_names": feat_cols}, model_path)
    log.info("Model → %s", model_path)

    meta_path = MODELS_DIR / f"cost_estimator_{model_type}_meta.json"
    safe = {k: (v if not isinstance(v, np.floating) else float(v)) for k, v in metrics.items()}
    with open(meta_path, "w") as fh:
        json.dump(safe, fh, indent=2)
    log.info("Meta  → %s", meta_path)

    csv_path = DATA_DIR / "himachal_crop_cost_20k.csv"
    df.to_csv(csv_path, index=False)
    log.info("CSV   → %s  (%d rows × %d cols)", csv_path, *df.shape)

    # Also save crop metadata for API use
    crop_meta = {k: {"type": v["type"], "dur": v["dur"],
                     "yield_range": v["yield_q"], "price_range": v["price_q"],
                     "seed_unit_cost": v["seed_unit"]}
                 for k, v in CROPS_AND_FRUITS.items()}
    with open(MODELS_DIR / "crop_meta.json", "w") as fh:
        json.dump(crop_meta, fh, indent=2)
    log.info("Crop meta → models/crop_meta.json")


# ─────────────────────────────────────────────────────────────────────────────
#  INFERENCE  (used by api.py)
# ─────────────────────────────────────────────────────────────────────────────

_CACHE: dict = {}


def _load(model_type: str = "gbm"):
    if model_type in _CACHE:
        return _CACHE[model_type]
    path = MODELS_DIR / f"cost_estimator_{model_type}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Run crop_cost_ml.py first.")
    obj = joblib.load(path)
    _CACHE[model_type] = obj
    return obj


def predict_cost(inp: dict, model_type: str = "gbm") -> dict:
    """
    inp keys (all optional except crop_name, district, land_area_acre):
      crop_name, district, land_area_acre, duration_months,
      land_owned, hired_workers, daily_wage_inr, self_work_hrs_per_day,
      family_workers, water_hrs_per_day, irrigation_type,
      pesticide_sprays, tractor_hours, tractor_mode,
      organic_fertilizer_used, subsidy_scheme, season, soil_type, ...
    Returns dict with prediction + breakdown.
    """
    obj       = _load(model_type)
    pipe      = obj["pipeline"]
    feat_cols = obj["feature_names"]

    ck   = inp.get("crop_name", "tomato")
    dk   = inp.get("district", "Shimla")
    crop = CROPS_AND_FRUITS.get(ck, CROPS_AND_FRUITS["tomato"])
    dist = HP_DISTRICTS.get(dk, HP_DISTRICTS["Shimla"])

    area  = float(inp.get("land_area_acre", 1.0))
    dur   = int(inp.get("duration_months", (crop["dur"][0] + crop["dur"][1]) // 2))
    days  = dur * 26       # ← TOTAL working days for the full season

    # ── Derive costs (all TOTAL for full season) ──────────────────────────
    land_owned   = int(inp.get("land_owned", 0))
    rent_pa      = float(inp.get("rent_per_acre_year",
                         (dist["rent_acre"][0] + dist["rent_acre"][1]) / 2))
    land_rent    = round(rent_pa * area * (dur / 12), 2) if not land_owned else 0.0

    wage         = float(inp.get("daily_wage_inr",
                         (dist["labor_day"][0] + dist["labor_day"][1]) / 2))
    hired_w      = int(inp.get("hired_workers", 2))
    fam_w        = int(inp.get("family_workers", 2))
    self_hrs     = float(inp.get("self_work_hrs_per_day", 3))
    labor_cost   = round(hired_w * wage * days, 2)
    self_labor   = round(self_hrs * 80.0 * days, 2)

    seed_qty     = int(inp.get("seed_quantity", (crop["seed_qty"][0] + crop["seed_qty"][1]) // 2
                                if "seed_qty" in crop else 5))
    seed_cost    = round(seed_qty * crop["seed_unit"] * area, 2)

    irr          = inp.get("irrigation_type", "borewell")
    w_hrs        = float(inp.get("water_hrs_per_day",
                         (crop["water_hr_day"][0] + crop["water_hr_day"][1]) / 2))
    cph          = (IRRIGATION_TYPES[irr]["cost_per_hr"][0] +
                    IRRIGATION_TYPES[irr]["cost_per_hr"][1]) / 2
    water_cost   = round(w_hrs * cph * days * area, 2)

    fert_pa      = (crop["fert_season"][0] + crop["fert_season"][1]) / 2
    fert_cost    = round(float(inp.get("fertilizer_cost_inr", fert_pa * area)), 2)
    org_used     = int(inp.get("organic_fertilizer_used", 0))
    org_cost     = round(float(inp.get("organic_fert_cost_inr", 5000 * area if org_used else 0)), 2)

    pest_pa      = (crop["pest_season"][0] + crop["pest_season"][1]) / 2
    pest_cost    = round(float(inp.get("pesticide_cost_inr", pest_pa * area)), 2)
    insect_cost  = round(float(inp.get("insecticide_cost_inr", 2000 * area)), 2)
    spray_cost   = round(float(inp.get("spray_cost_inr", 2000 * area)), 2)
    n_sprays     = int(inp.get("pesticide_sprays", 5))

    tmode        = inp.get("tractor_mode", "rented")
    t_hrs        = float(inp.get("tractor_hours", 10))
    t_rate       = (TRACTOR_MODES[tmode]["cost_per_hr"][0] +
                    TRACTOR_MODES[tmode]["cost_per_hr"][1]) / 2
    tractor_cost = round(t_hrs * t_rate, 2)

    harvest_cost = round(float(inp.get("harvesting_cost_inr", 5000 * area)), 2)
    storage_cost = round(float(inp.get("storage_cost_inr", 1500)), 2)
    transport    = round(float(inp.get("transport_to_market_inr",
                         5000 / dist["mkt_factor"] * area)), 2)
    mandi_pct    = float(inp.get("mandi_commission_pct", 2.0))
    # Rough mandi commission — will be updated after prediction
    mandi_comm   = round(float(inp.get("mandi_commission_inr", 2000 * area)), 2)

    misc_cost    = round(float(inp.get("misc_cost_inr", 6000)), 2)
    ins_taken    = int(inp.get("insurance_taken", 0))
    ins_cost     = round(float(inp.get("insurance_cost_inr", 0)), 2)
    subsidy_sch  = inp.get("subsidy_scheme", "none")
    subsidy_amt  = round(float(inp.get("subsidy_amount_inr", 0)), 2)
    alt_zone     = dist["altitude"]
    alt_factor   = ALTITUDE_COST_FACTOR[alt_zone]

    d = {
        "crop_name": ck, "crop_type": crop["type"], "district": dk,
        "season": inp.get("season","kharif"), "soil_type": inp.get("soil_type","loamy"),
        "farm_size_category": _farm_size(area), "altitude_zone": alt_zone,
        "irrigation_type": irr, "tractor_mode": tmode, "subsidy_scheme": subsidy_sch,
        "land_area_acre": area, "land_owned": land_owned, "land_rent_inr": land_rent,
        "duration_months": dur, "total_working_days": days,
        "seed_quantity": seed_qty, "seed_unit_cost_inr": crop["seed_unit"],
        "seed_cost_inr": seed_cost,
        "hired_workers": hired_w, "family_workers": fam_w,
        "daily_wage_inr": wage, "self_work_hrs_per_day": self_hrs,
        "labor_cost_inr": labor_cost, "self_labor_cost_inr": self_labor,
        "water_hrs_per_day": w_hrs, "water_cost_per_hr_inr": cph,
        "water_total_cost_inr": water_cost,
        "fertilizer_cost_inr": fert_cost,
        "organic_fertilizer_used": org_used, "organic_fert_cost_inr": org_cost,
        "pesticide_sprays": n_sprays, "pesticide_cost_inr": pest_cost,
        "insecticide_cost_inr": insect_cost, "spray_cost_inr": spray_cost,
        "tractor_hours": t_hrs, "tractor_rate_per_hr_inr": t_rate,
        "tractor_cost_inr": tractor_cost,
        "harvesting_cost_inr": harvest_cost, "storage_cost_inr": storage_cost,
        "transport_to_market_inr": transport, "mandi_commission_pct": mandi_pct,
        "mandi_commission_inr": mandi_comm,
        "misc_cost_inr": misc_cost, "insurance_taken": ins_taken,
        "insurance_cost_inr": ins_cost, "subsidy_amount_inr": subsidy_amt,
        "altitude_cost_factor": alt_factor,
        # derived inputs (not target cols — these are used as features)
        "expected_yield_quintal": 0, "market_price_per_quintal_inr": 0,
        "gross_revenue_inr": 0,
    }

    row    = pd.DataFrame([d])
    row_fe = add_features(row)
    for col in feat_cols:
        if col not in row_fe.columns:
            row_fe[col] = 0
    row_fe = row_fe[feat_cols]

    predicted = float(pipe.predict(row_fe)[0])
    predicted = max(20_000.0, predicted)

    # Build itemised breakdown (these are real input values, scaled to prediction)
    items_raw = {
        "Land Rent"             : land_rent,
        "Seeds / Planting"      : seed_cost,
        "Hired Labour"          : labor_cost,
        "Self / Family Labour"  : self_labor,
        "Irrigation / Water"    : water_cost,
        "Fertilizers"           : fert_cost + org_cost,
        "Pesticides & Sprays"   : pest_cost + insect_cost + spray_cost,
        "Tractor / Tillage"     : tractor_cost,
        "Harvesting & Storage"  : harvest_cost + storage_cost,
        "Transport & Mandi Fee" : transport + mandi_comm,
        "Misc & Insurance"      : misc_cost + ins_cost,
    }
    items_raw_total = sum(items_raw.values())
    # Scale each item so they sum to the ML prediction
    scale = predicted / max(items_raw_total, 1)
    breakdown = {k: round(v * scale, 2) for k, v in items_raw.items()}

    # Monthly cash-flow (spread evenly — simple model)
    monthly_cf = {f"Month_{m+1}": round(predicted / dur, 2) for m in range(dur)}
    # Front-load seed + land rent in M1, back-load harvest in last month
    monthly_cf["Month_1"]            = round(monthly_cf["Month_1"] + seed_cost * scale, 2)
    monthly_cf[f"Month_{dur}"]       = round(monthly_cf[f"Month_{dur}"] + (harvest_cost + storage_cost) * scale, 2)

    # Revenue estimate
    mid_yield  = (crop["yield_q"][0] + crop["yield_q"][1]) / 2 * area
    mid_price  = (crop["price_q"][0] + crop["price_q"][1]) / 2
    est_revenue = round(mid_yield * mid_price, 2)
    est_profit  = round(est_revenue - predicted, 2)

    return {
        "predicted_total_cost_inr" : round(predicted, 2),
        "cost_per_acre_inr"        : round(predicted / area, 2),
        "cost_per_month_inr"       : round(predicted / dur, 2),
        "estimated_revenue_inr"    : est_revenue,
        "estimated_profit_inr"     : est_profit,
        "roi_percent"              : round(est_profit / predicted * 100, 2) if predicted else 0,
        "breakdown_inr"            : breakdown,
        "monthly_cashflow_inr"     : monthly_cf,
        "inputs_used"              : {
            "duration_months": dur, "total_working_days": days,
            "altitude_cost_factor": alt_factor,
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows",  type=int, default=20_000)
    ap.add_argument("--seed",  type=int, default=42)
    ap.add_argument("--model", choices=["rf","gbm"], default="gbm")
    args = ap.parse_args()

    df = generate_dataset(n=args.rows, seed=args.seed)
    pipe, metrics, feat_cols = train(df, model_type=args.model)
    save_artifacts(pipe, metrics, df, feat_cols, model_type=args.model)

    log.info("=" * 60)
    log.info("COMPLETE  rows=%d  model=%s", args.rows, args.model)
    log.info("R²=%.4f  MAE=₹%.0f  MAPE=%.2f%%  ±10%%=%.1f%%",
             metrics["test_r2"], metrics["test_mae"],
             metrics["test_mape"], metrics["tol_10pct"])
    log.info("=" * 60)


if __name__ == "__main__":
    main()
