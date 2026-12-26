"""Extra evidence for the paper: baseline models, feature-group ablation, index-weight schemes, hotspot list.

Nothing here retrains or overwrites the models the app uses. It only writes
  data/models/analysis.json          (small; shown in the app's "Method and limits" tab)
  reports/analysis/*.csv             (tables for the paper)
Run:  python -m urbancool analyze            (add --geocode to look up neighbourhood names, needs internet)
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from . import modeling

FEATURE_GROUPS = {
    "Satellite indices (NDVI, NDBI, albedo)": ["ndvi", "ndbi", "albedo"],
    "Land cover (built, green, bare, farmland)": ["built_frac", "green_frac", "wc_bare", "wc_crop"],
    "Urban form from OpenStreetMap (buildings, roads)": ["bldg_cover", "road_density"],
    "Distance to park and water": ["dist_green_m", "dist_water_m"],
    "Terrain (height vs city)": ["elev_rel"],
}

WEIGHT_SCHEMES = {          # (exposure, sensitivity, low adaptive capacity)
    "Equal weights (the one we use)": (1 / 3, 1 / 3, 1 / 3),
    "Exposure-heavy": (0.50, 0.25, 0.25),
    "Sensitivity-heavy": (0.25, 0.50, 0.25),
    "Adaptive-capacity-heavy": (0.25, 0.25, 0.50),
    "Heat only (exposure alone)": (1.0, 0.0, 0.0),
}


def _scores(y, p):
    return {"r2": float(r2_score(y, p)), "rmse_c": float(np.sqrt(mean_squared_error(y, p)))}


def _cv_and_loco(df, features, factory, block_cells=10, folds=5):
    """Same protocol as modeling.evaluate: spatial-block CV (5 km blocks) and leave-one-city-out."""
    X, y = df[features], df[modeling.TARGET]
    groups = modeling._blocks(df, block_cells)
    pred = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        pred[te] = factory().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    out = {"spatial_block_cv": _scores(y, pred), "leave_one_city_out": {}}
    for c in df["city"].unique():
        te = (df["city"] == c).to_numpy()
        out["leave_one_city_out"][c] = _scores(y[te], factory().fit(X[~te], y[~te]).predict(X[te]))
    return out


def baselines(df):
    F = modeling.FEATURES
    models = {
        "Mean of training data (no model)": lambda: _Mean(),
        "Linear regression (ridge)": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.6, n_jobs=4, random_state=0),
        "XGBoost, no monotone constraints": lambda: XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.06, subsample=0.8,
                                                                  colsample_bytree=0.9, n_jobs=4, random_state=0),
        "XGBoost with monotone constraints (ours)": lambda: modeling.make_model(),
    }
    return {name: _cv_and_loco(df, F, fac) for name, fac in models.items()}


class _Mean:
    def fit(self, X, y):
        self.m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


def ablation(df):
    F = modeling.FEATURES
    res = {"All features (ours)": modeling.evaluate(df, features=F, monotone=modeling.MONOTONE)}
    for name, drop in FEATURE_GROUPS.items():
        keep = [f for f in F if f not in drop]
        res["Without " + name] = modeling.evaluate(df, features=keep, monotone=modeling.MONOTONE)
    return res


def constraint_check(df):
    """Which monotone constraint costs accuracy? Relax them one at a time (and all together) and re-run the validation."""
    F = modeling.FEATURES
    res = {"All constraints (ours)": modeling.evaluate(df, features=F, monotone=modeling.MONOTONE)}
    for f in F:
        if modeling.MONOTONE[f] != 0:
            mono = dict(modeling.MONOTONE)
            mono[f] = 0
            res[f"Relax only: {modeling.NICE[f]}"] = modeling.evaluate(df, features=F, monotone=mono)
    res["No constraints at all"] = modeling.evaluate(df, features=F, monotone={f: 0 for f in F})
    return res


def weight_schemes(df):
    """How much do the vulnerability ranking and the hotspot list change if the component weights change?"""
    top = 0.10
    out = {}
    base_w = WEIGHT_SCHEMES["Equal weights (the one we use)"]
    for name, (we, ws, wa) in WEIGHT_SCHEMES.items():
        per_city = {}
        for c, d in df.groupby("city"):
            base = base_w[0] * d["E"] + base_w[1] * d["S"] + base_w[2] * (1 - d["A"])
            alt = we * d["E"] + ws * d["S"] + wa * (1 - d["A"])
            a = set(base.index[base >= base.quantile(1 - top)])
            b = set(alt.index[alt >= alt.quantile(1 - top)])
            per_city[c] = {"spearman": float(spearmanr(base, alt)[0]), "hotspot_overlap": len(a & b) / len(a | b)}
        out[name] = {"weights": [we, ws, wa], "per_city": per_city}
    return out


def _reverse_geocode(lat, lon):
    url = "https://nominatim.openstreetmap.org/reverse?" + urllib.parse.urlencode(
        {"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 16, "addressdetails": 1})
    req = urllib.request.Request(url, headers={"User-Agent": "UrbanCoolIndia-student-project/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        j = json.loads(r.read().decode("utf-8"))
    a = j.get("address", {})
    parts = [a.get(k) for k in ("neighbourhood", "suburb", "quarter", "city_district", "road") if a.get(k)]
    return ", ".join(parts[:3]) or j.get("display_name", "")[:80]


def hotspot_table(df, geocode=False, n=15):
    rows = []
    for c, d in df.groupby("city"):
        for rank, (_, r) in enumerate(d.sort_values("vuln_index", ascending=False).head(n).iterrows(), 1):
            place = ""
            if geocode:
                try:
                    place = _reverse_geocode(r["lat"], r["lon"])
                except Exception as e:      # offline or rate limited: leave blank
                    place = ""
                time.sleep(1.1)             # Nominatim allows 1 request per second
            rows.append({"city": c, "rank": rank, "cell_id": r["cell_id"], "lat": round(r["lat"], 5), "lon": round(r["lon"], 5),
                         "place_name": place, "main_driver": r["main_driver"], "lst_c": round(r["lst_c"], 2),
                         "vuln_index": round(r["vuln_index"], 3), "people": int(r["pop"]),
                         "map_link": f"https://www.google.com/maps?q={r['lat']:.5f},{r['lon']:.5f}",
                         "known_hot_zone_yes_no": ""})        # fill in by hand: is this a known dense / industrial / hot area?
    return pd.DataFrame(rows)


def run_analysis(df, model_dir, reports_dir, geocode=False):
    model_dir, reports_dir = Path(model_dir), Path(reports_dir) / "analysis"
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    res = {"n_cells": int(len(df)), "baselines": baselines(df), "ablation": ablation(df), "constraints": constraint_check(df), "weight_schemes": weight_schemes(df)}
    (model_dir / "analysis.json").write_text(json.dumps(res, indent=2))

    def flat(block):
        rows = []
        for name, m in block.items():
            row = {"model": name, "cv_r2": m["spatial_block_cv"]["r2"], "cv_rmse_c": m["spatial_block_cv"]["rmse_c"]}
            for c, s in m["leave_one_city_out"].items():
                row[f"loco_{c}_r2"] = s["r2"]
            rows.append(row)
        return pd.DataFrame(rows)

    flat(res["baselines"]).round(3).to_csv(reports_dir / "baselines.csv", index=False)
    flat(res["ablation"]).round(3).to_csv(reports_dir / "ablation.csv", index=False)
    flat(res["constraints"]).round(3).to_csv(reports_dir / "constraints.csv", index=False)
    pd.DataFrame([{"scheme": k, "w_exposure": v["weights"][0], "w_sensitivity": v["weights"][1], "w_low_adaptive": v["weights"][2],
                   **{f"{c}_{m}": round(x[m], 3) for c, x in v["per_city"].items() for m in ("spearman", "hotspot_overlap")}}
                  for k, v in res["weight_schemes"].items()]).to_csv(reports_dir / "weight_schemes.csv", index=False)
    hot = hotspot_table(df, geocode=geocode)
    hot.to_csv(reports_dir / "hotspots_top15.csv", index=False)
    return res, hot
