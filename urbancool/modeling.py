"""Heat model: predict daytime land surface temperature (LST) from NON-temperature features, explain with SHAP.

Why LST and not the vulnerability score? The score is built from these same features (plus LST), so a model
trained on it would just re-learn the formula and SHAP would explain nothing new. The target is the LST anomaly (cell LST minus its city's median) so the model transfers between cities with
different baseline climates; the regional baseline is not something a 500 m cell can explain. Predicting from land-cover,
urban-form and context features gives a genuine "why is this place hot" explanation, which the what-if tool and
the recommendations then use. Physically known directions are enforced with monotonic constraints so that
what-if results cannot say "more vegetation = hotter".
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error

FEATURES = ["ndvi", "ndbi", "albedo", "built_frac", "green_frac", "bldg_cover", "road_density",
            "wc_bare", "wc_crop", "dist_green_m", "dist_water_m", "elev_rel"]
# +1: higher value -> hotter, -1: higher value -> cooler, 0: unconstrained
# Albedo is left unconstrained in the main (explanation) model: in these hot, dry cities bright surfaces (bare soil, concrete,
# dry land) are hotter, so forcing "more albedo = cooler" cost 0.055 R2 (see reports/analysis/constraints.csv). The what-if
# model keeps albedo at -1 (below) so that cool roofs are never predicted to warm a cell.
MONOTONE = {"ndvi": -1, "ndbi": 1, "albedo": 0, "built_frac": 1, "green_frac": -1, "bldg_cover": 1,
            "road_density": 1, "wc_bare": 0, "wc_crop": 0, "dist_green_m": 1, "dist_water_m": 0, "elev_rel": 0}
NICE = {"ndvi": "Vegetation (NDVI)", "ndbi": "Built-up index (NDBI)", "albedo": "Surface albedo",
        "built_frac": "Built-up land share", "green_frac": "Green cover share", "bldg_cover": "Building footprint share",
        "road_density": "Road density", "dist_green_m": "Distance to nearest park", "dist_water_m": "Distance to water",
        "elev_rel": "Height vs city average", "wc_bare": "Bare ground share", "wc_crop": "Farmland share"}

# The what-if model uses only inputs that an intervention really changes (land cover and form), not the satellite
# indices NDVI/NDBI, so that "add vegetation" feeds the model directly and gives consistent answers across cities.
SCENARIO_FEATURES = ["green_frac", "built_frac", "bldg_cover", "road_density", "wc_bare", "wc_crop",
                     "dist_green_m", "dist_water_m", "elev_rel", "albedo"]
SCENARIO_MONOTONE = {"green_frac": -1, "built_frac": 1, "bldg_cover": 1, "road_density": 1, "wc_bare": 0, "wc_crop": 0,
                     "dist_green_m": 1, "dist_water_m": 0, "elev_rel": 0, "albedo": -1}


TARGET = "lst_anom"   # LST minus the city median: what makes a place hotter than the rest of ITS city


def make_model(seed=0, features=None, monotone=None):
    features = features or FEATURES
    monotone = monotone or MONOTONE
    return XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.06, subsample=0.8, colsample_bytree=0.9,
                        monotone_constraints=tuple(monotone[f] for f in features), n_jobs=4, random_state=seed)


def _scores(y, p):
    return {"r2": float(r2_score(y, p)), "rmse_c": float(np.sqrt(mean_squared_error(y, p)))}


def evaluate(df, block_cells=10, folds=5, features=None, monotone=None):
    """Spatial-block CV (whole 5 km blocks held out) and leave-one-city-out. Random CV would flatter the model."""
    features = features or FEATURES
    mk = lambda: make_model(features=features, monotone=monotone)
    X, y = df[features], df[TARGET]
    groups = (df["city"] + "_" + (df["col"] // block_cells).astype(str) + "_" + (df["row"] // block_cells).astype(str))
    pred = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        pred[te] = mk().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    out = {"spatial_block_cv": _scores(y, pred), "leave_one_city_out": {}}
    cities = df["city"].unique()
    if len(cities) > 1:
        for c in cities:
            te = df["city"] == c
            m = mk().fit(X[~te], y[~te])
            out["leave_one_city_out"][c] = _scores(y[te], m.predict(X[te]))
    return out


def train_all(df, out_dir, with_eval=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import shap
    model = make_model().fit(df[FEATURES], df[TARGET])
    model.save_model(str(out_dir / "lst_model.json"))
    metrics = evaluate(df) if with_eval else {}
    scen = make_model(features=SCENARIO_FEATURES, monotone=SCENARIO_MONOTONE).fit(df[SCENARIO_FEATURES], df[TARGET])
    scen.save_model(str(out_dir / "lst_scenario_model.json"))
    if with_eval:
        metrics["scenario_model"] = evaluate(df, features=SCENARIO_FEATURES, monotone=SCENARIO_MONOTONE)
    metrics["scenario_ensemble_size"] = train_scenario_ensemble(df, out_dir)
    metrics["regression_check"] = regression_check(df)
    metrics["n_cells"] = int(len(df))
    metrics["features"] = FEATURES
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(df[FEATURES])
    base = float(np.ravel(expl.expected_value)[0])
    metrics["shap_base_value_c"] = base
    for city, idx in df.groupby("city").groups.items():
        part = pd.DataFrame(sv[df.index.get_indexer(idx)], columns=["shap_" + f for f in FEATURES])
        part.insert(0, "cell_id", df.loc[idx, "cell_id"].values)
        part.to_csv(out_dir / f"shap_{city}.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return model, metrics


def load_model(model_dir, name="lst_model.json"):
    m = XGBRegressor()
    m.load_model(str(Path(model_dir) / name))
    return m


def _blocks(df, block_cells=10):
    return (df["city"] + "_" + (df["col"] // block_cells).astype(str) + "_" + (df["row"] // block_cells).astype(str)).to_numpy()


def train_scenario_ensemble(df, out_dir, n_models=20, block_cells=10):
    """Train n what-if models on block-bootstrap resamples (whole 5 km blocks drawn with replacement).
    The spread of their predictions is the uncertainty range shown in the app."""
    out_dir = Path(out_dir)
    for f in out_dir.glob("lst_scenario_ens_*.json"):
        f.unlink()
    blocks = _blocks(df, block_cells)
    ub = np.unique(blocks)
    rows_of = {b: np.where(blocks == b)[0] for b in ub}
    for i in range(n_models):
        rng = np.random.default_rng(100 + i)
        pick = rng.choice(ub, size=len(ub), replace=True)
        idx = np.concatenate([rows_of[b] for b in pick])
        m = make_model(seed=i, features=SCENARIO_FEATURES, monotone=SCENARIO_MONOTONE)
        m.fit(df.iloc[idx][SCENARIO_FEATURES], df.iloc[idx][TARGET])
        m.save_model(str(out_dir / f"lst_scenario_ens_{i:02d}.json"))
    return n_models


def load_scenario_ensemble(model_dir):
    """List of what-if models (the ensemble); falls back to the single what-if / main model for older training runs."""
    files = sorted(Path(model_dir).glob("lst_scenario_ens_*.json"))
    if not files:
        return [load_scenario_model(model_dir)]
    models = []
    for f in files:
        m = XGBRegressor()
        m.load_model(str(f))
        models.append(m)
    return models


REG_CONTROLS = ["bldg_cover", "road_density", "dist_green_m", "dist_water_m", "elev_rel"]


def regression_check(df, boot=300, block_cells=10, seed=0):
    """Plain-language cross-check of the what-if: within each city, regress the LST anomaly on green and built-up
    cover (plus controls) and report the change for '+10 percentage points of vegetation, half replacing built
    surface, half replacing bare/farm land', with a block-bootstrap 95% interval. No machine learning involved."""
    out = {}
    cols = ["green_frac", "built_frac"] + REG_CONTROLS
    for city, d in df.groupby("city"):
        d = d.dropna(subset=cols + [TARGET])
        if len(d) < 200:
            continue
        X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in cols])
        y = d[TARGET].to_numpy(float)
        blocks = _blocks(d, block_cells)
        ub = np.unique(blocks)
        rows_of = {b: np.where(blocks == b)[0] for b in ub}

        def effect(ix):
            beta = np.linalg.lstsq(X[ix], y[ix], rcond=None)[0]
            return 0.10 * beta[1] - 0.05 * beta[2]          # +10 pp green; 5 pp taken from built, 5 pp from other land
        point = effect(np.arange(len(d)))
        rng = np.random.default_rng(seed)
        draws = [effect(np.concatenate([rows_of[b] for b in rng.choice(ub, size=len(ub), replace=True)])) for _ in range(boot)]
        lo, hi = np.percentile(draws, [2.5, 97.5])
        out[city] = {"per_10pp_c": float(point), "ci95_low": float(lo), "ci95_high": float(hi), "n_cells": int(len(d))}
    return out


def load_scenario_model(model_dir):
    """The what-if model; falls back to the main model for data trained before it existed."""
    f = Path(model_dir) / "lst_scenario_model.json"
    return load_model(model_dir, f.name) if f.exists() else load_model(model_dir)
