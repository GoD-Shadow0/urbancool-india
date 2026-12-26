"""Step 5: Exposure-Sensitivity-Adaptive Capacity (ESA) heat vulnerability index.

Each indicator is scaled to 0-1 (sign +1: higher = more of the component, -1: inverted).
Component score = mean of its indicators. Vulnerability = wE*E + wS*S + wA*(1 - A),
so low adaptive capacity raises vulnerability. A Monte-Carlo test re-draws all weights
to show how stable the hotspots are, which is what a panel will ask about weighting.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

COMPONENTS = ["exposure", "sensitivity", "adaptive_capacity"]
SHORT = {"exposure": "E", "sensitivity": "S", "adaptive_capacity": "A"}
CLASS_LABELS = ["Very low", "Low", "Moderate", "High", "Very high"]


def _check_columns(df, cfg_index):
    need = [c for comp in COMPONENTS for c in cfg_index["indicators"][comp]]
    missing = [c for c in need if c not in df.columns or df[c].isna().all()]
    if missing:
        raise ValueError(f"Indicators missing from the cleaned data: {missing}. "
                         f"Run the gee/osm steps first or edit index.indicators in config.yaml.")


def _scale(x, scheme):
    if scheme == "rank":
        return x.rank(pct=True)
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else x * 0.0


def normalised(df, cfg_index):
    """DataFrame of 0-1 indicator scores aligned with df (kept cells only are scaled)."""
    scope, scheme = cfg_index["scope"], cfg_index["scheme"]
    out = pd.DataFrame(index=df.index)
    for comp in COMPONENTS:
        for ind, sign in cfg_index["indicators"][comp].items():
            if scope == "pooled":
                z = _scale(df[ind], scheme)
            else:
                z = df.groupby("city")[ind].transform(lambda s: _scale(s, scheme))
            out[ind] = 1 - z if sign < 0 else z
    return out


def compute_index(df, cfg_index):
    """`df` = kept cells of all cities. Returns df with E, S, A, vuln_index, class, hotspot, main_driver."""
    _check_columns(df, cfg_index)
    df = df.copy()
    nz = normalised(df, cfg_index)
    for comp in COMPONENTS:
        df[SHORT[comp]] = nz[list(cfg_index["indicators"][comp])].mean(axis=1)
    w = cfg_index["component_weights"]
    df["vuln_index"] = w["exposure"] * df["E"] + w["sensitivity"] * df["S"] + w["adaptive_capacity"] * (1 - df["A"])
    df["lack_of_capacity"] = 1 - df["A"]
    df["main_driver"] = df[["E", "S", "lack_of_capacity"]].idxmax(axis=1).map(
        {"E": "exposure", "S": "sensitivity", "lack_of_capacity": "low adaptive capacity"})
    df["vuln_class"] = df.groupby("city")["vuln_index"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=CLASS_LABELS).astype(str))
    top = cfg_index["hotspot_top_frac"]
    thr = df.groupby("city")["vuln_index"].transform(lambda s: s.quantile(1 - top))
    df["hotspot"] = df["vuln_index"] >= thr
    return df, nz


def weight_sensitivity(df, nz, cfg_index, seed=0):
    """Re-draw indicator and component weights at random; report rank/hotspot stability per city."""
    rng = np.random.default_rng(seed)
    top = cfg_index["hotspot_top_frac"]
    runs = cfg_index["sensitivity_runs"]
    base = df["vuln_index"]
    rows = []
    for city, idx in df.groupby("city").groups.items():
        sub_nz = nz.loc[idx]
        base_c = base.loc[idx]
        base_top = set(base_c.index[base_c >= base_c.quantile(1 - top)])
        rho, jac = [], []
        for _ in range(runs):
            parts = []
            for comp in COMPONENTS:
                cols = list(cfg_index["indicators"][comp])
                wi = rng.dirichlet(np.ones(len(cols)))
                parts.append(sub_nz[cols].to_numpy() @ wi)
            E, S, A = parts
            wc = rng.dirichlet(np.ones(3))
            v = pd.Series(wc[0] * E + wc[1] * S + wc[2] * (1 - A), index=idx)
            rho.append(spearmanr(v, base_c)[0])
            t_set = set(v.index[v >= v.quantile(1 - top)])
            jac.append(len(t_set & base_top) / len(t_set | base_top))
        rows.append({"city": city, "runs": runs,
                     "spearman_mean": np.mean(rho), "spearman_p5": np.percentile(rho, 5),
                     "hotspot_overlap_mean": np.mean(jac), "hotspot_overlap_p5": np.percentile(jac, 5)})
    return pd.DataFrame(rows)


def score_with_reference(new_df, ref_df, cfg_index):
    """Score modified cells against the ORIGINAL distribution (ref_df), so a what-if changes a cell's score
    without re-scaling the whole city. Returns E, S, A, vuln_index for new_df rows."""
    scheme = cfg_index["scheme"]
    w = cfg_index["component_weights"]
    comp = {}
    for c in COMPONENTS:
        cols = []
        for ind, sign in cfg_index["indicators"][c].items():
            ref = np.sort(ref_df[ind].to_numpy(dtype=float))
            x = new_df[ind].to_numpy(dtype=float)
            if scheme == "rank":
                z = np.searchsorted(ref, x, side="right") / len(ref)
            else:
                lo, hi = ref[0], ref[-1]
                z = np.clip((x - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(x)
            cols.append(1 - z if sign < 0 else z)
        comp[SHORT[c]] = np.mean(cols, axis=0)
    out = pd.DataFrame(comp, index=new_df.index)
    out["vuln_index"] = w["exposure"] * out["E"] + w["sensitivity"] * out["S"] + w["adaptive_capacity"] * (1 - out["A"])
    return out
