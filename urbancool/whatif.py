"""What-if scenarios and rule-based green-infrastructure recommendations.

A scenario edits the model's input features, the heat model predicts the change in LST, and the change is
added to the observed LST (so model error in the baseline cancels). The vulnerability score is then
re-computed against the city's original distribution.

Honest framing: results are model-based estimates from correlations in the data, not causal proof.
"""
import numpy as np
import pandas as pd
from .index import score_with_reference

ROAD_WIDTH_M = 10.0          # average road corridor width used to turn road length into road area share

INTERVENTIONS = {
    "street_trees": "Roadside trees",
    "pocket_park": "Urban park / green pocket",
    "green_roof": "Green roofs",
    "cool_roof": "Cool (reflective) roofs",
}


def fit_slopes(ref_df):
    """How NDVI/NDBI move with green cover in this data (used to translate added vegetation into indices)."""
    g = ref_df["green_frac"].to_numpy()
    k_ndvi = float(np.polyfit(g, ref_df["ndvi"].to_numpy(), 1)[0])
    k_ndbi = float(np.polyfit(g, ref_df["ndbi"].to_numpy(), 1)[0])
    return {"ndvi": max(k_ndvi, 0.0), "ndbi": min(k_ndbi, 0.0)}


def road_share(df):
    return np.clip(df["road_density"].to_numpy() * ROAD_WIDTH_M / 1e6, 0, 0.6)


def open_space(df):
    """Rough share of the cell that is neither built, road, green nor water: room for parks."""
    free = 1 - df["bldg_cover"].to_numpy() - road_share(df) - df["green_frac"].to_numpy() - df["wc_water"].to_numpy()
    return np.clip(free, 0, 1)


def add_green(df, dgreen, slopes, built_share_replaced=0.5):
    """Return a copy with `dgreen` (array, share of cell) more vegetation.

    Land-cover shares must keep adding up, so the new vegetation is taken from land that can be converted:
    first `built_share_replaced` of it from built surface, then bare ground, then farmland, and whatever is
    still missing from the remaining built surface. A cell cannot gain more vegetation than the built, bare and
    farm land it has (water and existing vegetation are never converted), so the dose is capped to that.
    """
    out = df.copy()
    built = np.clip(df["built_frac"].to_numpy(), 0, 1)
    bare = np.clip(df["wc_bare"].to_numpy(), 0, 1) if "wc_bare" in df else np.zeros(len(df))
    crop = np.clip(df["wc_crop"].to_numpy(), 0, 1) if "wc_crop" in df else np.zeros(len(df))
    room = np.clip(1 - df["green_frac"].to_numpy() - df["wc_water"].to_numpy(), 0, 1)
    dg = np.minimum(np.minimum(dgreen, room), built + bare + crop)
    t_built1 = np.minimum(built, built_share_replaced * dg)
    rest = dg - t_built1
    t_bare = np.minimum(bare, rest)
    rest = rest - t_bare
    t_crop = np.minimum(crop, rest)
    t_built2 = rest - t_crop
    out["green_frac"] = df["green_frac"].to_numpy() + dg
    out["ndvi"] = df["ndvi"].to_numpy() + slopes["ndvi"] * dg
    out["ndbi"] = df["ndbi"].to_numpy() + slopes["ndbi"] * dg
    out["built_frac"] = np.clip(built - t_built1 - t_built2, 0, 1)
    if "wc_bare" in out:
        out["wc_bare"] = bare - t_bare
    if "wc_crop" in out:
        out["wc_crop"] = crop - t_crop
    return out


def apply_scenario(df, name, strength, slopes):
    """strength: 0-1 share of the standard 'dose' for that intervention."""
    s = float(strength)
    if name == "street_trees":
        dg = s * np.minimum(0.10, 0.5 * road_share(df))
        return add_green(df, dg, slopes, built_share_replaced=0.0)           # canopy over roads, nothing removed
    if name == "pocket_park":
        dg = s * np.minimum(0.20, open_space(df))
        out = add_green(df, dg, slopes, built_share_replaced=0.5)
        out["dist_green_m"] = np.where(dg > 0.01, np.minimum(df["dist_green_m"], 100.0), df["dist_green_m"])
        return out
    if name == "green_roof":
        dg = s * 0.2 * df["bldg_cover"].to_numpy()                            # 20% of roof area greened
        return add_green(df, dg, slopes, built_share_replaced=0.0)
    if name == "cool_roof":
        out = df.copy()
        out["albedo"] = df["albedo"].to_numpy() + s * 0.25 * df["bldg_cover"].to_numpy()   # +0.25 roof albedo
        return out
    raise ValueError(name)


def custom_vegetation(df, add_pp, slopes):
    """User slider: +add_pp percentage points of vegetation cover (half replacing built surface)."""
    return add_green(df, np.full(len(df), add_pp / 100.0), slopes, built_share_replaced=0.5)


def _as_list(models):
    return list(models) if isinstance(models, (list, tuple)) else [models]


def change_members(models, df_new, df_old):
    """Predicted LST change from each model: array (n_models, n_rows)."""
    models = _as_list(models)
    feats = list(models[0].feature_names_in_)
    return np.vstack([m.predict(df_new[feats]) - m.predict(df_old[feats]) for m in models])


def run_scenario(models, df_new, df_old, ref_city, cfg_index):
    """Predicted LST change (median over the ensemble, with a 10th-90th percentile range), new LST and new
    vulnerability for rows of df_new (aligned with df_old). `models` is one model or a list (ensemble)."""
    mat = change_members(models, df_new, df_old)
    d = np.median(mat, axis=0)
    res = df_new.copy()
    res["lst_c"] = df_old["lst_c"].to_numpy() + d
    sc = score_with_reference(res, ref_city, cfg_index)
    out = pd.DataFrame({"d_lst": d, "d_lo": np.percentile(mat, 10, axis=0), "d_hi": np.percentile(mat, 90, axis=0),
                        "lst_new": res["lst_c"].to_numpy(), "vuln_new": sc["vuln_index"].to_numpy()}, index=df_old.index)
    out.attrs["members"] = mat
    return out


def rank_interventions(models, row_df, ref_city, cfg_index, slopes, strength=1.0):
    """Try each intervention on one cell (row_df has 1 row) and rank by predicted cooling (ensemble median)."""
    rows = []
    for key, label in INTERVENTIONS.items():
        new = apply_scenario(row_df, key, strength, slopes)
        r = run_scenario(models, new, row_df, ref_city, cfg_index).iloc[0]
        rows.append({"key": key, "intervention": label, "d_lst_c": float(r["d_lst"]),
                     "d_range_more": float(r["d_lo"]), "d_range_less": float(r["d_hi"]),
                     "vuln_before": float(score_with_reference(row_df, ref_city, cfg_index)["vuln_index"].iloc[0]),
                     "vuln_after": float(r["vuln_new"])})
    out = pd.DataFrame(rows).sort_values("d_lst_c").reset_index(drop=True)
    out["vuln_change"] = out["vuln_after"] - out["vuln_before"]
    return out


def feasibility_note(row):
    """Plain-language constraints for one cell (row = Series)."""
    notes = []
    if row["bldg_cover"] > 0.6:
        notes.append("very dense buildings: little ground space, roofs are the main option")
    if row["dist_green_m"] > 800:
        notes.append("no park within ~800 m")
    if row["road_density"] * ROAD_WIDTH_M / 1e6 > 0.2:
        notes.append("large road area: roadside trees are possible")
    return "; ".join(notes) if notes else "no strong constraints detected"
