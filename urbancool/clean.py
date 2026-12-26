"""Step 4: merge raw tables, quality-filter, clean and engineer features.

Output: data/processed/<city>_features.csv  (one row per cell, `keep` marks usable cells)
        reports/<city>_data_quality.csv     (missingness and ranges before/after cleaning)
"""
import json
import numpy as np
import pandas as pd

ID_COLS = ["cell_id", "city", "col", "row", "cover", "area_km2", "lon", "lat"]


# ------------------------------------------------------------------ climate helpers
def rh_from_t_td(t_c, td_c):
    """Relative humidity (%) from air and dew-point temperature (Magnus formula)."""
    a, b = 17.625, 243.04
    return 100.0 * np.exp(a * td_c / (b + td_c)) / np.exp(a * t_c / (b + t_c))


def heat_index_c(t_c, rh):
    """NWS Rothfusz heat index (deg C). Below ~27 C it simply returns the Steadman estimate."""
    T = t_c * 9 / 5 + 32
    simple = 0.5 * (T + 61.0 + (T - 68.0) * 1.2 + rh * 0.094)
    hi = (-42.379 + 2.04901523 * T + 10.14333127 * rh - 0.22475541 * T * rh - 0.00683783 * T * T
          - 0.05481717 * rh * rh + 0.00122874 * T * T * rh + 0.00085282 * T * rh * rh
          - 0.00000199 * T * T * rh * rh)
    hi = hi if T >= 80 and (simple + T) / 2 >= 80 else simple
    return (hi - 32) * 5 / 9


# ------------------------------------------------------------------ cleaning steps
def merge_raw(grid_df, gee_csv, osm_csv=None, climate_json=None):
    df = grid_df[ID_COLS].copy()
    gee = pd.read_csv(gee_csv)
    df = df.merge(gee, on="cell_id", how="left")
    if osm_csv is not None and osm_csv.exists():
        osm = pd.read_csv(osm_csv).rename(columns={"green_frac": "osm_green_frac", "water_frac": "osm_water_frac"})
        df = df.merge(osm, on="cell_id", how="left")
    else:
        print("   WARNING: OSM features not found; OSM-based indicators will be missing.")
    if climate_json is not None and climate_json.exists():
        clim = json.loads(climate_json.read_text())
        df["t2m_max_c"] = clim["t2m_max_c"]
        df["dewpoint_c"] = clim["dewpoint_c"]
        rh = rh_from_t_td(clim["t2m_max_c"], clim["dewpoint_c"])
        df["rh_pct"] = rh
        df["heat_index_c"] = heat_index_c(clim["t2m_max_c"], rh)
    return df


def flag_quality(df, cfg):
    reason = pd.Series("", index=df.index)
    reason[df["lst_c"].isna()] = "no_lst"
    if "lst_valid" in df:
        reason[(reason == "") & (df["lst_valid"] < cfg["min_lst_valid_frac"])] = "low_lst_coverage"
    water = df.get("wc_water", pd.Series(0.0, index=df.index)).fillna(0)
    if "osm_water_frac" in df:
        water = np.maximum(water, df["osm_water_frac"].fillna(0))
    reason[(reason == "") & (water > cfg["max_water_frac"])] = "mostly_water"
    df["exclude_reason"] = reason
    df["keep"] = reason == ""
    return df


def winsorise(df, cols, lo_hi):
    lo, hi = lo_hi
    kept = df["keep"]
    for c in cols:
        a, b = df.loc[kept, c].quantile([lo, hi])
        df[c] = df[c].clip(a, b)
    return df


def fill_gaps(df, cols, min_neighbours):
    """Fill NaN with the median of the 8 neighbouring kept cells; fall back to the city median."""
    pos = {(c, r): i for i, (c, r) in enumerate(zip(df["col"], df["row"]))}
    keep = df["keep"].to_numpy()
    for col in cols:
        v = df[col].to_numpy(dtype=float).copy()
        todo = np.where(keep & np.isnan(v))[0]
        if len(todo) == 0:
            continue
        orig = v.copy()
        med = np.nanmedian(orig[keep])
        for i in todo:
            c, r = df["col"].iat[i], df["row"].iat[i]
            nb = [orig[pos[(c + dc, r + dr)]] for dc in (-1, 0, 1) for dr in (-1, 0, 1)
                  if (dc or dr) and (c + dc, r + dr) in pos
                  and keep[pos[(c + dc, r + dr)]] and not np.isnan(orig[pos[(c + dc, r + dr)]])]
            v[i] = np.median(nb) if len(nb) >= min_neighbours else med
        df[col] = v
    return df


def engineer(df):
    df["built_frac"] = df.get("wc_built")
    df["green_frac"] = df[["wc_tree", "wc_shrub", "wc_grass"]].sum(axis=1, min_count=1)
    df["pop_density"] = df["pop"] / df["area_km2"]
    pop = df["pop"]
    vul = (df["pop_children"] + df["pop_elderly"]) / pop.where(pop >= 1)
    df["vulnerable_share"] = vul.where(pop >= 1, 0.0).clip(0, 1)
    df["lst_anom"] = df["lst_c"] - df.loc[df["keep"], "lst_c"].median()      # deg C above/below the city median
    if "elev" in df:
        df["elev_rel"] = df["elev"] - df.loc[df["keep"], "elev"].median()    # relative height, comparable across cities
    return df


# ------------------------------------------------------------------ report
def quality_report(raw, clean, cols):
    rows = []
    for c in cols:
        if c not in raw:
            continue
        rows.append({"column": c, "missing_before": int(raw[c].isna().sum()), "missing_after": int(clean[c].isna().sum()),
                     "min": clean[c].min(), "median": clean[c].median(), "max": clean[c].max()})
    return pd.DataFrame(rows)


NUMERIC_EXCLUDE = set(ID_COLS) | {"keep", "exclude_reason", "t2m_max_c", "dewpoint_c", "rh_pct", "heat_index_c"}


def run_city(grid_df, city, gee_csv, osm_csv, climate_json, cfg_clean, out_csv, report_csv):
    raw = merge_raw(grid_df, gee_csv, osm_csv, climate_json)
    df = flag_quality(raw.copy(), cfg_clean)
    print(f"[{city}] {len(df):,} cells; kept {int(df['keep'].sum()):,}; excluded:\n"
          f"{df.loc[~df['keep'], 'exclude_reason'].value_counts().to_string() or '   none'}")
    num = [c for c in df.columns if c not in NUMERIC_EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]
    df = winsorise(df, num, cfg_clean["winsor"])
    df = fill_gaps(df, num, cfg_clean["max_gap_fill_neighbours"])
    df = engineer(df)
    feat_cols = [c for c in df.columns if c not in NUMERIC_EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]
    quality_report(raw, df.loc[df["keep"]], feat_cols).to_csv(report_csv, index=False)
    df.to_csv(out_csv, index=False)
    print(f"[{city}] wrote {out_csv}")
    return df
