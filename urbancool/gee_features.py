"""Step 2: per-cell satellite features from Google Earth Engine (GEE).

Run on YOUR machine (or Google Colab) after `earthengine authenticate`.
Each chunk of cells is reduced in four groups (different native resolutions),
cached to disk, and merged into data/raw/gee/<city>_features.csv.

Output columns (one row per cell_id):
  lst_c        median daytime land surface temperature (deg C), Landsat 8/9 L2
  lst_n        mean number of valid Landsat scenes behind each pixel
  lst_valid    fraction of 30 m pixels with a clear LST value
  albedo       broadband albedo (Liang 2001, Landsat SR)
  elev, slope  SRTM terrain
  ndvi, ndbi, mndwi   Sentinel-2 median-composite indices
  wc_tree .. wc_water ESA WorldCover class fractions (10 m)
  ntl          VIIRS night-light radiance (nW/cm2/sr), proxy for infrastructure/activity
  pop, pop_children (<5 y), pop_elderly (65+)   WorldPop 100 m, SUM per cell
"""
import json
import time
import pandas as pd
import ee

WC_CLASSES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water"}


def init(project):
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)


def _window(col, years, months):
    return (col.filter(ee.Filter.calendarRange(min(years), max(years), "year"))
               .filter(ee.Filter.calendarRange(min(months), max(months), "month")))


# ---------------------------------------------------------------- image builders
def landsat_images(region, years, months):
    def prep(img):
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(0b11110).eq(0).And(img.select("QA_RADSAT").eq(0))  # no dilated cloud/cirrus/cloud/shadow
        lst = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15)
        lst = lst.updateMask(lst.gt(10).And(lst.lt(70)))
        sr = img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(0.0000275).add(-0.2)
        albedo = sr.expression(
            "0.356*B2 + 0.130*B4 + 0.373*B5 + 0.085*B6 + 0.072*B7 - 0.0018",
            {"B2": sr.select("SR_B2"), "B4": sr.select("SR_B4"), "B5": sr.select("SR_B5"),
             "B6": sr.select("SR_B6"), "B7": sr.select("SR_B7")})
        albedo = albedo.updateMask(albedo.gt(0).And(albedo.lt(1)))
        return ee.Image.cat([lst.rename("lst_c"), albedo.rename("albedo")]).updateMask(clear)

    col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
           .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
           .filterBounds(region))
    col = _window(col, years, months).map(prep)
    med = col.median()
    n = col.select("lst_c").count().rename("lst_n")
    valid = med.select("lst_c").gt(-100).unmask(0).rename("lst_valid")
    dem = ee.Image("USGS/SRTMGL1_003")
    terrain = ee.Image.cat([dem.select("elevation").rename("elev"), ee.Terrain.slope(dem).rename("slope")])
    return ee.Image.cat([med, n, valid, terrain])


def optical_images(region, years, months, max_cloud):
    col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region)
    col = _window(col, years, months).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))

    def prep(img):
        scl = img.select("SCL")
        good = scl.neq(1).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        img = img.updateMask(good)
        return ee.Image.cat([
            img.normalizedDifference(["B8", "B4"]).rename("ndvi"),
            img.normalizedDifference(["B11", "B8"]).rename("ndbi"),
            img.normalizedDifference(["B3", "B11"]).rename("mndwi"),
        ])

    idx = col.map(prep).median()
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    fr = [wc.eq(code).rename(f"wc_{name}") for code, name in WC_CLASSES.items()]
    return ee.Image.cat([idx] + fr)


def ntl_image(ntl_years):
    col = (ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG")
           .filterDate(f"{min(ntl_years)}-01-01", f"{max(ntl_years) + 1}-01-01")
           .select("avg_rad"))
    return col.median().rename("ntl")


def population_image(year):
    col = (ee.ImageCollection("WorldPop/GP/100m/pop_age_sex")
           .filter(ee.Filter.eq("country", "IND"))
           .filter(ee.Filter.eq("year", year)))
    img = col.mosaic()
    kids = ["M_0", "M_1", "F_0", "F_1"]
    old = ["M_65", "M_70", "M_75", "M_80", "F_65", "F_70", "F_75", "F_80"]
    return ee.Image.cat([
        img.select("population").rename("pop"),
        img.select(kids).reduce(ee.Reducer.sum()).rename("pop_children"),
        img.select(old).reduce(ee.Reducer.sum()).rename("pop_elderly"),
    ])


def city_climate(region, years, months):
    """City-level (not per-cell) ERA5-Land covariates: ERA5 is ~9 km, far coarser than 500 m cells."""
    col = _window(ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR"), years, months)
    img = col.select(["temperature_2m_max", "dewpoint_temperature_2m"]).mean()
    d = img.reduceRegion(ee.Reducer.mean(), region, 11132).getInfo()
    return {"t2m_max_c": d["temperature_2m_max"] - 273.15, "dewpoint_c": d["dewpoint_temperature_2m"] - 273.15}


# ---------------------------------------------------------------- plumbing
def cells_to_fc(df_chunk):
    feats = []
    for cid, geom in zip(df_chunk["cell_id"], df_chunk["geometry"]):
        coords = [[round(x, 6), round(y, 6)] for x, y in geom.exterior.coords]
        feats.append(ee.Feature(ee.Geometry.Polygon([coords], "EPSG:4326", False), {"cell_id": cid}))
    return ee.FeatureCollection(feats)


def _reduce(img, fc, reducer, scale, tries=4):
    for k in range(tries):
        try:
            res = img.reduceRegions(collection=fc, reducer=reducer, scale=scale, tileScale=4).getInfo()
            return pd.DataFrame([f["properties"] for f in res["features"]])
        except Exception as e:  # network blips, quota, memory
            wait = 10 * (k + 1)
            print(f"   retry {k + 1}/{tries} after error: {str(e)[:120]} (waiting {wait}s)")
            time.sleep(wait)
    raise RuntimeError("Earth Engine request kept failing; reduce gee.chunk_cells and re-run (finished chunks are cached).")


def check_datasets(region, years, months, cfg_gee):
    """Cheap pre-flight: confirms every dataset id and band name works before the long run."""
    print("Landsat scenes :", _window(ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")).filterBounds(region), years, months).size().getInfo())
    print("Sentinel-2     :", _window(ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region),
                                      years, months).size().getInfo())
    print("WorldPop bands :", population_image(cfg_gee["worldpop_year"]).bandNames().getInfo())
    print("VIIRS months   :", ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG").filterDate(
        f"{min(cfg_gee['ntl_years'])}-01-01", f"{max(cfg_gee['ntl_years']) + 1}-01-01").size().getInfo())
    print("Climate        :", city_climate(region, years, months))
    print("All dataset ids resolved.")


def extract_city(grid, city, months, cfg_gee, out_dir):
    years = cfg_gee["years"]
    minx, miny, maxx, maxy = grid.to_crs(4326).total_bounds
    region = ee.Geometry.Rectangle([minx, miny, maxx, maxy])

    groups = [
        ("landsat", landsat_images(region, years, months), ee.Reducer.mean(), 30),
        ("optical", optical_images(region, years, months, cfg_gee["max_cloud_pct_s2"]), ee.Reducer.mean(), 10),
        ("ntl", ntl_image(cfg_gee["ntl_years"]), ee.Reducer.mean(), 500),
        ("pop", population_image(cfg_gee["worldpop_year"]), ee.Reducer.sum(), 100),
    ]
    g4326 = grid.to_crs(4326)[["cell_id", "geometry"]].reset_index(drop=True)
    size = cfg_gee["chunk_cells"]
    cache = out_dir / city
    cache.mkdir(parents=True, exist_ok=True)
    n_chunks = (len(g4326) + size - 1) // size

    parts = []
    for k in range(n_chunks):
        chunk = g4326.iloc[k * size:(k + 1) * size]
        fc = None
        merged = None
        for name, img, reducer, scale in groups:
            f = cache / f"chunk{k:03d}_{name}.csv"
            if f.exists():
                df = pd.read_csv(f)
            else:
                if fc is None:
                    fc = cells_to_fc(chunk)
                print(f"[{city}] chunk {k + 1}/{n_chunks} group {name} ...")
                df = _reduce(img, fc, reducer, scale)
                df.to_csv(f, index=False)
            # a single-band image comes back named after the reducer ("mean"), not the band
            if name == "ntl" and "mean" in df.columns:
                df = df.rename(columns={"mean": "ntl"})
            merged = df if merged is None else merged.merge(df, on="cell_id", how="outer")
        parts.append(merged)

    feats = pd.concat(parts, ignore_index=True)
    feats.to_csv(out_dir / f"{city}_features.csv", index=False)
    clim = city_climate(region, years, months)
    (out_dir / f"{city}_climate.json").write_text(json.dumps(clim, indent=2))
    print(f"[{city}] wrote {len(feats):,} cells -> {out_dir / (city + '_features.csv')}")
    return feats
