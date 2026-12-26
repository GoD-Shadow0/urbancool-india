"""Step 3: per-cell urban-form and amenity features from OpenStreetMap.

The city is queried in small tiles (Overpass times out on whole cities). Every feature is
clipped to its tile before measuring, so areas/lengths that straddle a tile edge are not
double counted. Output (one row per cell_id):
  bldg_cover      share of the cell covered by building footprints (0-1)
  road_density    road length per km2 (m/km2)
  green_frac      share covered by OSM parks / grass / woodland (0-1)
  water_frac      share covered by OSM water (0-1)
  dist_green_m    distance from cell centre to the nearest green area (m)
  dist_water_m    distance to nearest water body / river / canal (m)
  dist_health_m   distance to nearest hospital / clinic (m)
"""
import time
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.geometry import box

TAGS = {
    "buildings": {"building": True},
    "green": {"leisure": ["park", "garden", "recreation_ground", "playground", "nature_reserve"],
              "landuse": ["grass", "forest", "meadow", "village_green", "recreation_ground"],
              "natural": ["wood", "scrub", "grassland"]},
    "water": {"natural": "water", "waterway": ["river", "canal"]},
    "roads": {"highway": ["motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified"]},
    "health": {"amenity": ["hospital", "clinic", "doctors"]},
}


# ------------------------------------------------------------ pure aggregation helpers
def area_by_cell(cell_geoms, geoms):
    """Sum of intersection areas of `geoms` with each cell (array aligned with cell_geoms)."""
    out = np.zeros(len(cell_geoms))
    geoms = np.asarray([g for g in geoms if g is not None and not g.is_empty], dtype=object)
    if len(geoms) == 0:
        return out
    tree = shapely.STRtree(cell_geoms)
    gi, ci = tree.query(geoms, predicate="intersects")
    if len(gi) == 0:
        return out
    inter = shapely.intersection(geoms[gi], cell_geoms[ci])
    np.add.at(out, ci, shapely.area(inter))
    return out


def length_by_cell(cell_geoms, lines):
    out = np.zeros(len(cell_geoms))
    lines = np.asarray([g for g in lines if g is not None and not g.is_empty], dtype=object)
    if len(lines) == 0:
        return out
    tree = shapely.STRtree(cell_geoms)
    li, ci = tree.query(lines, predicate="intersects")
    if len(li) == 0:
        return out
    inter = shapely.intersection(lines[li], cell_geoms[ci])
    np.add.at(out, ci, shapely.length(inter))
    return out


def nearest_distance(points, targets, cap=5000.0):
    """Distance (m, projected CRS) from each point to the nearest target geometry; `cap` if none exist."""
    out = np.full(len(points), cap, dtype=float)
    if len(targets) == 0:
        return out
    tree = shapely.STRtree(np.asarray(targets, dtype=object))
    idx, d = tree.query_nearest(points, return_distance=True, all_matches=False)
    out[idx[0]] = np.minimum(d, cap)
    return out


# ------------------------------------------------------------ fetching
def make_tiles(boundary_wgs84, tile_deg):
    geom = boundary_wgs84.union_all()
    minx, miny, maxx, maxy = geom.bounds
    xs = np.arange(minx, maxx, tile_deg)
    ys = np.arange(miny, maxy, tile_deg)
    tiles = []
    for x in xs:
        for y in ys:
            t = box(x, y, min(x + tile_deg, maxx), min(y + tile_deg, maxy)).intersection(geom)
            if not t.is_empty and t.area > 0:
                tiles.append(t)
    return tiles


ENDPOINTS = ["https://overpass-api.de/api", "https://overpass.kumi.systems/api", "https://overpass.private.coffee/api"]


def fetch_osm(polygon_wgs84, tags, tries=6):
    """Download OSM features inside a polygon; empty GeoDataFrame if nothing is there.

    The public Overpass servers are slow and sometimes time out, so this retries with a growing wait
    and rotates between mirrors. Finished tiles are cached, so a restart never repeats completed work.
    """
    import time
    import osmnx as ox
    from osmnx._errors import InsufficientResponseError
    ox.settings.timeout = 600
    ox.settings.requests_timeout = 600
    ox.settings.log_console = False
    last = None
    for k in range(tries):
        ox.settings.overpass_url = ENDPOINTS[k % len(ENDPOINTS)]
        try:
            gdf = ox.features_from_polygon(polygon_wgs84, tags)
            return gdf[["geometry"]].reset_index(drop=True)
        except InsufficientResponseError:
            return gpd.GeoDataFrame(geometry=[], crs=4326)
        except Exception as e:
            last = e
            wait = 20 * (k + 1)
            print(f"   OSM retry {k + 1}/{tries} ({type(e).__name__}); waiting {wait}s, next server")
            time.sleep(wait)
    raise RuntimeError(f"OpenStreetMap kept failing: {last}. Re-run later; finished tiles are cached.")


def run_city(grid, boundary_wgs84, epsg, tile_deg, sleep_s, out_dir, city, fetch=fetch_osm):
    """`fetch(polygon_wgs84, tags) -> GeoDataFrame` is injectable so the logic can be tested offline."""
    cells = grid.to_crs(epsg)
    cell_geoms = cells.geometry.to_numpy()
    n = len(cells)
    acc = {k: np.zeros(n) for k in ("bldg_area", "road_len", "green_area", "water_area")}
    keep = {"green": [], "water": [], "health": []}
    cache = out_dir / city
    cache.mkdir(parents=True, exist_ok=True)

    tiles = make_tiles(boundary_wgs84, tile_deg)
    for t, tile in enumerate(tiles):
        f = cache / f"tile{t:04d}.npz"
        tile_utm = gpd.GeoSeries([tile], crs=4326).to_crs(epsg).iloc[0]
        if f.exists():
            z = np.load(f, allow_pickle=True)
            for k in acc:
                acc[k] += z[k]
            for k in keep:
                keep[k].extend(list(z[k + "_geoms"]))
            continue
        print(f"[{city}] OSM tile {t + 1}/{len(tiles)}")
        got = {}
        for name, tags in TAGS.items():
            g = fetch(tile, tags)
            if len(g):
                g = g.to_crs(epsg)
                g = gpd.GeoDataFrame(geometry=shapely.intersection(g.geometry.to_numpy(), tile_utm), crs=epsg)
                g = g[~g.geometry.is_empty]
            got[name] = g
            time.sleep(sleep_s)

        polys = lambda g: [x for x in g.geometry if x.geom_type in ("Polygon", "MultiPolygon")]
        lines = lambda g: [x for x in g.geometry if x.geom_type in ("LineString", "MultiLineString")]
        b = polys(got["buildings"]) if len(got["buildings"]) else []
        r = lines(got["roads"]) if len(got["roads"]) else []
        # union so nested parks / overlapping water polygons are not counted twice
        gr = shapely.union_all(polys(got["green"])) if len(got["green"]) and polys(got["green"]) else None
        wp = polys(got["water"]) if len(got["water"]) else []
        wl = lines(got["water"]) if len(got["water"]) else []
        wu = shapely.union_all(wp) if wp else None
        hp = list(got["health"].geometry.centroid) if len(got["health"]) else []

        part = {
            "bldg_area": area_by_cell(cell_geoms, b),
            "road_len": length_by_cell(cell_geoms, r),
            "green_area": area_by_cell(cell_geoms, [gr] if gr is not None else []),
            "water_area": area_by_cell(cell_geoms, [wu] if wu is not None else []),
        }
        tg = {"green": [gr] if gr is not None else [],
              "water": ([wu] if wu is not None else []) + wl,
              "health": hp}
        np.savez(f, **part, **{k + "_geoms": np.array(v, dtype=object) for k, v in tg.items()})
        for k in acc:
            acc[k] += part[k]
        for k in keep:
            keep[k].extend(tg[k])
        # note: a failed tile raises; re-run and finished tiles are skipped via the cache

    cell_area = cells.geometry.area.values
    centres = cells.geometry.centroid.to_numpy()
    out = pd.DataFrame({
        "cell_id": cells["cell_id"].values,
        "bldg_cover": np.clip(acc["bldg_area"] / cell_area, 0, 1),
        "road_density": acc["road_len"] / (cell_area / 1e6),
        "green_frac": np.clip(acc["green_area"] / cell_area, 0, 1),
        "water_frac": np.clip(acc["water_area"] / cell_area, 0, 1),
        "dist_green_m": nearest_distance(centres, keep["green"]),
        "dist_water_m": nearest_distance(centres, keep["water"]),
        "dist_health_m": nearest_distance(centres, keep["health"]),
    })
    out.to_csv(out_dir / f"{city}_osm.csv", index=False)
    print(f"[{city}] wrote {len(out):,} cells -> {out_dir / (city + '_osm.csv')}")
    return out
