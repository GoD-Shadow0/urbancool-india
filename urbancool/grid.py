"""Step 1: build the 500 m analysis grid for a city.

Cells are squares in the city's local UTM projection, so every cell is exactly
size_m x size_m. cell_id encodes the integer column/row, which also gives us
cell adjacency for gap filling later without any extra geometry work.
"""
import numpy as np
import geopandas as gpd
import shapely
from shapely.geometry import box


def fetch_boundary(place, boundary_file=None):
    """Return the city boundary as a WGS84 GeoDataFrame (one dissolved polygon)."""
    if boundary_file:
        gdf = gpd.read_file(boundary_file)
    else:
        import osmnx as ox
        gdf = ox.geocode_to_gdf(place)
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
    if gdf.empty:
        raise ValueError(f"No polygon boundary found for {place!r}; supply boundary_file.")
    gdf = gdf.to_crs(4326)
    return gpd.GeoDataFrame(geometry=[gdf.union_all()], crs=4326)


def make_grid(boundary_wgs84, city, epsg, size_m=500, min_cover=0.5):
    """Square fishnet in UTM, kept where >= min_cover of the cell is inside the boundary."""
    b = boundary_wgs84.to_crs(epsg)
    geom = b.union_all()
    minx, miny, maxx, maxy = geom.bounds
    c0, r0 = int(np.floor(minx / size_m)), int(np.floor(miny / size_m))
    c1, r1 = int(np.ceil(maxx / size_m)), int(np.ceil(maxy / size_m))
    cols = np.arange(c0, c1)
    rows = np.arange(r0, r1)
    cc, rr = np.meshgrid(cols, rows)
    cc, rr = cc.ravel(), rr.ravel()
    cells = shapely.box(cc * size_m, rr * size_m, (cc + 1) * size_m, (rr + 1) * size_m)
    shapely.prepare(geom)
    cover = shapely.area(shapely.intersection(cells, geom)) / float(size_m * size_m)
    keep = cover >= min_cover
    gdf = gpd.GeoDataFrame(
        {
            "city": city,
            "col": cc[keep] - c0,        # 0-based, used for neighbour lookup
            "row": rr[keep] - r0,
            "cover": np.round(cover[keep], 3),
            "area_km2": (size_m / 1000.0) ** 2,
        },
        geometry=cells[keep],
        crs=epsg,
    )
    gdf["cell_id"] = [f"{city}_{c}_{r}" for c, r in zip(gdf["col"], gdf["row"])]
    cen = gdf.geometry.centroid.to_crs(4326)
    gdf["lon"] = np.round(cen.x.values, 6)
    gdf["lat"] = np.round(cen.y.values, 6)
    return gdf[["cell_id", "city", "col", "row", "cover", "area_km2", "lon", "lat", "geometry"]].reset_index(drop=True)


def save_grid(grid, boundary_wgs84, dirs, city):
    grid.to_file(dirs["grid"] / f"{city}_grid.gpkg", layer="grid", driver="GPKG")
    boundary_wgs84.to_file(dirs["grid"] / f"{city}_boundary.geojson", driver="GeoJSON")


def load_grid(dirs, city):
    return gpd.read_file(dirs["grid"] / f"{city}_grid.gpkg", layer="grid")


def preview_png(grid, boundary_wgs84, path, city):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    b = boundary_wgs84.to_crs(grid.crs)
    grid.plot(ax=ax, facecolor="#cfe0f3", edgecolor="none")
    b.boundary.plot(ax=ax, color="#c04b2b", linewidth=1.2)
    ax.set_title(f"{city}: {len(grid):,} cells (check the boundary looks right)")
    ax.set_axis_off()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
