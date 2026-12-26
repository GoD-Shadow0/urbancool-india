"""Quick choropleth maps for progress reviews and slides."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_column(grid, df, column, path, title, cmap="YlOrRd", mark_hotspots=True):
    g = grid.merge(df[["cell_id", column] + (["hotspot"] if mark_hotspots and "hotspot" in df else [])],
                   on="cell_id", how="left")
    fig, ax = plt.subplots(figsize=(7, 6.5))
    grid.plot(ax=ax, facecolor="#eeeeee", edgecolor="none")
    g.dropna(subset=[column]).plot(column=column, ax=ax, cmap=cmap, legend=True, edgecolor="none",
                                   legend_kwds={"shrink": 0.7, "label": column})
    if mark_hotspots and "hotspot" in g:
        h = g[g["hotspot"] == True]  # noqa: E712
        if len(h):
            h.boundary.plot(ax=ax, color="black", linewidth=0.4)
    ax.set_title(title)
    ax.set_axis_off()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
