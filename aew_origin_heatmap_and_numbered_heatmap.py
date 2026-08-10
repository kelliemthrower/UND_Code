import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import LinearSegmentedColormap

# Define your list of colors (Hex codes, named colors, or RGB tuples)
colors = ["#3A0658", "#8026c5", "#0E0ED3","#1DA6EA", "#0d7d32", "#0FE83E","#C5B719", "#f2d21b", "#DE710C","#ECAC52", "#9f0606", "#EC7168"] 
gay = LinearSegmentedColormap.from_list("my_gradient", colors)


#settings
single_year      = 1980
clim_start       = 1980
clim_end         = 2014
dist_threshold   = 250         
grid_res         = 2.0         
map_extent       = [-90, 40, 0, 40]
RESOLUTION       = 0.25
MODEL = 'VHR'
aew_dir  = f"/data/kellie.thrower/IPSL_{MODEL}_QTRACK/"
tc_file  = f"/home/kellie.thrower/senior-project/ipsl_data/ICO-{MODEL}_UZ.csv"

#•••••••••••••••••••••••••••••••••••
#helper functions
#•••••••••••••••••••••••••••••••••••

#Vectorised haversine distance (km).
def haversine(lon1, lat1, lon2, lat2):
    R = 6371
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))

#convert any longitude convention to -180 to 180
def lon_to_180(series):
    if series.min() < 0:
        return (series % 360 + 180) % 360 - 180
    return series

# return TC genesis lon/lat arrays for a given year
def load_tc(year):
    df = pd.read_csv(tc_file)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["year", "month", "day", "hour", "lon", "lat", "track_id"])
    df["lon"] = lon_to_180(df["lon"])
    df = df[df["year"] == year]
    genesis = df.groupby("track_id").first().reset_index()
    return genesis["lon"].values, genesis["lat"].values

# return list of (start_lon, start_lat) tuples for all AEW tracks in a year, also returns (end_lon, end_lat, is_tc) for single-year plotting.
def aew_start_points(year):
    path = (
        f"{aew_dir}/{year}_JunOct_{RESOLUTION}_deg/"
        f"AEW_tracks_post_processed_{year}_junOct.nc"
    )
    ds = xr.open_dataset(path)
    tc_lons, tc_lats = load_tc(year)

    starts, ends_info = [], []
    for system in ds.system.values:
        lon = ds.AEW_lon_smooth.sel(system=system).to_pandas()
        lat = ds.AEW_lat_smooth.sel(system=system).to_pandas()
        valid = lon.notna() & lat.notna()
        lon, lat = lon[valid], lat[valid]
        if len(lon) < 1:
            continue
        lon = lon_to_180(lon)

        start_lon, start_lat = lon.iloc[0], lat.iloc[0]
        end_lon,   end_lat   = lon.iloc[-1], lat.iloc[-1]

        starts.append((start_lon, start_lat))

        if len(tc_lons):
            dist   = haversine(end_lon, end_lat, tc_lons, tc_lats)
            is_tc  = bool(np.min(dist) <= dist_threshold)
        else:
            is_tc = False

        ends_info.append((lon, lat, start_lon, start_lat, end_lon, end_lat, is_tc))

    ds.close()
    return starts, ends_info

# bin AEW origin locations into a regular latitude–longitude grid
def bin_origins(start_points):
    lon_min, lon_max, lat_min, lat_max = map_extent

    lon_edges = np.arange(lon_min, lon_max + grid_res, grid_res)
    lat_edges = np.arange(lat_min, lat_max + grid_res, grid_res)

    lons = np.array([p[0] for p in start_points])
    lats = np.array([p[1] for p in start_points])

    counts, _, _ = np.histogram2d(
        lons, lats,
        bins=[lon_edges, lat_edges]
    )
    lon_centers = lon_edges[:-1] + grid_res / 2
    lat_centers = lat_edges[:-1] + grid_res / 2
    return lon_centers, lat_centers, counts

#•••••••••••••••••••••••••••••••••••
# fig 1 : single-year AEW tracks with 1°×1° origin grid
#•••••••••••••••••••••••••••••••••••

def plot_single_year(year=single_year):
    start_pts, ends_info = aew_start_points(year)
    lon_centers, lat_centers, counts = bin_origins(start_pts)

    fig = plt.figure(figsize=(20, 8))
    ax  = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(map_extent, crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.OCEAN,  color="#B0D6EF", alpha=0.9, zorder=0)
    ax.add_feature(cfeature.LAND,   color="#FFFFFF", alpha=0.6, zorder=1)
    ax.coastlines(resolution="110m", zorder=4)
    ax.add_feature(cfeature.BORDERS, linestyle=":", zorder=4)

    #add latitude/longitude gridlines and labels
    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.5,
        color="gray",
        alpha=0.5,
        linestyle="--"
    )

    #only label left and bottom axes
    gl.top_labels = False
    gl.right_labels = False

    #label spacing (every 10°)
    gl.xlocator = plt.FixedLocator(np.arange(-90, 41, 10))
    gl.ylocator = plt.FixedLocator(np.arange(0, 41, 5))

    #font size for the x and y axis
    gl.xlabel_style = {
        "size": 12,
        "weight": "bold"
    }

    gl.ylabel_style = {
        "size": 12,
        "weight": "bold"
    }

    #•••••••••••••••••••••••••••••••••••
    # draw 2°×2° shaded origin grid
    #•••••••••••••••••••••••••••••••••••

    cmap  = plt.cm.tab20c
    norm  = mcolors.Normalize(vmin=0, vmax=5)

    for i, clon in enumerate(lon_centers):
        for j, clat in enumerate(lat_centers):
            c = counts[i, j]
            if c == 0:
                # faint grey outline for empty cells
                rect = plt.Rectangle(
                    (clon - grid_res/2, clat - grid_res/2),
                    grid_res, grid_res,
                    linewidth=0.3, edgecolor="grey",
                    facecolor="none",
                    transform=ccrs.PlateCarree(), zorder=2
                )
            else:
                rect = plt.Rectangle(
                    (clon - grid_res/2, clat - grid_res/2),
                    grid_res, grid_res,
                    linewidth=0.3, edgecolor="grey",
                    facecolor=cmap(norm(c)), alpha=0.6,
                    transform=ccrs.PlateCarree(), zorder=2
                )
            ax.add_patch(rect)

    # colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar = plt.colorbar(
        sm,
        ax=ax,
        orientation="vertical",
        fraction=0.025,
        pad=0.02
    )

    # Force integer ticks
    cbar.set_ticks(np.arange(0, 6, 1))

    cbar.set_label(
        "AEW Origins per cell",
        fontsize=16,
        weight="bold"
    )

    # Larger, bold tick labels
    cbar.ax.tick_params(labelsize=16)

    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")

    #•••••••••••••••••••••••••••••••••••
    # draw tracks and the start/end markers
    #•••••••••••••••••••••••••••••••••••

    for (lon, lat, s_lon, s_lat, e_lon, e_lat, is_tc) in ends_info:
        ax.plot(lon, lat, linewidth=0.8, alpha=0.8, color="black",
                transform=ccrs.PlateCarree(), zorder=3)
        ax.plot(s_lon, s_lat, marker="o", color="green",  markersize=8,
                transform=ccrs.PlateCarree(), zorder=10)
        ax.plot(e_lon, e_lat, marker="x",
                color="red" if is_tc else "black", markersize=8,
                transform=ccrs.PlateCarree(), zorder=10)

    legend_elements = [
        Line2D([0],[0], marker="o", color="green",     label="AEW Start",
               markersize=9, linestyle="None"),
        Line2D([0],[0], marker="x", color="black", label="AEW End (No TC)",
               markersize=9, linestyle="None"),
        Line2D([0],[0], marker="x", color="red",       label="AEW End → TC Genesis",
               markersize=9, linestyle="None"),
        Patch(facecolor=cmap(0.8), edgecolor="grey", alpha=0.7,
              label="1°×1° Origin Density"),]

    ax.legend(handles=legend_elements, loc="lower left", fontsize=9)
    ax.set_title(
        f"Jun–Oct {year}  |  AEW Tracks & 2°x2° Origin Grid  |  TC match ≤{dist_threshold} km\nIPSL High Resolution",
        fontsize=20, weight="bold")

    plt.tight_layout()
    plt.show()

#•••••••••••••••••••••••••••••••••••
# fig 2 : 1980–1999 climatological origin heatmap
#•••••••••••••••••••••••••••••••••••

def plot_climatology(start_year=clim_start, end_year=clim_end):
    all_starts = []

    for yr in range(start_year, end_year + 1):
        print(f"  loading {yr} …")
        try:
            pts, _ = aew_start_points(yr)
            all_starts.extend(pts)
        except FileNotFoundError:
            print(f"  [skip] {yr} – file not found")

    if not all_starts:
        print("No data loaded. Check file paths.")
        return

    lon_centers, lat_centers, counts = bin_origins(all_starts)

    #•••••••••••••••••••••••••••••••••••
    # find the hottest cell
    #•••••••••••••••••••••••••••••••••••

    flat_idx      = np.unravel_index(np.argmax(counts), counts.shape)
    hot_lon       = lon_centers[flat_idx[0]]
    hot_lat       = lat_centers[flat_idx[1]]
    hot_count     = int(counts[flat_idx])

    print(f"\n  ★  Most active 1°×1° origin box: "
          f"({hot_lon:.1f}°, {hot_lat:.1f}°)  →  {hot_count} AEW origins "
          f"over {start_year}–{end_year}")

    #•••••••••••••••••••••••••••••••••••
    # rank all non-zero cells
    #•••••••••••••••••••••••••••••••••••

    rows = []
    for i in range(len(lon_centers)):
        for j in range(len(lat_centers)):
            if counts[i, j] > 0:
                rows.append({
                    "lon_center": lon_centers[i],
                    "lat_center": lat_centers[j],
                    "count":      int(counts[i, j])
                })
    df_rank = (pd.DataFrame(rows)
               .sort_values("count", ascending=False)
               .reset_index(drop=True))
    df_rank.index += 1
    print("\n  Top-10 origin boxes:\n")
    print(df_rank.head(10).to_string())
    df_rank.to_csv(f"aew_origin_counts_{start_year}_{end_year}.csv", index_label="rank")
    print(f"\n[saved] aew_origin_counts_{start_year}_{end_year}.csv")

    #•••••••••••••••••••••••••••••••••••
    # map 
    #•••••••••••••••••••••••••••••••••••

    fig = plt.figure(figsize=(20, 8))
    ax  = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(map_extent, crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.OCEAN, color="#CBD5E8", alpha=0.9, zorder=0)
    ax.add_feature(cfeature.LAND,  color="green", alpha=0.8, zorder=1)
    ax.coastlines(resolution="110m", linewidth=0.7, zorder=4)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5, zorder=10)

    ax.plot(
    [map_extent[0], map_extent[1]],
    [20, 20],
    color="blue",
    linewidth=2,
    transform=ccrs.PlateCarree(),
    zorder=5,
)

    ax.plot(
        [map_extent[0], map_extent[1]],
        [15, 15],
        color="purple",
        linewidth=2,
        transform=ccrs.PlateCarree(),
        zorder=5,
    )

    ax.plot(
        [map_extent[0], map_extent[1]],
        [5, 5],
        color="red",
        linewidth=2,
        transform=ccrs.PlateCarree(),
        zorder=5,
    )

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.4,
        color="gray",
        alpha=0.5,
        linestyle="--"
    )

    gl.top_labels = False
    gl.right_labels = False

    # Gridlines every 2°
    gl.xlocator = MultipleLocator(4)
    gl.ylocator = MultipleLocator(4)

    gl.xlabel_style = {"size": 10, "weight": "bold"}
    gl.ylabel_style = {"size": 10, "weight": "bold"}

    #colorbar min and max hard coded for consistency between models
    COLORBAR_MIN = 0
    COLORBAR_MAX = 120

    cmap = gay
    norm = mcolors.Normalize(vmin=COLORBAR_MIN, vmax=COLORBAR_MAX)
    
    for i, clon in enumerate(lon_centers):
        for j, clat in enumerate(lat_centers):
            c = counts[i, j]
            color   = cmap(norm(c)) if c > 0 else "none"
            rect = plt.Rectangle(
                (clon - grid_res/2, clat - grid_res/2),
                grid_res, grid_res,
                linewidth=0.2, edgecolor="#888888",
                facecolor=color,
                transform=ccrs.PlateCarree(), zorder=2
            )
            ax.add_patch(rect)

#comment out if you dont want numbers on the map for num of genesis points
            #•••••••••••••••••••••••••••••••••••
            
            if c > 0:
                ax.text(
                    clon,
                    clat,
                    f"{int(c)}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color="white",
                    transform=ccrs.PlateCarree(),
                    zorder=5
                )
            #•••••••••••••••••••••••••••••••••••

    
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar = plt.colorbar(
        sm,
        ax=ax,
        orientation="vertical",
        fraction=0.025,
        pad=0.02
    )

    cbar.set_label(
        f"Total AEW Origins ({start_year}–{end_year})",
        fontsize=16,
        weight="bold"
    )

    # Legend for reference latitude lines
    line_legend = [
        Line2D([0], [0], color="blue", lw=2, label="20°N"),
        Line2D([0], [0], color="purple", lw=2, label="15°N"),
        Line2D([0], [0], color="red", lw=2, label="5°N"),
    ]

    ax.legend(
        handles=line_legend,
        loc="upper right",
        fontsize=12,
        frameon=True,
        facecolor="white"
    )

    # Fixed tick locations
    ticks = np.arange(COLORBAR_MIN, COLORBAR_MAX + 1, 10)
    cbar.set_ticks(ticks)

    cbar.ax.tick_params(labelsize=16)

    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")
        

    ax.set_title(
        f"AEW distribution heatmap in 2° grid | {MODEL}",
        fontsize=20,
        weight="bold",
        pad=10
    )


#•••••••••••••••••••••••••••••••••••
#main
#•••••••••••••••••••••••••••••••••••
if __name__ == "__main__":
    print("── Figure 1: single-year track + origin grid ──")
    plot_single_year(single_year)

    print(f"\n── Figure 2: {clim_start}-{clim_end} climatology ──")
    plot_climatology(clim_start, clim_end)
