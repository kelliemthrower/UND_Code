import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import LinearSegmentedColormap

# Define your list of colors (Hex codes, named colors, or RGB tuples)
colors = ["#3A0658", "#8026c5", "#0E0ED3","#1DA6EA", "#0d7d32", "#0FE83E","#C5B719", "#f2d21b", "#DE710C","#ECAC52", "#9f0606", "#EC7168"] 

# Create the continuous colormap
gay = LinearSegmentedColormap.from_list("my_gradient", colors)



# ─── CONFIG ───────────────────────────────────────────────────────────────────

clim_start = 1950
clim_end   = 2014

grid_res   = 2.0

map_extent = [-90, 20, 0, 40]

aew_dir = "/data/kellie.thrower/IPSL_VHR_QTRACK/"

# ─── HELPERS ──────────────────────────────────────────────────────────────────

def haversine(lon1, lat1, lon2, lat2):
    """
    Great-circle distance in km.
    """
    R = 6371.0

    lon1 = np.radians(lon1)
    lat1 = np.radians(lat1)
    lon2 = np.radians(lon2)
    lat2 = np.radians(lat2)

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2.0) ** 2
    )

    return 2.0 * R * np.arcsin(np.sqrt(a))


def lon_to_180(lon):
    """
    Convert longitudes to [-180,180).
    """
    return (lon + 180) % 360 - 180


# ─── GRID SETUP ───────────────────────────────────────────────────────────────

lon_min, lon_max, lat_min, lat_max = map_extent

lon_edges = np.arange(
    lon_min,
    lon_max + grid_res,
    grid_res
)

lat_edges = np.arange(
    lat_min,
    lat_max + grid_res,
    grid_res
)

lon_centers = lon_edges[:-1] + grid_res / 2
lat_centers = lat_edges[:-1] + grid_res / 2

speed_sum = np.zeros(
    (len(lon_centers), len(lat_centers))
)

speed_count = np.zeros_like(speed_sum)

# ─── PROCESS YEARS ────────────────────────────────────────────────────────────

for year in range(clim_start, clim_end + 1):

    path = (
        f"{aew_dir}/{year}_JunOct_0.25_deg/"
        f"AEW_tracks_post_processed_{year}_junOct.nc"
    )

    try:
        ds = xr.open_dataset(path)

    except FileNotFoundError:
        print(f"Skipping {year}")
        continue

    print(f"Processing {year}")

    for system in ds.system.values:

        lon = ds.AEW_lon_smooth.sel(system=system).values
        lat = ds.AEW_lat_smooth.sel(system=system).values

        valid = np.isfinite(lon) & np.isfinite(lat)

        lon = lon[valid]
        lat = lat[valid]

        if len(lon) < 2:
            continue

        lon = lon_to_180(lon)

        for i in range(len(lon) - 1):

            lon1 = lon[i]
            lat1 = lat[i]

            lon2 = lon[i + 1]
            lat2 = lat[i + 1]

            dist_km = haversine(
                lon1,
                lat1,
                lon2,
                lat2
            )

            # assumes 6-hour tracking interval
            speed_ms = (
                dist_km * 1000.0
            ) / (6 * 3600)

            mid_lon = 0.5 * (lon1 + lon2)
            mid_lat = 0.5 * (lat1 + lat2)

            if not (
                lon_min <= mid_lon < lon_max
                and lat_min <= mid_lat < lat_max
            ):
                continue

            ix = np.digitize(
                mid_lon,
                lon_edges
            ) - 1

            iy = np.digitize(
                mid_lat,
                lat_edges
            ) - 1

            if (
                0 <= ix < len(lon_centers)
                and 0 <= iy < len(lat_centers)
            ):
                speed_sum[ix, iy] += speed_ms
                speed_count[ix, iy] += 1

    ds.close()

# ─── MEAN SPEED ───────────────────────────────────────────────────────────────

mean_speed = np.divide(
    speed_sum,
    speed_count,
    out=np.full_like(speed_sum, np.nan),
    where=speed_count > 0
)

# ─── PLOT ─────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(20, 8))

ax = plt.axes(
    projection=ccrs.PlateCarree()
)

ax.set_extent(
    map_extent,
    crs=ccrs.PlateCarree()
)

ax.add_feature(
    cfeature.OCEAN,
    color="#CBD5E8",
    alpha=0.9
)

ax.add_feature(
    cfeature.LAND,
    color="#FFFFFF",
    alpha=0.8
)

ax.coastlines(
    resolution="110m",
    linewidth=0.7
)

ax.add_feature(
    cfeature.BORDERS,
    linestyle=":"
)

#cmap = plt.cm.twilight_r
cmap = gay

vmin = np.nanpercentile(
    mean_speed,
    5
)

vmax = np.nanpercentile(
    mean_speed,
    95
)

norm = mcolors.Normalize(
    vmin=vmin,
    vmax=vmax
)

for i, clon in enumerate(lon_centers):
    for j, clat in enumerate(lat_centers):

        value = mean_speed[i, j]

        if np.isnan(value):
            continue

        rect = plt.Rectangle(
            (
                clon - grid_res / 2,
                clat - grid_res / 2
            ),
            grid_res,
            grid_res,
            facecolor=cmap(norm(value)),
            edgecolor="none",
            transform=ccrs.PlateCarree(),
            zorder=2
        )

        ax.add_patch(rect)

sm = plt.cm.ScalarMappable(
    cmap=cmap,
    norm=norm
)

sm.set_array([])

cbar = plt.colorbar(
    sm,
    ax=ax,
    orientation="vertical",
    fraction=0.025,
    pad=0.02
)

cbar.set_label(
    "Mean AEW Speed (m s$^{-1}$)",
    fontsize=16,
    weight="bold"
)

cbar.ax.tick_params(
    labelsize=14
)

ax.set_title(
    f"Mean AEW Propagation Speed ({clim_start}-{clim_end})\n"
    f"Jun–Oct | {grid_res}°×{grid_res}° Grid",
    fontsize=20,
    weight="bold"
)

plt.tight_layout()

plt.savefig(
    f"aew_mean_speed_{clim_start}_{clim_end}.png",
    dpi=150
)

plt.show()

print(
    f"[saved] aew_mean_speed_{clim_start}_{clim_end}.png"
)
