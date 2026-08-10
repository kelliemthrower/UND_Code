import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import xarray as xr
import pandas as pd
from matplotlib.lines import Line2D

#makes all the text on the figure bold
plt.rcParams.update({
    "font.weight": "bold",
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.major.width": 1.5,
    "ytick.major.width": 1.5
})

#••••••••••••••••••••••••••••
# filepaths
#••••••••••••••••••••••••••••
ibtracs_file = "/data/jacob.carstens/BestTrack/IBTrACS/NC/IBTrACS.ALL.v04r01.nc"

model_files = {
    "VHR": "/home/kellie.thrower/senior-project/ipsl_data/ICO-VHR_UZ.csv",
    "HR":  "/home/kellie.thrower/senior-project/ipsl_data/ICO-HR_UZ.csv",
    "MR":  "/home/kellie.thrower/senior-project/ipsl_data/ICO-MR_UZ.csv",
    "LR":  "/home/kellie.thrower/senior-project/ipsl_data/ICO-LR_UZ.csv"
}

#••••••••••••••••••••••••••••
# regions
#••••••••••••••••••••••••••••
#entire map/atlantic
lon_min, lon_max = -100, 0
lat_min, lat_max = 0, 50

#mdr
box_lon_min, box_lon_max = -80, -10
box_lat_min, box_lat_max = 5, 25

#••••••••••••••••••••••••••••
# ibtracs genesis
#••••••••••••••••••••••••••••
ds = xr.open_dataset(ibtracs_file, engine="netcdf4")

lats = ds['lat'].values
lons = ds['lon'].values
times = ds['time'].values

years = pd.to_datetime(times.ravel()).year.values.reshape(times.shape)

genesis_lats_ib = []
genesis_lons_ib = []

for s in range(lats.shape[0]):
    valid = ~np.isnan(lats[s]) & ~np.isnan(lons[s])
    if not np.any(valid):
        continue

    first_idx = np.argmax(valid)
    if np.any((years[s] >= 1980) & (years[s] <= 2014)):
        genesis_lats_ib.append(lats[s, first_idx])
        genesis_lons_ib.append(lons[s, first_idx])

genesis_lats_ib = np.array(genesis_lats_ib)
genesis_lons_ib = np.where(np.array(genesis_lons_ib) > 180,
                           np.array(genesis_lons_ib) - 360,
                           np.array(genesis_lons_ib))

#••••••••••••••••••••••••••••
# function for models
#••••••••••••••••••••••••••••
def get_model_genesis(filepath):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()

    df['year'] = df['year'].astype(int)
    df = df[(df['year'] >= 1980) & (df['year'] <= 2014)]

    if 'track_id' in df.columns:
        df = (
            df.sort_values(['track_id', 'year', 'month', 'day', 'hour'])
              .groupby('track_id', sort=False)
              .first()
              .reset_index()
        )

    lons = np.where(df['lon'] > 180, df['lon'] - 360, df['lon'])
    lats = df['lat'].values

    return lons, lats

#••••••••••••••••••••••••••••
# load all models
#••••••••••••••••••••••••••••
model_data = {}

for name, path in model_files.items():
    lons, lats = get_model_genesis(path)
    model_data[name] = (lons, lats)

#••••••••••••••••••••••••••••
# stepwise mask
#••••••••••••••••••••••••••••
lat_bins = [5, 10, 15, 20, 25, 30]
boxes_per_row = [3, 3, 1, 0, 0, 0]

def stepwise_atlantic_mask(lat, lon, lat_bins=None, boxes_per_row=None):
    lat = np.asarray(lat)
    lon = np.asarray(lon)

    # Map extent
    atl = (
        (lat >= lat_min) & (lat <= lat_max) &
        (lon >= lon_min) & (lon <= lon_max)
    )

    # Create exclusion mask (orange boxes)
    excluded = np.zeros_like(lat, dtype=bool)

    for i, lat0 in enumerate(lat_bins):
        n_boxes = boxes_per_row[i]
        lon_start = -100

        for b in range(n_boxes):
            lon0 = lon_start + b * 5

            excluded |= (
                (lat >= lat0) &
                (lat < lat0 + 5) &
                (lon >= lon0) &
                (lon < lon0 + 5)
            )

    # Remove shaded regions
    atl = atl & ~excluded

    # MDR box
    mdr = (
        atl &
        (lat >= box_lat_min) & (lat <= box_lat_max) &
        (lon >= box_lon_min) & (lon <= box_lon_max)
    )

    return mdr, atl

#••••••••••••••••••••••••••••
# statistics storage
#••••••••••••••••••••••••••••
results = {}

# IBTrACS
ib_mdr, ib_atl = stepwise_atlantic_mask(
    genesis_lats_ib,
    genesis_lons_ib,
    lat_bins,
    boxes_per_row
)

results["IBTrACS"] = {
    "lons": genesis_lons_ib,
    "lats": genesis_lats_ib,
    "mdr": ib_mdr,
    "atl": ib_atl
}

# Models
for name, (lons, lats) in model_data.items():
    mdr, atl = stepwise_atlantic_mask(
        lats,
        lons,
        lat_bins,
        boxes_per_row
    )

    results[name] = {
        "lons": lons,
        "lats": lats,
        "mdr": mdr,
        "atl": atl
    }

#••••••••••••••••••••••••••••
# print statistics
#••••••••••••••••••••••••••••
print("\n===== GENESIS STATISTICS (ATLANTIC ONLY) =====\n")

for name, d in results.items():
    total = np.sum(d["atl"])
    inside = np.sum(d["mdr"])
    rest = np.sum(d["atl"] & ~d["mdr"])

    pct_in = inside / total * 100
    pct_out = rest / total * 100

    print(f"{name}:")
    print(f"  Total: {total}")
    print(f"  MDR:   {inside} ({pct_in:.2f}%)")
    print(f"  Rest:  {rest} ({pct_out:.2f}%)\n")

#••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••
# pie chart plot
#••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••
fig, axes = plt.subplots(2, 3, figsize=(20, 14))  # bigger figure
axes = axes.flatten()

for ax, (name, d) in zip(axes, results.items()):
    inside = np.sum(d["mdr"])
    rest = np.sum(d["atl"] & ~d["mdr"])

    labels = ['MDR', 'Rest of the\nAtlantic']  # wrapped text

    wedges, texts, autotexts = ax.pie(
        [inside, rest],
        labels=labels,
        colors=["#9FC5E0", "#2596E7"],
        autopct='%1.1f%%',
        startangle=90,
        textprops={'fontsize': 12},   
        radius=1.2,
        wedgeprops={'edgecolor': "#162B3B", 'linewidth': 2}       
    )

    ax.set_title(name, fontsize=13)

# turn off unused subplot
for j in range(len(results), len(axes)):
    axes[j].axis('off')

plt.suptitle(f"\nGenesis Location in MDR versus Rest of Atlantic Ocean\nMasked EPAC 1980-2014\n", fontsize=25, fontweight = 'bold')

plt.subplots_adjust(wspace=0.3, hspace=0.3)  # better spacing
plt.show()

#••••••••••••••••••••••••••••
# scatter plot
#••••••••••••••••••••••••••••
fig, axes = plt.subplots(
    2, 3,
    figsize=(20, 10),
    subplot_kw={"projection": ccrs.PlateCarree()}
)
axes = axes.flatten()

colors = {
    "IBTrACS": "gray",
    "VHR": "#E99D9D",
    "HR": "#EFA573",
    "MR": "#F2D36F",
    "LR": "#7BE66A"
}

for ax, (name, d) in zip(axes, results.items()):

    ax.set_extent([lon_min, lon_max, lat_min, lat_max])

    ax.add_feature(cfeature.LAND, facecolor="lightgray")
    ax.add_feature(cfeature.OCEAN, facecolor="#C3E0E7")
    ax.add_feature(cfeature.LAKES, facecolor="#C3E0E7")
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=":")
    ax.add_feature(cfeature.STATES, linestyle=":")

    # Draw excluded boxes
    for i, lat0 in enumerate(lat_bins):
        n_boxes = boxes_per_row[i]
        lon_start = -100

        for b in range(n_boxes):
            lon0 = lon_start + b * 5

            ax.fill(
                [lon0, lon0 + 5, lon0 + 5, lon0, lon0],
                [lat0, lat0, lat0 + 5, lat0 + 5, lat0],
                color="orange",
                alpha=0.35,
                transform=ccrs.PlateCarree(),
                zorder=2
            )

    # Draw MDR box
    rect = mpatches.Rectangle(
        (box_lon_min, box_lat_min),
        box_lon_max - box_lon_min,
        box_lat_max - box_lat_min,
        linewidth=2.5,
        edgecolor="red",
        facecolor="none",
        transform=ccrs.PlateCarree(),
        zorder=5
    )
    ax.add_patch(rect)

    # -----------------------------
    # Count genesis points by grid box
    # -----------------------------

    grid_res = 5 # degrees

    lon_bins = np.arange(
        lon_min,
        lon_max + grid_res,
        grid_res
    )

    lat_bins_grid = np.arange(
        lat_min,
        lat_max + grid_res,
        grid_res
    )

    counts, lon_edges, lat_edges = np.histogram2d(
        d["lons"][d["atl"]],
        d["lats"][d["atl"]],
        bins=[lon_bins, lat_bins_grid]
    )

    # -----------------------------
    # Scatter genesis points
    # -----------------------------

    # All valid Atlantic points (gray)
    ax.scatter(
        d["lons"][d["atl"]],
        d["lats"][d["atl"]],
        color="#FFFFFF",
        edgecolor="black",
        linewidth=0.3,
        s=30,
        transform=ccrs.PlateCarree(),
        zorder=3
    )

    # MDR points only (colored)
    ax.scatter(
        d["lons"][d["mdr"]],
        d["lats"][d["mdr"]],
        color=colors[name],
        edgecolor="black",
        linewidth=0.5,
        s=40,
        transform=ccrs.PlateCarree(),
        zorder=4
    )

        # Legend
    legend_handles = [
        Line2D(
            [0], [0],
            marker='o',
            color='w',
            label='MDR',
            markerfacecolor=colors[name],
            markeredgecolor='black',
            markersize=8
        ),
        Line2D(
            [0], [0],
            marker='o',
            color='w',
            label='ATL',
            markerfacecolor='white',
            markeredgecolor='black',
            markersize=8
        )
    ]

    ax.legend(
        handles=legend_handles,
        loc='upper right',
        fontsize=10,
        frameon=True,
        facecolor='white'
    )
    
    ax.set_title(name, fontsize=13)

# Hide unused panel
for ax in axes[len(results):]:
    ax.axis("off")

plt.suptitle(
    "Tropical Cyclone Genesis Comparison (1980–2014)\nObservations vs IPSL",
    fontsize=25,
    fontweight="bold"
)

plt.tight_layout()
plt.show()
