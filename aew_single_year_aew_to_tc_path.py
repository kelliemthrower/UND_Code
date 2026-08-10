import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.lines import Line2D
import numpy as np

year = 2008

# =========================
# Haversine distance
# =========================
def haversine(lon1, lat1, lon2, lat2):
    R = 6371  

    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arcsin(np.sqrt(a))

    return R * c


# =========================
# LOAD AEW DATA
# =========================
aew_file = "/home/kellie.thrower/senior-project/qtrack/qtrack_hr_data/2008_JunOct_0.5_deg/AEW_tracks_post_processed_2008_junOct.nc"
ds = xr.open_dataset(aew_file)

systems = ds.system.values


# =========================
# LOAD TC DATA
# =========================
tc_file = "/home/kellie.thrower/senior-project/ipsl_data/ICO-HR_UZ.csv"
df_tc = pd.read_csv(tc_file)

df_tc.columns = df_tc.columns.str.strip()
df_tc = df_tc.dropna(subset=['year','month','day','hour','lon','lat','track_id'])

df_tc['track_id'] = df_tc['track_id'].astype(str)

# longitude fix
if df_tc['lon'].min() < 0:
    df_tc['lon'] = df_tc['lon'] % 360
    df_tc['lon'] = (df_tc['lon'] + 180) % 360 - 180


# datetime
df_tc['time'] = pd.to_datetime(dict(
    year=df_tc['year'].astype(int),
    month=df_tc['month'].astype(int),
    day=df_tc['day'].astype(int),
    hour=df_tc['hour'].astype(int)
))

# filter year
df_tc = df_tc[df_tc['year'] == year]

# genesis points
tc_genesis = df_tc.groupby('track_id').first().reset_index()

tc_lons = tc_genesis['lon'].values
tc_lats = tc_genesis['lat'].values


# =========================
# PLOT SETUP
# =========================
plt.figure(figsize=(14,8))
ax = plt.axes(projection=ccrs.PlateCarree())

ax.set_extent([-90,20,0,40], crs=ccrs.PlateCarree())

ax.coastlines(resolution='110m')
ax.add_feature(cfeature.BORDERS, linestyle=':')
ax.add_feature(cfeature.LAND, color="#FFFFFF", alpha=0.6)
ax.add_feature(cfeature.OCEAN, color="#B0D6EF", alpha=0.9)

ax.set_title(f"Jun-Oct {year} AEW → TC Matches with TC Tracks\n IPSL High Resolution", weight='bold')


# =========================
# MATCH AEW → TC
# =========================
dist_threshold = 250  # km
matched_tc_ids = set()

for system in systems:

    lon = ds.AEW_lon_smooth.sel(system=system).to_pandas()
    lat = ds.AEW_lat_smooth.sel(system=system).to_pandas()

    valid = lon.notna() & lat.notna()
    lon = lon[valid]
    lat = lat[valid]

    if len(lon) < 1:
        continue

    lon = (lon + 180) % 360 - 180

    start_lon, start_lat = lon.iloc[0], lat.iloc[0]
    end_lon, end_lat = lon.iloc[-1], lat.iloc[-1]

    if len(tc_lons) > 0:
        dist = haversine(end_lon, end_lat, tc_lons, tc_lats)
        min_idx = np.argmin(dist)

        is_tc = dist[min_idx] <= dist_threshold

        if is_tc:
            matched_tc_ids.add(tc_genesis.iloc[min_idx]['track_id'])
    else:
        is_tc = False

    # AEW track
    ax.plot(lon, lat,
            linewidth=1,
            alpha=0.4,
            color='black',
            transform=ccrs.PlateCarree())

    # start
    ax.plot(start_lon, start_lat,
            marker='o',
            color='green',
            markersize=7,
            transform=ccrs.PlateCarree())

    # end
    ax.plot(end_lon, end_lat,
            marker='x',
            color='red' if is_tc else 'blue',
            markersize=7,
            transform=ccrs.PlateCarree())


# =========================
# TC CATEGORY FUNCTION
# =========================
def categorize_pressure(pressure_hPa):
    if pressure_hPa <= 925:
        return "Category 5"
    elif pressure_hPa <= 945:
        return "Category 4"
    elif pressure_hPa <= 960:
        return "Category 3"
    elif pressure_hPa <= 975:
        return "Category 2"
    elif pressure_hPa <= 990:
        return "Category 1"
    else:
        return "Tropical Storm"


# =========================
# PLOT MATCHED TC TRACKS
# =========================
matched_df = df_tc[df_tc['track_id'].isin(matched_tc_ids)].copy()

matched_df['category'] = matched_df['slp'].apply(lambda x: categorize_pressure(x / 100))


category_colors = {
    "Category 5": "#800026",
    "Category 4": "#BD0026",
    "Category 3": "#FF8C00",
    "Category 2": "#FFD700",
    "Category 1": "#9ACD32",
    "Tropical Storm": "#FFFFFF"
}

category_zorder = {
    "Category 5": 6,
    "Category 4": 5,
    "Category 3": 4,
    "Category 2": 3,
    "Category 1": 2,
    "Tropical Storm": 1
}

category_sizes = {
    "Category 5": 10,
    "Category 4": 9,
    "Category 3": 8,
    "Category 2": 7,
    "Category 1": 6,
    "Tropical Storm": 5
}

for track_id, group in matched_df.groupby("track_id"):

    group = group.sort_values("time")

    ax.plot(group["lon"], group["lat"],
            color='black', linewidth=1.5, alpha=0.6,
            transform=ccrs.PlateCarree())

    for _, row in group.iterrows():
        cat = row["category"]

        ax.plot(row["lon"], row["lat"],
                marker='o',
                markersize=category_sizes[cat],
                markerfacecolor=category_colors[cat],
                markeredgecolor='red',
                markeredgewidth=0.6,
                linestyle='None',
                transform=ccrs.PlateCarree(),
                zorder=category_zorder[cat])


# =========================
# LEGEND
# =========================
legend_elements = [
    Line2D([0],[0], marker='o', color='green', label='AEW Start', markersize=10, linestyle='None'),
    Line2D([0],[0], marker='x', color='blue', label='AEW End (No TC)', markersize=10, linestyle='None'),
    Line2D([0],[0], marker='x', color='red', label='AEW End → TC Genesis', markersize=10, linestyle='None')
]

ax.legend(handles=legend_elements, loc='lower left')

plt.tight_layout()
plt.show()
