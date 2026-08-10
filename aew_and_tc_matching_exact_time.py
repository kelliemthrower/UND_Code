import xarray as xr
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import xarray as xr
import cartopy.feature as cfeature

#•••••••••••••••••••••••••••••••••••••••••••••••••
# SETTINGS
#•••••••••••••••••••••••••••••••••••••••••••••••••
START_YEAR = 1950
END_YEAR = 2014
dist_threshold = 250  # km

#•••••••••••••••••••••••••••••••••••••••••••••••••
# HAVERSINE
#•••••••••••••••••••••••••••••••••••••••••••••••••
def haversine(lon1, lat1, lon2, lat2):
    R = 6371  

    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arcsin(np.sqrt(a))

    return R * c


#•••••••••••••••••••••••••••••••••••••••••••••••••
# LOAD TC DATA
#•••••••••••••••••••••••••••••••••••••••••••••••••
tc_file = "/home/kellie.thrower/senior-project/ipsl_data/ICO-VHR_UZ.csv"
df_tc = pd.read_csv(tc_file)

df_tc.columns = df_tc.columns.str.strip()
df_tc = df_tc.dropna(subset=['year','month','day','hour','lon','lat','track_id'])
df_tc['track_id'] = df_tc['track_id'].astype(str)

df_tc['lon'] = (df_tc['lon'] + 180) % 360 - 180

df_tc['time'] = pd.to_datetime(dict(
    year=df_tc['year'].astype(int),
    month=df_tc['month'].astype(int),
    day=df_tc['day'].astype(int),
    hour=df_tc['hour'].astype(int)
))

df_tc = df_tc[(df_tc['year'] >= START_YEAR) & (df_tc['year'] <= END_YEAR)]

tc_genesis = df_tc.loc[df_tc.groupby('track_id')['time'].idxmin()].reset_index(drop=True)
tc_genesis['time'] = pd.to_datetime(tc_genesis['time'])


#•••••••••••••••••••••••••••••••••••••••••••••••••
# STORAGE
#•••••••••••••••••••••••••••••••••••••••••••••••••
all_records = []


#•••••••••••••••••••••••••••••••••••••••••••••••••
# MAIN LOOP
#•••••••••••••••••••••••••••••••••••••••••••••••••
for year in range(START_YEAR, END_YEAR + 1):

    print(f"Processing {year}...")

    try:
        aew_file = f"/data/kellie.thrower/IPSL_VHR_QTRACK/{year}_JunOct_0.25_deg/AEW_tracks_post_processed_{year}_junOct.nc"
        ds = xr.open_dataset(aew_file)
    except Exception as e:
        print(f"Skipping {year}: {e}")
        continue

    systems = ds.system.values

    tc_year = tc_genesis[tc_genesis['year'] == year].copy()

    tc_lons = tc_year['lon'].values
    tc_lats = tc_year['lat'].values
    tc_times = tc_year['time'].values

    #•••••••••••••••••••••••••••••••••••••••••••••••
    # LOOP AEW SYSTEMS
    #•••••••••••••••••••••••••••••••••••••••••••••••
    for system in systems:

        lon = ds.AEW_lon_smooth.sel(system=system).to_pandas()
        lat = ds.AEW_lat_smooth.sel(system=system).to_pandas()

        time = ds.time.to_pandas()  

        valid = lon.notna() & lat.notna()

        lon = lon[valid]
        lat = lat[valid]
        time = time[valid] 

        if len(lon) < 2:
            continue

        lon = (lon + 180) % 360 - 180

        start_lon, start_lat = lon.iloc[0], lat.iloc[0]
        end_lon, end_lat = lon.iloc[-1], lat.iloc[-1]
        end_time = time.iloc[-1]

        #••••••••••••••••••••••••••••••••••••••••••••
        # MATCHING (exact time)
        #••••••••••••••••••••••••••••••••••••••••••••
        if len(tc_lons) == 0:
            min_dist = np.nan
            is_tc = 0

        else:

            min_dist = np.inf
            is_tc = 0

            # Loop through every AEW point
            for lon_pt, lat_pt, time_pt in zip(lon.values, lat.values, time.values):

                # Find TC genesis occurring at EXACT same time
                same_time = tc_times == np.datetime64(time_pt)

                if not np.any(same_time):
                    continue

                dists = haversine(
                    lon_pt,
                    lat_pt,
                    tc_lons[same_time],
                    tc_lats[same_time]
                )

                local_min = np.min(dists)

                if local_min < min_dist:
                    min_dist = local_min

                if local_min <= dist_threshold:
                    is_tc = 1
                    break

            if np.isinf(min_dist):
                min_dist = np.nan

        #••••••••••••••••••••••••••••••••••••••••••••
        # STORE
        #••••••••••••••••••••••••••••••••••••••••••••
        all_records.append({
            "year": year,
            "system": system,
            "start_lon": start_lon,
            "start_lat": start_lat,
            "end_lon": end_lon,
            "end_lat": end_lat,
            "end_time": end_time,
            "min_tc_dist_km": min_dist,
            "tc_match": is_tc
        })


#•••••••••••••••••••••••••••••••••••••••••••••••••
# Dataset
#•••••••••••••••••••••••••••••••••••••••••••••••••
df = pd.DataFrame(all_records)

features = ["start_lon", "start_lat", "end_lon", "end_lat", "min_tc_dist_km"]
df = df.dropna(subset=features + ["tc_match"])

X = df[features]
y = df["tc_match"]

#•••••••••••••••••••••••••••••••••••••••••••••••••
# OUTPUT
#•••••••••••••••••••••••••••••••••••••••••••••••••

print("\nTotal samples:", len(df))
print("TC match rate:", df["tc_match"].mean() * 100, "%")

YEAR = 1960

#••••••••••••••••••••••••••••••••
# Load AEWs
#••••••••••••••••••••••••••••••••
aew_file = f"/data/kellie.thrower/IPSL_VHR_QTRACK/{YEAR}_JunOct_0.25_deg/AEW_tracks_post_processed_{YEAR}_junOct.nc"
ds = xr.open_dataset(aew_file)

tc_matched = np.zeros(len(tc_year), dtype=bool)

systems = ds.system.values

# TC genesis this year
tc_year = tc_genesis[tc_genesis.year == YEAR]

tc_year = (
    tc_genesis[tc_genesis.year == YEAR]
    .reset_index(drop=True)
)

tc_matched = np.zeros(len(tc_year), dtype=bool)

fig = plt.figure(figsize=(18,15))
ax = plt.axes(projection=ccrs.PlateCarree())

ax.set_extent([-80,20,0,40])

ax.add_feature(cfeature.COASTLINE)
ax.add_feature(cfeature.BORDERS, linewidth=0.4)
ax.add_feature(cfeature.LAND, facecolor="#F6F6F6")
ax.add_feature(cfeature.OCEAN, facecolor="#C3E0E7")
ax.gridlines(draw_labels=True)

#••••••••••••••••••••••••••••••••
# Plot all AEWs
#••••••••••••••••••••••••••••••••
for system in systems:

    lon = ds.AEW_lon_smooth.sel(system=system).to_pandas()
    lat = ds.AEW_lat_smooth.sel(system=system).to_pandas()
    time = ds.time.to_pandas()

    valid = lon.notna() & lat.notna()

    lon = lon[valid]
    lat = lat[valid]
    time = time[valid]

    if len(lon) < 2:
        continue

    lon = (lon + 180) % 360 - 180

    matched = False

    for lon_pt, lat_pt, time_pt in zip(lon.values, lat.values, time.values):

        same_time = tc_year.time.values == np.datetime64(time_pt)

        if not np.any(same_time):
            continue

        inds = np.where(same_time)[0]

        dists = haversine(
            lon_pt,
            lat_pt,
            tc_year.lon.values[inds],
            tc_year.lat.values[inds]
        )

        if np.any(dists <= dist_threshold):
            matched = True

            # Mark the TC(s) as matched
            tc_matched[inds[dists <= dist_threshold]] = True

            break

    color = "red" if matched else "0.7"

    ax.plot(
        lon,
        lat,
        color=color,
        linewidth=1.8 if matched else 0.8,
        transform=ccrs.PlateCarree(),
        zorder=2
    )

#••••••••••••••••••••••••••••••••
# Plot TC genesis
#••••••••••••••••••••••••••••••••

#unmatched TC genesis
ax.scatter(
    tc_year.lon[~tc_matched],
    tc_year.lat[~tc_matched],
    marker="*",
    s=150,
    color="blue",
    edgecolor="k",
    label="Unmatched TC",
    transform=ccrs.PlateCarree(),
    zorder=5
)

# Matched TC genesis
ax.scatter(
    tc_year.lon[tc_matched],
    tc_year.lat[tc_matched],
    marker="*",
    s=150,
    color="red",
    edgecolor="k",
    label="Matched TC",
    transform=ccrs.PlateCarree(),
    zorder=6
)
#••••••••••••••••••••••••••••••••
# 250 km circles
#••••••••••••••••••••••••••••••••
radius_deg = dist_threshold / 111.0

for _, row in tc_year.iterrows():
    circ = plt.Circle(
        (row.lon, row.lat),
        radius_deg,
        fill=False,
        color="blue",
        linewidth=1,
        alpha=0.4,
        transform=ccrs.PlateCarree()
    )
    ax.add_patch(circ)

plt.title(f"{YEAR} AEW to TC Exact-Time Matches", fontsize = 20, weight = 'bold')
plt.legend()
plt.show()
