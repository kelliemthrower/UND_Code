import os
import shutil
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import imageio.v2 as imageio
from matplotlib.colors import LinearSegmentedColormap

#••••••••••••••••••••••••••••••••••••••••••
# Parameters & Settings
#••••••••••••••••••••••••••••••••••••••••••
year = 2014
#distance to matched tc
dist_threshold = 250.0
#number of days it follows for before disappearing
trail_days = 3.0         
frame_dir = f"_temp_tc_anim_{year}"
output_gif = f"AEW_TC_matches_{year}_speed_colormap.gif"

#•••••••••••••••••••••••••••••••••••••••••••••••••
# custom colormap
#•••••••••••••••••••••••••••••••••••••••••••••••••

# Define your list of colors (Hex codes, named colors, or RGB tuples)
colors = ["#3A0658", "#8026c5", "#0E0ED3","#1DA6EA", "#0d7d32", "#0FE83E","#C5B719", "#f2d21b", "#DE710C","#ECAC52", "#9f0606", "#EC7168"] 

# Create the continuous colormap
gay = LinearSegmentedColormap.from_list("my_gradient", colors)

#•••••••••••••••••••••••••••••••••••••••••••••••••
# speed for colormap
#•••••••••••••••••••••••••••••••••••••••••••••••••

# Speed colormap limits (in m/s)
vmin_speed = 0.0
vmax_speed = 25.0
CMAP_NAME = gay


def haversine(lon1, lat1, lon2, lat2):
    #Calculate great-circle distance between coordinates in km.
    R = 6371.0  # Earth radius in km
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)

    a = (np.sin(delta_phi / 2.0) ** 2 +
         np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


# Fallback placeholder if tc_genesis is not pre-loaded
if 'tc_genesis' not in locals():
    tc_genesis = pd.DataFrame(columns=['year', 'time', 'lon', 'lat'])

#••••••••••••••••••••••••••••••••••••••••••
# load data, compute speed
#••••••••••••••••••••••••••••••••••••••••••
aew_file = (f"/data/kellie.thrower/IPSL_VHR_QTRACK/{year}_JunOct_0.25_deg/AEW_tracks_post_processed_{year}_junOct.nc")

if not os.path.exists(aew_file):
    raise FileNotFoundError(f"File not found: {aew_file}")

ds = xr.open_dataset(aew_file)
tc_year = tc_genesis[tc_genesis.year == year].copy().reset_index(drop=True)
tc_matched = np.zeros(len(tc_year), dtype=bool)

systems = ds.system.values
system_data = {}

for system in systems:
    lon = ds.AEW_lon_smooth.sel(system=system).to_pandas()
    lat = ds.AEW_lat_smooth.sel(system=system).to_pandas()
    time = ds.time.to_pandas()

    valid = lon.notna() & lat.notna()
    lon, lat, time = lon[valid], lat[valid], time[valid]

    if len(lon) < 2:
        continue

    lon = (lon + 180) % 360 - 180
    time = pd.to_datetime(time)

    # Calculate Speed (m/s) between points
    dists_km = haversine(lon.values[:-1], lat.values[:-1], lon.values[1:], lat.values[1:])
    dt_seconds = (time.diff().dt.total_seconds()).values[1:]
    
    # Avoid division by zero if timestamps are identical
    speed_ms = np.zeros(len(lon))
    valid_dt = dt_seconds > 0
    speed_ms[:-1][valid_dt] = (dists_km[valid_dt] * 1000.0) / dt_seconds[valid_dt]
    speed_ms[-1] = speed_ms[-2] if len(speed_ms) > 1 else 0.0

    matched = False

    # Exact-time matching against TC genesis points
    if len(tc_year) > 0:
        for lon_pt, lat_pt, time_pt in zip(lon.values, lat.values, time.values):
            same_time = tc_year.time.values == np.datetime64(time_pt)
            if not np.any(same_time):
                continue

            inds = np.where(same_time)[0]
            dists = haversine(
                lon_pt, lat_pt,
                tc_year.lon.values[inds],
                tc_year.lat.values[inds]
            )

            close_mask = dists <= dist_threshold
            if np.any(close_mask):
                matched = True
                tc_matched[inds[close_mask]] = True
                break

    system_data[system] = {
        'lon': lon.values,
        'lat': lat.values,
        'time': time,
        'speed': speed_ms,
        'matched': matched
    }

#••••••••••••••••••••••••••••••••••••••••••
# time step loop and frame generation
#••••••••••••••••••••••••••••••••••••••••••
if os.path.exists(frame_dir):
    shutil.rmtree(frame_dir)
os.makedirs(frame_dir)

unique_times = pd.to_datetime(ds.time.values)
unique_times = sorted(unique_times[~np.isnan(unique_times)])

fig = plt.figure(figsize=(12, 8))
frames = []

trail_window = pd.Timedelta(days=trail_days)
norm = mcolors.Normalize(vmin=vmin_speed, vmax=vmax_speed)
cmap = plt.get_cmap(CMAP_NAME)

print(f"Generating dynamic speed-colored frames for {year}...")

for idx, current_time in enumerate(unique_times):
    fig.clf()
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent([-80, 20, 0, 40])

    # Add Map Features
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4)
    ax.add_feature(cfeature.LAND, facecolor="#F6F6F6")
    ax.add_feature(cfeature.OCEAN, facecolor="#C3E0E7")
    ax.gridlines(draw_labels=True)

    trail_start_time = current_time - trail_window

    # plot Active Waves using Speed Colormap 
    for system, data in system_data.items():
        time_mask = (data['time'] <= current_time) & (data['time'] >= trail_start_time)

        if not np.any(time_mask):
            continue

        lons = data['lon'][time_mask]
        lats = data['lat'][time_mask]
        speeds = data['speed'][time_mask]

        if len(lons) < 2:
            continue

        # Format line segments for LineCollection
        points = np.array([lons, lats]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        lc = LineCollection(
            segments,
            cmap=cmap,
            norm=norm,
            transform=ccrs.PlateCarree(),
            zorder=3
        )
        lc.set_array(speeds[:-1])  # Color segments by speed
        lc.set_linewidth(2.0 if data['matched'] else 1.2)
        ax.add_collection(lc)

    
    # plot TCs formed on or before current_time
    if len(tc_year) > 0:
        active_tcs = pd.to_datetime(tc_year.time.values) <= current_time

        unmatched_mask = active_tcs & (~tc_matched)
        matched_mask = active_tcs & tc_matched

        if np.any(unmatched_mask):
            ax.scatter(
                tc_year.lon[unmatched_mask], tc_year.lat[unmatched_mask],
                marker="*", s=160, color="blue", edgecolor="k",
                label="Unmatched TC", transform=ccrs.PlateCarree(), zorder=5
            )

        if np.any(matched_mask):
            ax.scatter(
                tc_year.lon[matched_mask], tc_year.lat[matched_mask],
                marker="*", s=160, color="red", edgecolor="k",
                label="Matched TC", transform=ccrs.PlateCarree(), zorder=6
            )

        # Draw 250 km matching radius circles
        radius_deg = dist_threshold / 111.0
        for _, row in tc_year[active_tcs].iterrows():
            circ = plt.Circle(
                (row.lon, row.lat), radius_deg,
                fill=False, color="blue", linewidth=1, alpha=0.4,
                transform=ccrs.PlateCarree()
            )
            ax.add_patch(circ)

    # Add Colorbar for Wave Speed
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", pad=0.06, shrink=0.6)
    cbar.set_label("AEW Propagation Speed (m/s)")

    # title & legend
    time_str = current_time.strftime("%Y-%m-%d %H:%M")
    plt.title(f"{year} Dynamic AEW Tracks Colored by Speed | Time: {time_str}")
    ax.legend(loc="lower left")

    # save frame
    frame_path = os.path.join(frame_dir, f"frame_{idx:04d}.png")
    plt.savefig(frame_path, dpi=120, bbox_inches="tight")
    frames.append(frame_path)

plt.close(fig)
ds.close()

#••••••••••••••••••••••••••••••••••••••••••
# build gif with imageio and save
#••••••••••••••••••••••••••••••••••••••••••
if frames:
    print(f"Building GIF ({len(frames)} frames)...")
    with imageio.get_writer(output_gif, mode="I", duration=0.1, loop=0) as writer:
        for frame in frames:
            writer.append_data(imageio.imread(frame))

print("Cleaning up temporary directory...")
shutil.rmtree(frame_dir)

print(f"Saved speed-colored animation to {output_gif}")
