import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
import metpy.calc as mpcalc
from metpy.units import units

#••••••••••••••••••••••••••••••••••
# SETTINGS
#••••••••••••••••••••••••••••••••••

year = 2012
dist_threshold = 250
model = 'VHR'
resolution = '0.25'
base = Path(f"/data/kellie.thrower/IPSL_{model}_QTRACK/{year}_JunOct_{resolution}_deg")
outdir = base / "AEW_TC_combined_files"
outdir.mkdir(exist_ok=True)

#••••••••••••••••••••••••••••••••••
# haversine distance
#••••••••••••••••••••••••••••••••••

def haversine(lon1, lat1, lon2, lat2):
    R = 6371
    lon1, lat1, lon2, lat2 = map(np.radians,[   
            lon1,
            lat1,
            lon2,
            lat2])

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = (np.sin(dlat/2)**2
        +
        np.cos(lat1)
        *
        np.cos(lat2)
        *
        np.sin(dlon/2)**2)

    return (R * 2 * np.arcsin(np.sqrt(a)))

#••••••••••••••••••••••••••••••••••
# load in aew data from server
#••••••••••••••••••••••••••••••••••

#track data
track = xr.open_dataset(base / f"AEW_tracks_post_processed_{year}_junOct.nc")

# wind dataset
wind = xr.open_dataset(base / f"adjusted_data_{year}_junOct.nc")

# existing AEW curvature vorticity
curv = xr.open_dataset(base / f"curv_vort_ipsl_{year}_junOct.nc")

#print successful loading message!
print("Loaded AEW datasets")

#••••••••••••••••••••••••••••••••••
# load in the tc track data
#••••••••••••••••••••••••••••••••••

#track file
tc_file = ("/home/kellie.thrower/senior-project/ipsl_data/ICO-VHR_UZ.csv")

#read the tc file
df_tc = pd.read_csv(tc_file)

#strip leading spaces found in the csv file
df_tc.columns = (df_tc.columns.str.strip())

#drop any NaNs
df_tc = df_tc.dropna(
    subset=[
        "year",
        "month",
        "day",
        "hour",
        "lon",
        "lat",
        "track_id"
    ]
)

#change the datatype of track_id to a string
df_tc["track_id"] = (df_tc["track_id"].astype(str))

#••••••••••••••••••••••••••••••••••
#convert longitude
#••••••••••••••••••••••••••••••••••

#reset lat lon scale
df_tc["lon"] = ((df_tc["lon"] + 180) % 360) - 180

#make datetime from the weird way the ipsl does it
df_tc["time"] = pd.to_datetime(
    {
        "year":
        df_tc.year.astype(int),

        "month":
        df_tc.month.astype(int),

        "day":
        df_tc.day.astype(int),

        "hour":
        df_tc.hour.astype(int)
    }
)

# select year
df_tc = df_tc[df_tc.year == year]

#print message telling that the tc points are loaded in!
print("TC points loaded:",len(df_tc))

#••••••••••••••••••••••••••••••••••
# the tc genesis point
#••••••••••••••••••••••••••••••••••

tc_genesis = (df_tc.sort_values("time").groupby("track_id").first().reset_index())

#••••••••••••••••••••••••••••••••••
# match the aew to the tc!
#••••••••••••••••••••••••••••••••••

matches = []

used_tc = set()

for system in track.system.values:

    lon = (track.AEW_lon.sel(system=system).values)
    lat = (track.AEW_lat.sel(system=system).values)
    valid = (np.isfinite(lon)&np.isfinite(lat))

    lon = lon[valid]
    lat = lat[valid]

    if len(lon) < 2:
        continue

    # model longitude convention
    lon = ((lon + 180)% 360) - 180

    # compare last AEW point to TC genesis
    dist = haversine(lon[-1], lat[-1], tc_genesis.lon.values, tc_genesis.lat.values)

    #returns the position of the minimum distance in an array
    idx = np.argmin(dist)

    if dist[idx] <= dist_threshold:
        tc_id = (tc_genesis.iloc[idx].track_id)

        if tc_id in used_tc:
            continue

        used_tc.add(tc_id)
        matches.append(
            {"system":int(system), "tc_id":tc_id})

print("Matched developing waves:", len(matches))

#••••••••••••••••••••••••••••••••••
# MODEL GRID
#••••••••••••••••••••••••••••••••••

lat_grid = wind.latitude.values
lon_grid = wind.longitude.values

dlat = abs(lat_grid[1]-lat_grid[0])
dlon = abs(lon_grid[1] - lon_grid[0])

ny = int(round(15 / dlat))
nx = int(round(15 / dlon))

print("Grid box:", 2 * ny + 1, "x", 2 * nx + 1)

#••••••••••••••••••••••••••••••••••
# loop through the matches!
#••••••••••••••••••••••••••••••••••

for m in matches:

    system = m["system"]
    tc_id = m["tc_id"]

    print("\nProcessing:", system, "->", tc_id)

    # storage for variables
    u_list = []
    v_list = []
    cv_list = []
    time_list = []
    ae_lon = []
    ae_lat = []
    strength = []

    #••••••••••••••••••••••••••••••••••
    # aew extraction
    #••••••••••••••••••••••••••••••••••
    for ti in range(track.time.size):

        lo = float(track.AEW_lon[system, ti])
        la = float(track.AEW_lat[system, ti])

        if np.isnan(lo) or np.isnan(la): continue

        # nearest model grid point
        iy = np.argmin(abs(lat_grid - la))
        ix = np.argmin(abs(lon_grid - lo))

        # require complete box
        if iy-ny < 0 or iy+ny >= len(lat_grid) or ix-nx < 0 or ix+nx >= len(lon_grid): continue

        u = wind.u.isel(time=ti, latitude=slice(iy-ny, iy+ny+1), longitude=slice(ix-nx, ix+nx+1)).values
        v = wind.v.isel(time=ti, latitude=slice(iy-ny, iy+ny+1), longitude=slice(ix-nx, ix+nx+1)).values
        cv = curv.curv_vort.isel(time=ti, latitude=slice(iy-ny, iy+ny+1), longitude=slice(ix-nx, ix+nx+1)).values

        u_list.append(u)
        v_list.append(v)
        cv_list.append(cv)
        time_list.append(track.time.values[ti])
        ae_lon.append(lo)
        ae_lat.append(la)
        strength.append(float(track.AEW_strength[system, ti]))

    print("AEW points:", len(u_list))

    #••••••••••••••••••••••••••••••••••
    # tc extraction and vorticity calc
    #••••••••••••••••••••••••••••••••••

    tc = df_tc[df_tc.track_id == tc_id].sort_values("time")

    tc_u = []
    tc_v = []
    tc_cv = []
    tc_times = []
    tc_lon_saved = []
    tc_lat_saved = []

    for _, row in tc.iterrows():

        # longitude conversion
        lo = ((row.lon + 180) % 360) - 180
        la = row.lat
        t = row.time

        # check model domain
        if (
            lo < lon_grid.min()
            or lo > lon_grid.max()
            or la < lat_grid.min()
            or la > lat_grid.max()
        ):
            continue

        iy = np.argmin(abs(lat_grid - la))
        ix = np.argmin(abs(lon_grid - lo))

        if (
            iy-ny < 0
            or iy+ny >= len(lat_grid)
            or ix-nx < 0
            or ix+nx >= len(lon_grid)
        ):
            continue

        wind_t = wind.sel(time=t, method="nearest")

        u = wind_t.u.isel(latitude=slice(iy-ny, iy+ny+1), longitude=slice(ix-nx, ix+nx+1)).values
        v = wind_t.v.isel(latitude=slice(iy-ny, iy+ny+1), longitude=slice(ix-nx, ix+nx+1)).values

        if u.shape != (2*ny+1, 2*nx+1):
            continue

        #••••••••••••••••••••••••••••••••••
        # calculate vorticity
        #••••••••••••••••••••••••••••••••••

        lon_box = lon_grid[ix-nx:ix+nx+1]
        lat_box = lat_grid[iy-ny:iy+ny+1]
        lon2d, lat2d = np.meshgrid(lon_box, lat_box)
        dx, dy = mpcalc.lat_lon_grid_deltas(lon2d, lat2d)
        vort = mpcalc.vorticity(u * units("m/s"), v * units("m/s"), dx=dx, dy=dy)

        tc_u.append(u)
        tc_v.append(v)
        tc_cv.append(vort.magnitude * 1e5)
        tc_times.append(t)
        tc_lon_saved.append(lo)
        tc_lat_saved.append(la)

    print("TC points:", len(tc_u))

    #••••••••••••••••••••••••••••••••••
    # skip if no tc data
    #••••••••••••••••••••••••••••••••••

    if len(tc_u) == 0:
        print("Skipping: no TC extraction")
        continue

    #••••••••••••••••••••••••••••••••••
    # combine the tc and aew, force time to be in same format
    #••••••••••••••••••••••••••••••••••

    aew_times_clean = pd.to_datetime(np.array(time_list)).values.astype("datetime64[ns]")
    tc_times_clean = pd.to_datetime(np.array(tc_times)).values.astype("datetime64[ns]")

    all_times = np.concatenate([aew_times_clean, tc_times_clean])
    phase = ["AEW"] * len(time_list) + ["TC"] * len(tc_u)

    combined = xr.Dataset(
        {
            "u700": (("time", "y", "x"), np.concatenate([np.stack(u_list), np.stack(tc_u)])),
            "v700": (("time", "y", "x"), np.concatenate([np.stack(v_list), np.stack(tc_v)])),
            "curv_vort": (("time", "y", "x"), np.concatenate([np.stack(cv_list), np.stack(tc_cv)])),
            "AEW_strength": ("time", strength + [np.nan] * len(tc_u)),
            "phase": ("time", phase),
            "center_lon": ("time", ae_lon + tc_lon_saved),
            "center_lat": ("time", ae_lat + tc_lat_saved),
        },
        coords={
            "time": all_times,
            "x": np.arange(-nx, nx+1) * dlon,
            "y": np.arange(-ny, ny+1) * dlat,
        },
    )

    #••••••••••••••••••••••••••••••••••
    # save the file
    #••••••••••••••••••••••••••••••••••

    outfile = outdir / f"AEW_{system:03d}_TC_{tc_id}.nc"
    combined.to_netcdf(outfile)

    print("Saved:", outfile)

print("\nfinished.")
