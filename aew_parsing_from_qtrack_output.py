import numpy as np
import xarray as xr
from pathlib import Path


#•••••••••••••••••••••••••••••••••••••••••••••••••
# SETTINGS
#•••••••••••••••••••••••••••••••••••••••••••••••••

MODEL = 'VHR'
RESOLUTION = '0.25'
YEARS = range(1950, 2015)
half_lat = 15.0
half_lon = 15.0

#•••••••••••••••••••••••••••••••••••••••••••••••••
# LOOP THROUGH YEARS
#•••••••••••••••••••••••••••••••••••••••••••••••••

for YEAR in YEARS:

    print("\n==============================")
    print(f"Processing {YEAR}")
    print("==============================")

    BASE = Path(
        f"/data/kellie.thrower/IPSL_{MODEL}_QTRACK/"
        f"{YEAR}_JunOct_{RESOLUTION}_deg"
    )

    track_file = BASE / f"AEW_tracks_post_processed_{YEAR}_junOct.nc"
    wind_file = BASE / f"adjusted_data_{YEAR}_junOct.nc"
    curv_file = BASE / f"curv_vort_ipsl_{YEAR}_junOct.nc"

    # check files exist
    if not track_file.exists() or not wind_file.exists() or not curv_file.exists():
        print(f"Missing files for {YEAR}, skipping")
        continue

    track = xr.open_dataset(track_file)
    wind = xr.open_dataset(wind_file)
    curv = xr.open_dataset(curv_file)

    outdir = BASE / "AEW_wave_files"
    outdir.mkdir(exist_ok=True)


    #•••••••••••••••••••••••••••••••••••••••••••••••
    # GRID INFORMATION
    #•••••••••••••••••••••••••••••••••••••••••••••••

    lat = wind.latitude.values
    lon = wind.longitude.values

    dlat = abs(lat[1] - lat[0])
    dlon = abs(lon[1] - lon[0])

    ny = int(round(half_lat / dlat))
    nx = int(round(half_lon / dlon))


    #•••••••••••••••••••••••••••••••••••••••••••••••
    # LOOP THROUGH AEW SYSTEMS
    #•••••••••••••••••••••••••••••••••••••••••••••••

    for system in range(track.sizes["system"]):

        u_list = []
        v_list = []
        c_list = []

        t_list = []
        clon = []
        clat = []
        strength = []


        for ti in range(track.sizes["time"]):

            lo = float(track.AEW_lon[system, ti])
            la = float(track.AEW_lat[system, ti])


            if np.isnan(lo) or np.isnan(la):
                continue


            # nearest grid point
            iy = np.argmin(np.abs(lat - la))
            ix = np.argmin(np.abs(lon - lo))


            # avoid boundaries
            if iy-ny < 0 or iy+ny >= len(lat):
                continue

            if ix-nx < 0 or ix+nx >= len(lon):
                continue


            # extract 30x30 degree box
            u = wind.u.isel(
                time=ti,
                latitude=slice(iy-ny, iy+ny+1),
                longitude=slice(ix-nx, ix+nx+1)
            ).values


            v = wind.v.isel(
                time=ti,
                latitude=slice(iy-ny, iy+ny+1),
                longitude=slice(ix-nx, ix+nx+1)
            ).values


            cv = curv.curv_vort.isel(
                time=ti,
                latitude=slice(iy-ny, iy+ny+1),
                longitude=slice(ix-nx, ix+nx+1)
            ).values


            u_list.append(u)
            v_list.append(v)
            c_list.append(cv)

            t_list.append(track.time.values[ti])
            clon.append(lo)
            clat.append(la)

            strength.append(
                float(track.AEW_strength[system, ti])
            )


        if len(u_list) == 0:
            print(f"Skipping wave {system+1}")
            continue


        u = np.stack(u_list)
        v = np.stack(v_list)
        cv = np.stack(c_list)


        #••••••••••••••••••••••••••••••••••••••••••••
        # SAVE INDIVIDUAL AEW FILE
        #••••••••••••••••••••••••••••••••••••••••••••

        ds = xr.Dataset(
            {
                "u700": (
                    ("time", "y", "x"),
                    u
                ),

                "v700": (
                    ("time", "y", "x"),
                    v
                ),

                "wind_speed": (
                    ("time", "y", "x"),
                    np.sqrt(u*u + v*v)
                ),

                "curv_vort": (
                    ("time", "y", "x"),
                    cv
                ),

                "AEW_strength": (
                    "time",
                    strength
                ),

                "center_lon": (
                    "time",
                    clon
                ),

                "center_lat": (
                    "time",
                    clat
                ),
            },

            coords={
                "time": t_list,

                "x": (
                    "x",
                    np.arange(-nx, nx+1) * dlon
                ),

                "y": (
                    "y",
                    np.arange(-ny, ny+1) * dlat
                )
            }
        )


        outfile = outdir / f"wave_{system+1:03d}.nc"

        ds.to_netcdf(outfile)

        print(f"Saved {YEAR} wave {system+1}")


    # close files
    track.close()
    wind.close()
    curv.close()


print("\nAll years complete.")
