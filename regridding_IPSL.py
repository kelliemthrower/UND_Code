import gc
import math
import os
import pickle
from pathlib import Path
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import dask
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import pandas as pd
import qtrack
import qtrack.tracking as _qt
from qtrack.curvvort import compute_curvvort
from qtrack.tracking import run_postprocessing, run_tracking
import xarray as xr


#•••••••••••••••••••••••••••••••••••••••••••••••
# CONFIGURATION
#•••••••••••••••••••••••••••••••••••••••••••••••

YEARS = list(range(1950, 2015))


START_MONTH = 6
END_MONTH = 10

cut_lev_val = 70000

MAX_JOBS = 32


ua_file = (
    "/data/jacob.carstens/GCMs/IPSL-CM6A-ATM-ICO-HR/"
    "highresSST-present/ua/"
    "ua_6hrPlevPt_IPSL-CM6A-ATM-ICO-HR_highresSST-present_*.nc"
)

va_file = (
    "/data/jacob.carstens/GCMs/IPSL-CM6A-ATM-ICO-HR/"
    "highresSST-present/va/"
    "va_6hrPlevPt_IPSL-CM6A-ATM-ICO-HR_highresSST-present_*.nc"
)


BASE_OUTDIR = Path(
    "/data/kellie.thrower/IPSL_HR_QTRACK"
)



#•••••••••••••••••••••••••••••••••••••••••••••••
# RADIAN PATCH
#•••••••••••••••••••••••••••••••••••••••••••••••

if not hasattr(math, "_true_radians"):

    math._true_radians = math.radians



def _super_safe_radians(x):

    if type(x) in (float, int):

        return math._true_radians(x)

    if isinstance(x, np.ndarray):

        return math._true_radians(
            float(x.item() if x.size == 1 else x.flat[0])
        )

    if hasattr(x, "item"):

        return math._true_radians(
            float(x.item())
        )

    return math._true_radians(float(x))



math.radians = _super_safe_radians
_qt.radians = _super_safe_radians

if "radians" in _qt.__dict__:

    _qt.__dict__["radians"] = _super_safe_radians



print("✔ radians patch applied")



#•••••••••••••••••••••••••••••••••••••••••••••••
# RUN YEARS
#•••••••••••••••••••••••••••••••••••••••••••••••

results_summary = {}



for YEAR in YEARS:


    print("\n" + "="*60)

    print(
        f" Processing YEAR = {YEAR}"
    )

    print("="*60)



    # output directory

    outdir = (
        BASE_OUTDIR /
        f"{YEAR}_JunOct_0.25_deg"
    )


    outdir.mkdir(
        exist_ok=True,
        parents=True
    )



    # output files

    clean_file = (
        outdir /
        f"qtrack_input_{YEAR}_junOct.nc"
    )


    prepped_file = (
        outdir /
        f"adjusted_data_{YEAR}_junOct.nc"
    )


    curv_file_out = (
        outdir /
        f"curv_vort_ipsl_{YEAR}_junOct.nc"
    )


    AEW_raw_save_file = (
        outdir /
        f"AEW_tracks_raw_{YEAR}_junOct.nc"
    )


    AEW_final_nc_file = (
        outdir /
        f"AEW_tracks_post_processed_{YEAR}_junOct.nc"
    )


    AEW_final_obj_file = (
        outdir /
        f"AEW_tracks_post_processed_{YEAR}_junOct.pkl"
    )




    #••••••••••••••••••••••••••••••••••••••••••••
    # SKIP EXISTING YEARS
    #••••••••••••••••••••••••••••••••••••••••••••


    if (
        AEW_final_nc_file.exists()
        and
        AEW_final_obj_file.exists()
    ):


        print(
            f"[{YEAR}] ✔ Already complete. Skipping."
        )


        results_summary[YEAR] = (
            "SKIPPED"
        )

        continue




    try:


        #••••••••••••••••••••••••••••••••••••••••••••
        # STEP 1 DATA
        #••••••••••••••••••••••••••••••••••••••••••••


        print(
            f"[{YEAR}] Opening datasets..."
        )


        ds_ua = xr.open_mfdataset(
            ua_file,
            engine="netcdf4",
            chunks={"time":4},
            combine="by_coords"
        )


        ds_va = xr.open_mfdataset(
            va_file,
            engine="netcdf4",
            chunks={"time":4},
            combine="by_coords"
        )



        start = pd.Timestamp(
            YEAR,
            START_MONTH,
            1
        )


        end = pd.Timestamp(
            YEAR,
            END_MONTH,
            31,
            18
        )



        ds_ua = ds_ua.sel(
            time=slice(start,end)
        )


        ds_va = ds_va.sel(
            time=slice(start,end)
        )



        if (
            ds_ua.time.size == 0
            or
            ds_va.time.size == 0
        ):

            raise ValueError(
                "No data in season"
            )



        #••••••••••••••••••••••••••••••••••••••••••••
        # STEP 2 MERGE
        #••••••••••••••••••••••••••••••••••••••••••••


        ds_months = xr.merge(
            [
                ds_ua.rename({"ua":"u"}),
                ds_va.rename({"va":"v"})
            ],
            compat="override"
        )



        if "plev" in ds_months.dims:

            ds_months = ds_months.rename(
                {"plev":"level"}
            )



        lat_name = (
            "lat"
            if "lat" in ds_months.dims
            else "latitude"
        )


        lon_name = (
            "lon"
            if "lon" in ds_months.dims
            else "longitude"
        )



        if ds_months[lon_name].max() > 180:


            ds_months = ds_months.assign_coords(

                {
                    lon_name:
                    (
                        (ds_months[lon_name]+180)
                        %360
                    )-180
                }

            )


            ds_months = ds_months.sortby(
                lon_name
            )



        # crop

        ds_months = ds_months.sel(

            {
                lat_name:
                slice(-10,50),

                lon_name:
                slice(-100,40)
            }

        )



        #••••••••••••••••••••••••••••••••••••••••••••
        # STEP 3 REGRID
        #••••••••••••••••••••••••••••••••••••••••••••


        print(
            f"[{YEAR}] Regridding..."
        )


        new_lat = np.arange(

            float(ds_months[lat_name].min()),

            float(ds_months[lat_name].max())+0.5,

            0.5

        )


        new_lon = np.arange(

            float(ds_months[lon_name].min()),

            float(ds_months[lon_name].max())+0.5,

            0.5

        )



        ds_months = ds_months.interp(

            {
                lat_name:new_lat,
                lon_name:new_lon
            }

        )



        ds_months = ds_months.compute()



        # save

        ds_months.to_netcdf(
            clean_file
        )


        ds_months.close()

        gc.collect()




        #••••••••••••••••••••••••••••••••••••••••••••
        # STEP 4 QTRACK
        #••••••••••••••••••••••••••••••••••••••••••••


        print(
            f"[{YEAR}] QTRACK prep"
        )


        qtrack.prep_data(

            data_in=str(clean_file),

            data_out=str(prepped_file),

            cut_lev_val=cut_lev_val

        )




        print(
            f"[{YEAR}] Curvature vorticity"
        )


        compute_curvvort(

            str(prepped_file),

            str(curv_file_out),

            njobs_in=MAX_JOBS

        )




        print(
            f"[{YEAR}] Tracking"
        )


        run_tracking(

            input_file=str(curv_file_out),

            save_file=str(AEW_raw_save_file),

            initiation_bounds=(5,30),

            lat_avg_bounds=(5,20),

            left_right_bounds=(-100,40),

            spatial_res=0.5,

            temporal_res=6.0

        )




        print(
            f"[YEAR] Postprocessing"
        )


        run_postprocessing(

            input_file=str(AEW_raw_save_file),

            curv_data_file=str(curv_file_out),

            save_obj_file=str(AEW_final_obj_file),

            save_nc_file=str(AEW_final_nc_file),

            object_data_save=True,

            netcdf_data_save=True,

            hovmoller_save=False

        )



        print(
            f"[{YEAR}] ✔ Finished"
        )


        results_summary[YEAR]="SUCCESS"



    except Exception as exc:


        print(
            f"[{YEAR}] ✘ FAILED: {exc}"
        )


        results_summary[YEAR]=(
            f"FAILED {exc}"
        )



    finally:

        gc.collect()
