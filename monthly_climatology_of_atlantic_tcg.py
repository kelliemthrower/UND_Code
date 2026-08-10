# libraries
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
import numpy as np
from netCDF4 import Dataset
import glob
import numpy.ma as ma


#••••••••••••••••••••••••••••
# FILES
#••••••••••••••••••••••••••••

model_files = {
    "VHR": "/home/kellie.thrower/senior-project/ipsl_data/ICO-VHR_UZ.csv",
    "HR":  "/home/kellie.thrower/senior-project/ipsl_data/ICO-HR_UZ.csv",
    "MR":  "/home/kellie.thrower/senior-project/ipsl_data/ICO-MR_UZ.csv",
    "LR":  "/home/kellie.thrower/senior-project/ipsl_data/ICO-LR_UZ.csv"}

obs_files = glob.glob(
    "/data/jacob.carstens/BestTrack/IBTrACS/NC/IBTrACS.ALL.v04r01.nc")

labels = [
    "LR",
    "MR",
    "HR",
    "VHR",
    "OBS"]

colors = {
    "LR": "#d0e8ec",
    "MR": "#67db6f",
    "HR": "#F1DA10",
    "VHR": "#D88F12",
    "OBS": "#DE0E0E"}

#••••••••••••••••••••••••••••
# DOMAIN
#••••••••••••••••••••••••••••

lon_min, lon_max = -100, 0
lat_min, lat_max = 0, 50

# Stepwise excluded boxes
lat_bins = [
    5,
    10,
    15,
    20,
    25,
    30]

boxes_per_row = [
    3,
    3,
    1,
    0,
    0,
    0]

#••••••••••••••••••••••••••••
# MASK FUNCTION
#••••••••••••••••••••••••••••
def stepwise_atlantic_mask(lat, lon):

    lat = np.asarray(lat)
    lon = np.asarray(lon)

    atl = (
        (lat >= lat_min) &
        (lat <= lat_max) &
        (lon >= lon_min) &
        (lon <= lon_max)
    )

    excluded = np.zeros_like(
        lat,
        dtype=bool
    )

    for i, lat0 in enumerate(lat_bins):

        for b in range(boxes_per_row[i]):

            lon0 = -100 + b*5


            excluded |= (
                (lat >= lat0) &
                (lat < lat0+5) &
                (lon >= lon0) &
                (lon < lon0+5)
            )

    atl = atl & ~excluded
    return atl

#••••••••••••••••••••••••••••
# climatology function
#••••••••••••••••••••••••••••

def compute_monthly_genesis_stats(years, months, start_year=1980, end_year=2014):

    years = np.asarray(years).astype(int)
    months = np.asarray(months).astype(int)

    all_years = np.arange(
        start_year,
        end_year + 1
    )

    # store monthly counts for every year
    monthly_counts = {
        m: []
        for m in range(1,13)
    }

    for y in all_years:

        for m in range(1,13):

            count = np.sum(
                (years == y) &
                (months == m)
            )

            monthly_counts[m].append(count)



    mean = {}
    std = {}


    for m in range(1,13):

        vals = np.array(
            monthly_counts[m]
        )


        mean[m] = np.mean(vals)


        # standard error including zero years
        std[m] = (
            np.std(vals, ddof=1)
            /
            np.sqrt(len(vals))
        )


    return mean,std

# storage

climo_mean = {}
climo_std = {}

map_lats = {}
map_lons = {}

#••••••••••••••••••••••••••••
# MODEL PROCESSING
#••••••••••••••••••••••••••••

for label, fname in model_files.items():

    df = pd.read_csv(fname)

    df.columns = df.columns.str.strip()


    year_col = [
        c for c in df.columns
        if "year" in c.lower()
    ][0]


    month_col = [
        c for c in df.columns
        if "month" in c.lower()
    ][0]


    lat_col = [
        c for c in df.columns
        if c.lower()=="lat"
    ][0]


    lon_col = [
        c for c in df.columns
        if c.lower()=="lon"
    ][0]


    track_col = [
        c for c in df.columns
        if "track" in c.lower()
    ][0]



    if df[lon_col].max() > 180:

        df[lon_col] = (
            (df[lon_col]+180)%360
            -180
        )


    df = df[
        (df[year_col]>=1980) &
        (df[year_col]<=2014)
    ]



    sort_cols = [
        track_col,
        year_col,
        month_col
    ]


    for c in ["day","hour"]:

        if c in df.columns:
            sort_cols.append(c)



    df_gen = (
        df.sort_values(sort_cols)
          .groupby(track_col,sort=False)
          .first()
          .reset_index()
    )



    atl_mask = stepwise_atlantic_mask(
        df_gen[lat_col],
        df_gen[lon_col]
    )


    df_gen = df_gen[atl_mask]


    map_lats[label] = df_gen[lat_col].values
    map_lons[label] = df_gen[lon_col].values



    mean,std = compute_monthly_genesis_stats(
        df_gen[year_col].astype(int),
        df_gen[month_col].astype(int)
    )


    climo_mean[label] = mean
    climo_std[label] = std





#••••••••••••••••••••••••••••
# IBTRACS PROCESSING
#••••••••••••••••••••••••••••

obs_years = []
obs_months = []
obs_lats = []
obs_lons = []


for fpath in obs_files:


    ds = Dataset(fpath)


    lats = ma.filled(
        ds.variables["lat"][:],
        np.nan
    )


    lons = ma.filled(
        ds.variables["lon"][:],
        np.nan
    )


    iso = ds.variables["iso_time"][:]


    for s in range(lats.shape[0]):


        valid = np.where(
            ~np.isnan(lats[s])
        )[0]


        if len(valid)==0:
            continue


        i0 = valid[0]


        tstr = b"".join(
            c if isinstance(c,bytes)
            else bytes([c])
            for c in iso[s,i0]
        ).decode(
            "utf-8",
            errors="ignore"
        )


        if len(tstr)<7:
            continue


        year = int(tstr[:4])
        month = int(tstr[5:7])


        if (
            year < 1980 or
            year > 2014 or
            lats[s,i0] <= 0
        ):
            continue


        obs_years.append(year)
        obs_months.append(month)
        obs_lats.append(lats[s,i0])
        obs_lons.append(lons[s,i0])


    ds.close()



obs_lats = np.array(obs_lats)
obs_lons = np.array(obs_lons)


atl_mask = stepwise_atlantic_mask(
    obs_lats,
    obs_lons
)



obs_lats = obs_lats[atl_mask]
obs_lons = obs_lons[atl_mask]

obs_years = np.array(obs_years)[atl_mask]
obs_months = np.array(obs_months)[atl_mask]



map_lats["OBS"] = obs_lats
map_lons["OBS"] = obs_lons



mean,std = compute_monthly_genesis_stats(
    obs_years,
    obs_months
)


climo_mean["OBS"] = mean
climo_std["OBS"] = std




#••••••••••••••••••••••••••••
# BAR PLOT
#••••••••••••••••••••••••••••

months = np.arange(1,13)

bar_width = 0.16

x = np.arange(len(months))

plt.figure(
    figsize=(17,8)
)

for i,label in enumerate(labels):

    vals = [
        climo_mean[label][m]
        for m in months
    ]

    errs = [
        climo_std[label][m]
        for m in months
    ]


    pos = (
        x
        - (len(labels)*bar_width)/2
        + i*bar_width
        + bar_width/2
    )


    plt.bar(
        pos,
        vals,
        width=bar_width,
        color=colors[label],
        edgecolor="black",
        linewidth=1.2,
        yerr=errs,
        capsize=4,
        label=label,
        alpha=0.9
    )



plt.xticks(
    x,
    [
        "Jan","Feb","Mar","Apr",
        "May","Jun","Jul","Aug",
        "Sep","Oct","Nov","Dec"
    ],
    fontsize=13,
    fontweight="bold"
)


plt.yticks(
    fontsize=12
)


plt.ylabel(
    "Mean Monthly Atlantic TC Genesis Events",
    fontsize=16,
    fontweight="bold"
)


plt.xlabel(
    "Month",
    fontsize=16,
    fontweight="bold"
)


plt.title(
    "Monthly Climatology of Atlantic Tropical Cyclone Genesis\n1980–2014",
    fontsize=22,
    fontweight="bold",
    pad=15
)

plt.grid(
    axis="y",
    linestyle="--",
    linewidth=1,
    alpha=0.35
)

plt.legend(
    fontsize=13,
    frameon=True,
    edgecolor="black",
    ncol=5,
    loc="upper left"
)


plt.ylim(
    bottom=0
)


plt.tight_layout()

plt.show()
