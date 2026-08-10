import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


YEAR = 2014
#•••••••••••••••••••••••••••••••••
# Load AEWs
#•••••••••••••••••••••••••••••••••
aew_file = (
    f"/data/kellie.thrower/IPSL_VHR_QTRACK/"
    f"{YEAR}_JunOct_0.25_deg/"
    f"AEW_tracks_post_processed_{YEAR}_junOct.nc"
)

ds = xr.open_dataset(aew_file)

systems = ds.system.values


#•••••••••••••••••••••••••••••••••••••••
# TC genesis this year
#•••••••••••••••••••••••••••••••••••••••
tc_year = tc_genesis[
    tc_genesis.year == YEAR
].reset_index(drop=True)



#•••••••••••••••••••••••••••••••••••••••
# Storage for matched TCs
#•••••••••••••••••••••••••••••••••••••••
matched_tc_indices = set()



#•••••••••••••••••••••••••••••••••••••••
# Map
#•••••••••••••••••••••••••••••••••••••••
fig = plt.figure(figsize=(12,8))

ax = plt.axes(
    projection=ccrs.PlateCarree()
)


ax.set_extent(
    [-80,20,0,40]
)


ax.add_feature(
    cfeature.COASTLINE
)

ax.add_feature(
    cfeature.BORDERS,
    linewidth=0.4
)

ax.add_feature(
    cfeature.LAND,
    facecolor="#769979"
)

ax.add_feature(cfeature.OCEAN, facecolor="#83C7D8")

ax.gridlines(
    draw_labels=True
)



#•••••••••••••••••••••••••••••••••••••••
# Plot AEWs
#•••••••••••••••••••••••••••••••••••••••

for system in systems:


    lon = (
        ds.AEW_lon_smooth
        .sel(system=system)
        .to_pandas()
    )


    lat = (
        ds.AEW_lat_smooth
        .sel(system=system)
        .to_pandas()
    )


    time = (
        ds.time
        .to_pandas()
    )


    valid = (
        lon.notna() &
        lat.notna()
    )


    lon = lon[valid]
    lat = lat[valid]
    time = time[valid]


    if len(lon) < 2:
        continue


    lon = (
        lon + 180
    ) % 360 - 180



    matched = False



    #•••••••••••••••••••••••••••••••••••••••
    # Match AEW to TC genesis
    #•••••••••••••••••••••••••••••••••••••••

    for lon_pt, lat_pt, time_pt in zip(
        lon.values,
        lat.values,
        time.values
    ):


        same_time = (
            tc_year.time.values ==
            np.datetime64(time_pt)
        )


        if not np.any(same_time):
            continue



        dists = haversine(
            lon_pt,
            lat_pt,
            tc_year.lon.values[same_time],
            tc_year.lat.values[same_time]
        )


        if np.any(
            dists <= dist_threshold
        ):


            matched = True



            # find matched TC index
            local_indices = np.where(
                same_time
            )[0]


            match_indices = local_indices[
                dists <= dist_threshold
            ]


            for idx in match_indices:

                matched_tc_indices.add(idx)


            break



    # Plot AEW track

    if matched:

        color = "red"
        width = 2.0

    else:

        color = "black"
        width = 0.8



    ax.plot(
        lon,
        lat,
        color=color,
        linewidth=width,
        transform=ccrs.PlateCarree(),
        zorder=2
    )



#•••••••••••••••••••••••••••••••••••••••
# Plot TC Genesis
#•••••••••••••••••••••••••••••••••••••••

for i, row in tc_year.iterrows():


    if i in matched_tc_indices:

        color = "red"

        label = (
            "TC Genesis (AEW matched)"
            if i == list(matched_tc_indices)[0]
            else None
        )


    else:

        color = "blue"

        label = (
            "TC Genesis"
            if i == 0
            else None
        )


    ax.scatter(

        row.lon,

        row.lat,

        marker="*",

        s=160,

        color=color,

        edgecolor="black",

        linewidth=0.8,

        label=label,

        transform=ccrs.PlateCarree(),

        zorder=5

    )



#•••••••••••••••••••••••••••••••••••••••
# 250 km circles around TC genesis
#•••••••••••••••••••••••••••••••••••••••

radius_deg = dist_threshold / 111.0


for _, row in tc_year.iterrows():


    circle = plt.Circle(

        (row.lon,row.lat),

        radius_deg,

        fill=True,

        color="white",

        linewidth=1,

        alpha=0.35,

        transform=ccrs.PlateCarree()

    )


    ax.add_patch(circle)



#•••••••••••••••••••••••••••••••••••••••
# Title / legend
#•••••••••••••••••••••••••••••••••••••••

plt.title(
    f"{YEAR} AEW -> TC Matches\n"
    f"Distance Threshold = {dist_threshold} km")

plt.legend()
plt.show()
