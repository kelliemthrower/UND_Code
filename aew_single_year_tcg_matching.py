import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.lines import Line2D
import numpy as np

year = 1983

# haversine distance function
def haversine(lon1, lat1, lon2, lat2):

    R = 6371  

    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arcsin(np.sqrt(a))

    return R * c


# load AEW tracks
aew_file = "/home/kellie.thrower/senior-project/qtrack/qtrack_vhr_data/1983_JunOct_0.25_deg"
ds = xr.open_dataset(aew_file)

systems = ds.system.values


# load TC tracks
tc_file = "/home/kellie.thrower/senior-project/ipsl_data/ICO-VHR_UZ.csv"
df_tc = pd.read_csv(tc_file)

df_tc.columns = df_tc.columns.str.strip()

df_tc = df_tc.dropna(subset=['year','month','day','hour','lon','lat','track_id'])

df_tc['track_id'] = df_tc['track_id'].astype(str)


# convert longitude
if df_tc['lon'].min() < 0:
    df_tc['lon'] = df_tc['lon'] % 360
    df_tc['lon'] = (df_tc['lon'] + 180) % 360 - 180


# create datetime
df_tc['time'] = pd.to_datetime(dict(
    year=df_tc['year'].astype(int),
    month=df_tc['month'].astype(int),
    day=df_tc['day'].astype(int),
    hour=df_tc['hour'].astype(int)
))

#filter to same year 
df_tc = df_tc[df_tc['year'] == year]

# TC genesis = first point of each track
tc_genesis = df_tc.groupby('track_id').first().reset_index()

# get lat lon for plotting
tc_lons = tc_genesis['lon'].values
tc_lats = tc_genesis['lat'].values

# plotting settings
plt.figure(figsize=(14,8))

ax = plt.axes(projection=ccrs.PlateCarree())

ax.set_extent([-90,20,0,40], crs=ccrs.PlateCarree())

ax.coastlines(resolution='110m')
ax.add_feature(cfeature.BORDERS, linestyle=':')
ax.add_feature(cfeature.LAND, color="#FFFFFF", alpha=0.6)
ax.add_feature(cfeature.OCEAN, color="#B0D6EF", alpha=0.9)

ax.set_title(f"Jun-Oct {year} AEW Start/End Points and TC Genesis Matches", weight='bold')


# match AEW ends to TC genesis
dist_threshold = 250  # km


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


    # distance to TC genesis points
    if len(tc_lons) == 0:
        is_tc = False
    else:
        dist = haversine(end_lon, end_lat, tc_lons, tc_lats)
        is_tc = np.min(dist) <= dist_threshold


    # draw AEW track
    ax.plot(
        lon, lat,
        linewidth=1,
        alpha=0.4,
        color='black',
        transform=ccrs.PlateCarree()
    )


    # AEW start
    ax.plot(
        start_lon, start_lat,
        marker='o',
        color='green',
        markersize=7,
        transform=ccrs.PlateCarree()
    )


    # AEW end
    ax.plot(
        end_lon, end_lat,
        marker='x',
        color='red' if is_tc else 'blue',
        markersize=7,
        transform=ccrs.PlateCarree()
    )

#add a satellite image behind the wiggly bits
#ax.stock_img()

# legend
legend_elements = [

    Line2D([0],[0],
           marker='o',
           color='green',
           label='AEW Start',
           markersize=10,
           linestyle='None'),

    Line2D([0],[0],
           marker='x',
           color='blue',
           label='AEW End (No TC)',
           markersize=10,
           linestyle='None'),

    Line2D([0],[0],
           marker='x',
           color='red',
           label='AEW End → TC Genesis',
           markersize = 10,
           linestyle='None')
]

ax.legend(handles=legend_elements, loc='lower left')


plt.show()
