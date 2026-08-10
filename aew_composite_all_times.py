import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

#••••••••••••••••••••••••••••••••••
# DIRECTORY CONTAINING INDIVIDUAL AEW FILES
#••••••••••••••••••••••••••••••••••

YEAR = 1985
MODEL = 'MR'
RESOLUTION = '1'
wave_dir = Path(
    f"/data/kellie.thrower/IPSL_{MODEL}_QTRACK/{YEAR}_JunOct_{RESOLUTION}_deg/AEW_wave_files"
)

files = sorted(wave_dir.glob("wave_*.nc"))

print(f"Found {len(files)} wave files")

if len(files) == 0:
    raise ValueError("No wave files found!")

#••••••••••••••••••••••••••••••••••
# BUILD COMPOSITE
#••••••••••••••••••••••••••••••••••

u_all = []
v_all = []
cv_all = []

for file in files:

    ds = xr.open_dataset(file)

    # Average over lifetime of this wave
    u_all.append(ds.u700.mean("time"))
    v_all.append(ds.v700.mean("time"))
    cv_all.append(ds.curv_vort.mean("time"))

u_comp = xr.concat(u_all, dim="wave").mean("wave")
v_comp = xr.concat(v_all, dim="wave").mean("wave")
cv_comp = xr.concat(cv_all, dim="wave").mean("wave")

#••••••••••••••••••••••••••••••••••
# PLOT
#••••••••••••••••••••••••••••••••••

fig, ax = plt.subplots(figsize=(10,8))

levels = np.linspace(-10e-6, 10e-6, 41)

cf = ax.contourf(
    cv_comp.x,
    cv_comp.y,
    cv_comp,
    levels=levels,
    cmap="RdBu_r",
    extend="both"
)

plt.colorbar(cf, ax=ax, label="Curvature Vorticity (s$^{-1}$)")

ax.streamplot(
    cv_comp.x.values,
    cv_comp.y.values,
    u_comp.values,
    v_comp.values,
    color="black",
    density=1.5,
    linewidth=1,
    arrowsize=1.2
)

ax.scatter(
    0,
    0,
    marker="*",
    color="black",
    s=250,
    label="AEW Center"
)

ax.set_xlabel("Relative Longitude (°)")
ax.set_ylabel("Relative Latitude (°)")
ax.set_title(f"Composite African Easterly Wave (700 hPa)\n{MODEL} model", weight = 'bold')

ax.grid(True)
ax.legend()

plt.tight_layout()
plt.savefig(f'composite_aew_{MODEL}')
plt.show()
