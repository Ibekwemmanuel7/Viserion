"""Recover a pre-study MCD12Q1.061 IGBP layer on the native sinusoidal grid."""
from pathlib import Path

import numpy as np
import pandas as pd


TILES = Path("data/raw/igbp2019")


def fetch():
    TILES.mkdir(exist_ok=True,parents=True)
    import earthaccess
    if not earthaccess.login(strategy="netrc").authenticated:
        raise RuntimeError("Earthdata login required")
    granules = earthaccess.search_data(short_name="MCD12Q1", version="061",
        bounding_box=(-125,32,-109,49),temporal=("2019-01-01","2019-12-31"))
    if not granules or len(earthaccess.download(granules,str(TILES),threads=2)) != len(granules):
        raise RuntimeError("Incomplete MODIS download")


def sample(d):
    from pyhdf.SD import SD, SDC
    lat = d.latitude.to_numpy(dtype=float)
    lon = d.longitude.to_numpy(dtype=float)
    x = (180+lon*np.cos(np.radians(lat)))/10
    y = (90-lat)/10
    values = np.zeros(len(d),dtype=int)
    for h,v in np.unique(np.column_stack((x,y)).astype(int),axis=0):
        selected = (x.astype(int)==h)&(y.astype(int)==v)
        path, = TILES.glob(f"*.h{h:02d}v{v:02d}.*.hdf")
        file = SD(str(path),SDC.READ)
        layer = file.select("LC_Type1")
        grid = layer[:]
        layer.endaccess()
        file.end()
        values[selected] = grid[((y[selected]-v)*grid.shape[0]).astype(int),
                                ((x[selected]-h)*grid.shape[1]).astype(int)]
    return np.where((values>=1)&(values<=17),values,0)


if __name__=="__main__":
    fetch()
