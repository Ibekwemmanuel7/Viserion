"""Derive the 2019 MODIS urban mask consumed by the history-free model."""
import re
import numpy as np
from .landcover import TILES
from .first_visit import DIRECTORY


def build():
    from pyhdf.SD import SD, SDC
    urban = []
    for path in sorted(TILES.glob("*.hdf")):
        h,v = map(int,re.search(r"h(\d+)v(\d+)",path.name).groups())
        f = SD(str(path),SDC.READ)
        layer = f.select("LC_Type1")
        a = layer[:]
        layer.endaccess()
        f.end()
        if a.shape!=(2400,2400):
            raise ValueError("Expected 500 m sinusoidal tiles")
        y,x = np.where(a==13)
        urban.append((x+2400*h)*50000+(y+2400*v))
    DIRECTORY.mkdir(exist_ok=True,parents=True)
    cells = np.unique(np.concatenate(urban))
    np.asarray(cells,dtype="<u4").tofile(DIRECTORY/"urban.bin")
    print(len(cells))


if __name__=="__main__":
    build()
