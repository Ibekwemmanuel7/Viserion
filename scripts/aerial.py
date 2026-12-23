import json,requests,concurrent.futures
from pathlib import Path
from datetime import date
from shapely.geometry import Point, shape
from pyproj import Transformer

BASE='https://planetarycomputer.microsoft.com/api'
ROOT=Path('data/raw/aerial')
def acquire(item):
    i,r=item
    x,y=r['longitude'],r['latitude']
    params=dict(collections='naip',bbox=f'{x-.0001},{y-.0001},{x+.0001},{y+.0001}',limit=60)
    data=requests.get(BASE+'/stac/v1/search',params=params,timeout=60).json()
    images=[f for f in data['features'] if shape(f['geometry']).covers(Point(x,y))]
    def order(f):
        days=abs((date.fromisoformat(f['properties']['datetime'][:10])-date.fromisoformat(r['utc'][:10])).days)
        return days,-shape(f['geometry']).boundary.distance(Point(x,y))
    f=min(images,key=order)
    (ROOT/f'{i}.json').write_text(json.dumps(f))
    print(i,f['id'],flush=True)
    params=dict(collection='naip',item=f['id'],assets='image',bidx=[1,2,3],format='png')
    epsg=32600+int((x+180)//6)+1
    u,v=Transformer.from_crs(4326,epsg,always_xy=True).transform(x,y)
    params.update(coord_crs=f'EPSG:{epsg}',dst_crs=f'EPSG:{epsg}')
    url=BASE+f'/data/v1/item/bbox/{u-400},{v-400},{u+400},{v+400}/800x800.png'
    response=requests.get(url,params=params,timeout=100)
    if response.content.startswith(b'\x89PNG'):
        (ROOT/f'{i}.png').write_bytes(response.content)
    else:
        response.raise_for_status()
        raise ValueError('Expected a PNG')

CASES=json.loads(Path('docs/dispatch.json').read_text()) + [
    dict(latitude=34.034374237,longitude=-118.065322876,utc='2026-06-21T20:36:00Z'),
    dict(latitude=39.531918,longitude=-121.57525,utc='2026-09-25T20:54:00Z')]

NOTES = [
    ("Lehi east", "Road at the center with housing to the north and large buildings and parking to the south. The top edge lacks imagery."),
    ("Lehi west", "Road junction along a dry open strip between large roofs and parking areas."),
    ("South San Francisco", "Baseball diamond beside housing, courts, a track and several buildings."),
    ("Kalama", "Highway beside rail tracks and a marina, with buildings and housing to the east."),
    ("Woodburn", "Tree strip beside a broad white roof and truck bays across the road from housing."),
    ("S-NPP first visit", "Dry open land near a road, ponds and an equipment yard. Vegetation could also burn here."),
    ("NOAA-20 first visit", "Facility edge near a tank, rectangular arrays and a canal surrounded by dry fields."),
]


def publish():
    import hashlib
    from PIL import Image
    out = Path("docs/aerial")
    out.mkdir(exist_ok=True)
    rows = []
    for i,(case,(name,note)) in enumerate(zip(CASES,NOTES,strict=True)):
        item = json.loads((ROOT/f"{i}.json").read_text())
        source = ROOT/f"{i}.png"
        with Image.open(source) as im:
            if im.size != (800,800) or im.convert("RGBA").getpixel((400,400))[3] != 255:
                raise ValueError("Missing imagery at detection center")
        data = source.read_bytes()
        day = item["properties"]["datetime"][:10]
        gap = (date.fromisoformat(day)-date.fromisoformat(case["utc"][:10])).days
        row = {key:case[key] for key in ("latitude","longitude","utc")}
        rows.append(dict(**row,name=name,note=note,item=item["id"],day=day,days=gap,
                         sha256=hashlib.sha256(data).hexdigest()))
        (out/f"{i}.png").write_bytes(data)
    (out/"index.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(acquire,enumerate(CASES)))
    publish()
