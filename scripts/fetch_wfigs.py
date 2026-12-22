"""Download a bounded historical WFIGS snapshot by stable object ID batches."""
import json
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

URL = "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Interagency_Perimeters/FeatureServer/0/query"
FIELDS = ["OBJECTID","attr_UniqueFireIdentifier","attr_FireDiscoveryDateTime",
          "attr_FireOutDateTime","attr_ControlDateTime","attr_ContainmentDateTime",
          "poly_DateCurrent","attr_IncidentTypeCategory"]


def fetch(year, out):
    client = requests.Session()
    client.mount("https://",HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,
        status_forcelist=[429,500,502,503,504])))
    def get(**params):
        response = client.get(URL, params=params, timeout=120)
        response.raise_for_status()
        obj = response.json()
        if "error" in obj:
            raise ValueError(obj["error"])
        return obj
    where = (f"attr_FireDiscoveryDateTime >= DATE '{year}-01-01' AND "
             f"attr_FireDiscoveryDateTime < DATE '{year+1}-01-01' AND "
             "attr_IncidentTypeCategory = 'WF'")
    ids = sorted(get(f="json",where=where,geometry="-126,31,-108,50",inSR=4326,
        geometryType="esriGeometryEnvelope",spatialRel="esriSpatialRelIntersects",
        returnIdsOnly="true")["objectIds"])
    if not ids:
        raise ValueError("Empty WFIGS response")
    print(year,len(ids),flush=True)
    features = []
    for start in range(0,len(ids),75):
        batch = ids[start:start+75]
        result = get(f="geojson",objectIds=",".join(map(str,batch)),
                     outFields=",".join(FIELDS),outSR=4326,geometryPrecision=6)
        if sorted(x["properties"]["OBJECTID"] for x in result["features"]) != batch:
            raise ValueError("Incomplete polygon batch")
        features.extend(result["features"])
    out.mkdir(exist_ok=True,parents=True)
    (out/f"wf{year}.geojson").write_text(json.dumps(dict(type="FeatureCollection",
        features=features),separators=(",",":")))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years",type=int,nargs="*",default=[2023,2022,2021])
    for y in parser.parse_args().years:
        fetch(y,Path("data/raw"))
