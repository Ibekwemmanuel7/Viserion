"""Optional BB-POP surface ensemble for VIIRS, kept separate from alert decisions."""
import numpy as np
import pandas as pd


def acquisition_times(frame):
    names = frame.granule_id.astype(str).str.extract(
        r"^(?:VNP14IMG|VJ114IMG)\.A(\d{7})\.(\d{4})\.")
    if names.isna().any().any():
        raise ValueError("Expected S-NPP or NOAA-20 VIIRS IMG filenames")
    times = pd.to_datetime(names[0]+names[1],format="%Y%j%H%M",errors="raise")
    if not times.dt.strftime("%Y%j%H%M").eq(names[0]+names[1]).all():
        raise ValueError("Invalid acquisition time")
    return times


def summarize(surface,index):
    t,td,u,v = (np.asarray(surface[k],dtype=float) for k in ("TMDB","TMDP","U","V"))
    if t.ndim!=2 or t.shape[1]!=len(index) or t.shape[0]<2:
        raise ValueError("Expected an ensemble with one column per point")
    if any(x.shape!=t.shape or not np.isfinite(x).all() for x in (t,td,u,v)):
        raise ValueError("Invalid surface ensemble")
    speed = np.hypot(u,v)
    spread = t-td
    # This research hypothesis is never applied to the production candidate flag.
    moist_calm = (spread<=5)&(speed<=3)
    return pd.DataFrame(dict(bbpop_members=len(t),bbpop_temp_c=t.mean(0)-273.15,
        bbpop_dewpoint_c=td.mean(0)-273.15,bbpop_wind_ms=speed.mean(0),
        bbpop_wind_sd_ms=speed.std(0,ddof=1),bbpop_moist_calm=moist_calm.mean(0),
        bbpop_dry_windy=((spread>=10)&(speed>=5)).mean(0)),index=index)


def annotate(frame,fc):
    """Use only future forecast leads and the VIIRS granule start in UTC."""
    if not frame.index.is_unique:
        raise ValueError("Expected unique row indices")
    init = pd.Timestamp(fc.init_time)
    lead = (acquisition_times(frame)-init).dt.total_seconds()/3600
    if frame.empty or not lead.between(3,fc.n_steps*6).all():
        raise ValueError("Every granule must be between +3 h and the forecast end")
    if not (frame.latitude.between(32,49)&frame.longitude.between(-125,-109)).all():
        raise ValueError("Outside Viserion bounds")
    pieces = []
    for _,rows in frame.groupby("granule_id",sort=False):
        valid = acquisition_times(rows).iloc[0]
        surface = fc.decode("surface",lat=rows.latitude.to_numpy(),lon=rows.longitude.to_numpy(),
                            time=valid.to_datetime64())
        pieces.append(summarize(surface,rows.index))
    out = pd.concat(pieces).reindex(frame.index)
    out["bbpop_init_utc"] = init.isoformat()+"Z"
    out["bbpop_lead_h"] = lead
    return out


class MemberForecast:
    """Read local CPU member files on demand without copying all latent grids."""
    def __init__(self,folder,model,init,steps,members,seed):
        import torch
        from bbpop.forecast import Forecast
        self.init_time = np.datetime64(init,"ns")
        self.n_steps = steps
        self.parts = []
        for i in range(members):
            data = torch.load(folder/f"member{i}.pt",weights_only=True,mmap=True,map_location="cpu")
            if (data["model"]!=model.name or np.datetime64(data["init_time"])!=self.init_time
                    or data["n_steps"]!=steps or data["seed"]!=seed or data["latents"].shape[0]!=1):
                raise ValueError("Member configuration mismatch")
            self.parts.append(Forecast(model,self.init_time,steps,data["latents"],
                                       data["future_meta"],data["precision"],seed,1))

    def decode(self,*args,**kwargs):
        outputs = [part.decode(*args,**kwargs) for part in self.parts]
        return {k:np.concatenate([o[k] for o in outputs]) for k in ("TMDB","TMDP","U","V")}


def load_forecast(weights,obs_root,init,steps,members,seed,cache=None):
    from bbpop import checkpoint,forecast
    from bbpop.data import ObservationSource
    model = checkpoint.load(weights)
    if model.name.upper()!="BB-POP":
        raise ValueError("Expected BB-POP weights")
    if cache and cache.is_dir():
        return MemberForecast(cache,model,init,steps,members,seed)
    if cache and cache.exists():
        fc = forecast.Forecast.load(str(cache),model)
        if (pd.Timestamp(fc.init_time)!=pd.Timestamp(init) or fc.n_steps!=steps
                or fc.latents.shape[0]!=members or fc.seed!=seed):
            raise ValueError("Cached forecast configuration mismatch")
        return fc
    fc = forecast.run(model,ObservationSource(obs_root),init,n_steps=steps,
                      members=members,seed=seed,chunk=1)
    if cache:
        fc.save(str(cache))
    return fc


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",help="Parquet with granule_id, latitude and longitude")
    parser.add_argument("output",help="New weather-enriched parquet")
    from pathlib import Path
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--weights",default="bb-pop")
    parser.add_argument("--obs-root",required=True)
    parser.add_argument("--init",required=True,help="UTC initialization, YYYY-MM-DDTHH")
    parser.add_argument("--steps",type=int,default=4)
    parser.add_argument("--members",type=int,default=4)
    args = parser.parse_args()
    frame = pd.read_parquet(args.input).reset_index(drop=True)
    fc = load_forecast(args.weights,args.obs_root,args.init,args.steps,args.members,42,args.cache)
    enriched = frame.join(annotate(frame,fc))
    with open(args.output,"xb") as stream:
        enriched.to_parquet(stream,index=False)
