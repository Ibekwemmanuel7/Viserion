"""Low-memory CPU generation of independent BB-POP ensemble members."""
from pathlib import Path
import argparse
import time
import torch
from bbpop import checkpoint,forecast
from bbpop.data import ObservationSource
from bbpop.model.graph import BlockedAttention


def generate(weights,root,output):
    torch.set_num_threads(4)
    # Limit the number of query blocks per attention call, retaining the exact masks.
    original = BlockedAttention.__init__
    def bounded(self,xyz,cap_deg,max_bytes=64_000_000):
        original(self,xyz,cap_deg,min(max_bytes,64_000_000))
    BlockedAttention.__init__ = bounded
    t = time.time()
    output.mkdir(exist_ok=True,parents=True)
    model = checkpoint.load(weights,device="cpu")
    if model.name!="BB-POP":
        raise ValueError("Expected BB-POP")
    init = "2026-08-07T00"
    inputs = forecast.build_inputs(model,ObservationSource(root),init,4)
    draws = forecast._member_noises(model,init,4,4,42,None)
    print("Ready",time.time()-t,flush=True)
    for i,(e,p) in enumerate(draws):
        dest = output/f"member{i}.pt"
        if dest.exists():
            continue
        fc = forecast.run_from_inputs(model,inputs,init,4,members=1,seed=42,chunk=1,
                                      noise={"e":e[None],"p":p[None]})
        fc.save(str(dest.with_suffix(".tmp")))
        dest.with_suffix(".tmp").replace(dest)
        del fc
        print(i,time.time()-t,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("observations")
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    generate(args.weights,args.observations,args.output)
