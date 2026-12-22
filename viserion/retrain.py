"""Binary Viserion research model for the dated reference experiment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from . import Viserion
from .wfigs import FEATURES, ROOT


def network():
    return Viserion(n_atm=5,n_srf=4,n_derived=4,n_classes=2).to(memory_format=torch.channels_last)


def inputs(frame,patches,center,scale):
    x = patches[frame.patch.to_numpy()]
    np.testing.assert_allclose(x[:,[0,2],16,16]*[50,40]+[300,0],
        frame[["BT_I4","BTD"]].values,rtol=0,atol=.001)
    x[:,3] = 0
    image = F.avg_pool2d(torch.from_numpy(x).contiguous(memory_format=torch.channels_last),2)
    table = (torch.tensor(frame[FEATURES].values,dtype=torch.float32)-center)/scale
    return image,*table.split([5,4,4],dim=1)


def fit(patches):
    torch.manual_seed(42)
    d = pd.read_parquet(ROOT/"2021.parquet")
    pos = d[d.reference==1]
    neg = d[d.reference==0]
    n = min(len(pos),len(neg),10000)
    sample = pd.concat([part.sample(n,random_state=42) for part in (pos,neg)]).sort_values("patch")
    print("Training per class",n,flush=True)
    values = sample[FEATURES].values.astype("float32")
    low,mid,high = np.percentile(values,[25,50,75],axis=0)
    center = torch.Tensor(mid)
    scale = torch.Tensor(np.where(high>low,high-low,1))
    tensors = [inputs(sample.iloc[i:i+512],patches,center,scale) for i in range(0,len(sample),512)]
    x = [torch.cat(blocks) for blocks in zip(*tensors)]
    y = torch.LongTensor(sample.reference.values)
    tau = torch.Tensor(sample.beer_lambert_proxy.values)
    if not ((tau>=0)&(tau<=1)).all():
        raise ValueError("Invalid transmission proxy")
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    losses = []
    for epoch in range(5):
        total = 0.
        for rows in torch.randperm(len(sample)).split(128):
            if len(rows)<2:
                continue
            logits,trans = model(*(v[rows] for v in x))
            loss = F.cross_entropy(logits,y[rows]) + .1*F.mse_loss(trans[:,0],tau[rows])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(rows)
        losses.append(total/len(sample))
        print(epoch+1,losses[-1],flush=True)
    torch.save(dict(weights=model.state_dict(),center=center,scale=scale,
        features=FEATURES,losses=losses,per_class=int(n)),ROOT/"binary.pt")


@torch.inference_mode()
def scores(model,frame,patches,state):
    model.eval()
    output=[]
    for i in range(0,len(frame),256):
        part = frame.iloc[i:i+256]
        logits,trans = model(*inputs(part,patches,state["center"],state["scale"]))
        output.append(torch.stack([logits[:,1]-logits[:,0],trans[:,0]],1).numpy())
    return np.concatenate(output)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    patches = np.load(args.patches,mmap_mode="r")
    fit(patches)
    state = torch.load(ROOT/"binary.pt",map_location="cpu",weights_only=True)
    model = network()
    model.load_state_dict(state["weights"])
    for year in [2022,2023]:
        d = pd.read_parquet(ROOT/f"{year}.parquet")
        np.save(ROOT/f"scores{year}.npy",scores(model,d,patches,state))
