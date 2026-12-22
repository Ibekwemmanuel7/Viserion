from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from viserion import Viserion, PINNLoss, predict
from viserion.build import build
from viserion.features import COLUMNS, aligned_rows, decisions, normalize, transform
from scripts.audit_cache import split_indices


def sample():
    rows = pd.DataFrame(0., index=range(3), columns=COLUMNS)
    rows["observation_id"] = ["a","b","c"]
    rows["group_id"] = [1,2,3]
    rows["split"] = ["train","val","test"]
    rows["label"] = [1,2,0]
    rows["era5_t2m"] = [290,305,320]
    rows["beer_lambert_proxy"] = [.2,.6,.9]
    return rows, np.array(["c","a","b"]), np.ones((3,4,32,32),np.float32)


def test_training_serving_parity(tmp_path):
    import json
    rows, ids, patches = sample()
    root = tmp_path/"new"
    build(rows, ids, patches, root)
    train, _, _ = split_indices(root, 3)
    assert train.tolist() == [1]
    scalers = json.loads((root/"scalers/features.json").read_text())
    assert scalers["era5_t2m"]["median"] == 290
    frame = aligned_rows(ids, rows)
    for name, x in zip(["atm","srf","derived"], transform(frame, scalers)):
        np.testing.assert_allclose(x,np.load(root/f"cache/{name}.npy"))
    np.testing.assert_allclose(np.load(root/"cache/aux.npy")[:,2],[.9,.2,.6])
    np.testing.assert_allclose(normalize(patches),np.load(root/"cache/patches.npy"))


def test_leakage_and_alignment(tmp_path):
    rows, ids, patches = sample()
    for invalid in [["a","a","b"],["a","b","d"]]:
        with pytest.raises(ValueError):
            aligned_rows(invalid, rows)
    rows["group_id"] = 1
    with pytest.raises(ValueError,match="crosses"):
        build(rows, ids, patches, tmp_path/"bad")


def test_thresholds():
    p = np.array([[.1,.6,.3],[.2,.1,.7],[.6,.3,.1]])
    assert decisions(p,.6,.7).tolist() == [1,2,0]
    assert decisions(p,.7,.8).tolist() == [3,3,0]


def test_inference_and_loss():
    model = Viserion()
    x = [torch.randn(3,4,32,32),torch.randn(3,16),torch.randn(3,20),torch.randn(3,6)]
    a = predict(model,*x,batch_size=2)
    b = predict(model,*x)
    np.testing.assert_allclose(a[1],b[1],atol=1e-6)
    np.testing.assert_allclose(a[1].sum(1),1,atol=1e-6)
    assert predict(model,*[v[:0] for v in x])[1].shape == (0,3)
    with pytest.raises(ValueError):
        predict(model,*x,batch_size=0)
    logits, trans = model(*x)
    aux = torch.ones(3,3)
    loss = PINNLoss()
    total,_ = loss(logits,trans,torch.arange(3),aux)
    total.backward()
    assert torch.isfinite(model.cls.weight.grad).all()
    with pytest.raises(ValueError,match="unscaled"):
        loss(logits,trans,torch.arange(3),aux*2)


def test_checkpoint(tmp_path):
    path = tmp_path/"weights.pt"
    torch.save(Viserion().state_dict(),path)
    assert Viserion.from_checkpoint(path).num_parameters() == 202228


def test_dashboard():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard/app.py")).run(timeout=30)
    assert not app.exception
    assert app.button[0].disabled


def test_retrain(tmp_path):
    from viserion.train import train
    frame, _, patches = sample()
    frame = pd.concat([frame]*3, ignore_index=True)
    frame["label"] = np.repeat([0,1,2],3)
    frame["observation_id"] = frame["group_id"] = [str(i) for i in range(9)]
    root = tmp_path/"run"
    build(frame, frame.observation_id, np.tile(patches,(3,1,1,1)),root)
    path = train(root, epochs=1)
    assert Viserion.from_checkpoint(path).scaler_sha256
    with pytest.raises(FileExistsError):
        train(root)

def test_prior_days_excludes_today_and_future():
    from viserion.provenance import prior_days
    rows = pd.DataFrame({"site":["a","b","a","a","a"],
                         "date":["2023-04-02","2023-04-02","2023-04-01","2023-04-02","2023-04-05"]})
    assert prior_days(rows).tolist() == [1,0,0,1,2]
    assert prior_days(rows.iloc[:-1]).tolist() == [1,0,0,1]


def test_replay_checks_alignment(tmp_path):
    from viserion.replay import replay
    frame, ids, patches = sample()
    root = tmp_path/"run"
    build(frame, ids, patches, root)
    weights = root/"test.pt"
    torch.save(Viserion().state_dict(),weights)
    path = root/"cache/patches.npy"
    assert replay(root,path,weights)["count"] == 1
    bad = np.load(path)
    bad[:,0] += 1
    np.save(path,bad)
    with pytest.raises(AssertionError):
        replay(root,path,weights)
