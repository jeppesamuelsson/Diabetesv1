import os
from src.train import TrainConfig, train

def test_train_v01(tmp_path):
    out, m = train(TrainConfig(version="v0.1", out_root=tmp_path.as_posix()))
    assert os.path.exists(os.path.join(out, "model.pkl"))
    assert m["version"] == "v0.1"
    assert "rmse_test" in m

def test_train_v02(tmp_path):
    out, m = train(TrainConfig(version="v0.2", out_root=tmp_path.as_posix()))
    assert os.path.exists(os.path.join(out, "model.pkl"))
    assert m["version"] == "v0.2"
    assert "rmse_test" in m
