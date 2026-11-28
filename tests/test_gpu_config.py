"""Hardware-independent checks for device selection."""

import sys
from types import SimpleNamespace

import pytest

from config import VigilanceConfig
from core.gpu import require_cuda, resolve_model_device
from core.stgcn_adapter import STGCNPPAdapter


@pytest.mark.parametrize("device", ["cuda", "auto", "cuda:1"])
def test_missing_cuda_never_falls_back(device, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        STGCNPPAdapter(device=device).resolve_device()


def test_indexed_gpu_is_preserved_and_checked(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
        ),
    )
    assert require_cuda("cuda:1") == "cuda:1"
    with pytest.raises(RuntimeError, match="CUDA device unavailable"):
        require_cuda("cuda:2")


@pytest.mark.parametrize("available,expected", [(True, "mps"), (False, "cpu")])
def test_mac_auto_selects_mps_or_cpu(available, expected, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    mps = SimpleNamespace(is_available=lambda: available)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(backends=SimpleNamespace(mps=mps)))
    assert resolve_model_device("auto") == expected
    assert resolve_model_device("cpu") == "cpu"
    if not available:
        with pytest.raises(RuntimeError, match="MPS unavailable"):
            resolve_model_device("mps")


@pytest.mark.parametrize("device", ["cuda:-1", "cuda:", "cuda:garbage"])
@pytest.mark.parametrize("field", ["detector", "fight"])
def test_invalid_inference_devices_are_rejected(device, field):
    cfg = VigilanceConfig()
    if field == "fight":
        cfg.fight_cfg.model.device = device
    else:
        cfg.device = device
    with pytest.raises(ValueError, match="model device must be"):
        cfg.validate()


def test_synthetic_replay_skips_installed_models(monkeypatch):
    import replay

    def reject_model_load(*args, **kwargs):
        pytest.fail("synthetic replay tried to load a real checkpoint")

    monkeypatch.setattr(replay.Pipeline, "load_fight_model", reject_model_load)
    assert (
        replay.main(
            ["--synthetic", "--config", "config/default.json", "--max-frames", "1"]
        )
        == 0
    )
