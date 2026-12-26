import json

import pytest

from src.device import is_device_failure, resolve_device
from src.stage6_language_id.language_id import DEFAULT_CONFIG, process

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("cuda, mps, expected", [(True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_auto_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert resolve_device("auto") == expected
    assert resolve_device("cpu") == "cpu"


def test_unavailable_cuda_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("cuda:0") == "cpu"


def test_only_device_errors_count_as_device_failures():
    assert is_device_failure(RuntimeError("CUDA error: an illegal memory access was encountered"))
    assert not is_device_failure(RuntimeError("could not decode clip"))


def test_stage6_stops_on_device_failure_instead_of_dropping_clips(tmp_path):
    clip = tmp_path / "a.wav"
    clip.write_bytes(b"x")
    manifest = tmp_path / "in.jsonl"
    manifest.write_text(json.dumps({"local_path": str(clip)}) + "\n", encoding="utf-8")

    class DeadGpu:
        def classify(self, path, top_k, include=None):
            raise RuntimeError("CUDA out of memory")

    config = {
        **DEFAULT_CONFIG,
        "output_manifest_path": str(tmp_path / "out.jsonl"),
        "dropped_log_path": str(tmp_path / "dropped.jsonl"),
        "review_manifest_path": None,
    }
    with pytest.raises(RuntimeError, match="out of memory"):
        process(manifest, config, langid_backend=DeadGpu())
    assert (tmp_path / "dropped.jsonl").read_text() == ""
