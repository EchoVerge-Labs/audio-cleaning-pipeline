from scripts.diagnose_diarization import compare
from src.stage7_speaker_diarization.speaker_diarization import load_config
from src.worldspeech.io import write_manifest


def test_comparison_runs_same_clips_and_reports_cache_hits(tmp_path):
    records = []
    for index in range(2):
        audio = tmp_path / f"{index}.wav"
        audio.touch()
        records.append({"local_path": str(audio), "source_dataset_id": str(index)})
    manifest = write_manifest(tmp_path / "input.jsonl", records)
    original = manifest.read_bytes()

    class Backend:
        def __init__(self):
            self.paths = []

        def diarize(self, path):
            self.paths.append(str(path))
            return [(0, 1, "speaker")]

    backend = Backend()
    reports = compare(manifest, load_config(None), tmp_path, backend)
    assert [report["backend_calls"] for report in reports] == [2, 2, 0]
    assert [report["passed"] for report in reports] == [2, 2, 2]
    assert all(report["dropped"] == 0 for report in reports)
    assert backend.paths == [r["local_path"] for r in records] * 2
    assert manifest.read_bytes() == original


def test_comparison_reports_failed_inference_as_dropped(tmp_path):
    audio = tmp_path / "clip.wav"
    audio.touch()
    manifest = write_manifest(tmp_path / "input.jsonl", [{"local_path": str(audio)}])

    class Backend:
        def diarize(self, path):
            raise RuntimeError("GPU inference failed")

    reports = compare(manifest, load_config(None), tmp_path, Backend())
    assert all(report["dropped"] == 1 and report["passed"] == 0 for report in reports)
    assert all(report["backend_calls"] == 1 for report in reports)
