"""Tests for stage6's SpeechBrain backend wiring.

Specifically the audio loading, which does *not* go through
`EncoderClassifier.load_audio`. That method resolves its argument as a
HuggingFace source via `split_path`/`fetch`, which mangles a Windows
absolute path -- `E:\\FYP\\...` comes back as `E:FYP\\...`, because
`os.path.join("E:", rest)` is drive-relative -- and every clip then fails
to open with a bare "System error". The whole stage silently dropped 16 of
16 clips that way.

Driven with a fake classifier so this runs without the `langid` extra or a
model download; the point under test is our path handling, not SpeechBrain's
inference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.stage6_language_id.langid_backend import VoxLingua107Backend, _parse_lang_code

SAMPLE_RATE = 16000

torch = pytest.importorskip("torch", reason="backend audio loading is torch-tensor based")


class FakeAudioNormalizer:
    def __init__(self):
        self.calls = []

    def __call__(self, signal, sample_rate):
        self.calls.append((tuple(signal.shape), sample_rate))
        return signal


class FakeClassifier:
    """Stands in for EncoderClassifier.

    `load_audio` raises: if the backend ever calls it again, that's the
    regression, and the test says so rather than quietly passing.
    """

    def __init__(self):
        self.device = "cpu"
        self.audio_normalizer = FakeAudioNormalizer()
        self.batches = []

    def load_audio(self, path, savedir=None):
        raise AssertionError(
            "load_audio must not be used for local clips -- it mangles Windows paths"
        )


def _backend(classifier) -> VoxLingua107Backend:
    """Build the backend without running __init__ (which imports SpeechBrain)."""
    backend = object.__new__(VoxLingua107Backend)
    backend._torch = torch
    backend._classifier = classifier
    backend._empty_cache_every = 0
    backend._calls = 0
    return backend


@pytest.fixture
def clip(tmp_path) -> Path:
    path = tmp_path / "clip_000.wav"
    tone = (0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 1, SAMPLE_RATE, endpoint=False))).astype("float32")
    sf.write(str(path), tone, SAMPLE_RATE)
    return path


def test_reads_the_file_directly_rather_than_via_load_audio(clip):
    classifier = FakeClassifier()

    signal = _backend(classifier)._load_audio(clip)

    assert signal.shape[0] == SAMPLE_RATE
    # audio_normalizer is the part of load_audio worth keeping -- it's what
    # resamples to the model's rate and downmixes to mono.
    assert classifier.audio_normalizer.calls == [((SAMPLE_RATE,), SAMPLE_RATE)]


def test_an_absolute_path_survives_intact(clip):
    # The regression itself: the failing version turned an absolute path
    # into a drive-relative one and every open failed.
    absolute = clip.resolve()
    assert absolute.is_absolute()

    signal = _backend(FakeClassifier())._load_audio(absolute)

    assert signal.shape[0] == SAMPLE_RATE


def test_a_missing_file_raises_rather_than_returning_silence(tmp_path):
    with pytest.raises(Exception):
        _backend(FakeClassifier())._load_audio(tmp_path / "does_not_exist.wav")


class TestParseLangCode:
    @pytest.mark.parametrize(
        "label, expected",
        [
            ("si: Sinhala", "si"),
            ("ta: Tamil", "ta"),
            ("en: English", "en"),
            ("ta", "ta"),
            ("  ta : Tamil ", "ta"),
        ],
    )
    def test_strips_the_language_name(self, label, expected):
        assert _parse_lang_code(label) == expected


class _FakeLabelEncoder:
    LABELS = ["en: English", "si: Sinhala", "hi: Hindi", "ta: Tamil"]

    def __init__(self):
        self.lab2ind = {label: i for i, label in enumerate(self.LABELS)}

    def decode_ndim(self, idx):
        return self.LABELS[idx]


class _ScoringClassifier(FakeClassifier):
    def __init__(self, probs):
        super().__init__()
        self._probs = probs
        self.hparams = type("H", (), {"label_encoder": _FakeLabelEncoder()})()

    def classify_batch(self, batch):
        log_probs = torch.log(torch.tensor([self._probs]))
        return log_probs, None, None, None


def test_include_appends_expected_language_outside_top_k(clip):
    backend = _backend(_ScoringClassifier([0.1, 0.03, 0.8, 0.07]))

    scores = backend.classify(clip, top_k=2, include=["si"])

    assert [code for code, _ in scores] == ["hi", "en", "si"]
    assert scores[-1][1] == pytest.approx(0.03, abs=1e-6)


def test_include_does_not_duplicate_a_top_k_language(clip):
    backend = _backend(_ScoringClassifier([0.1, 0.03, 0.8, 0.07]))

    scores = backend.classify(clip, top_k=2, include=["hi", "xx"])

    assert [code for code, _ in scores] == ["hi", "en"]
