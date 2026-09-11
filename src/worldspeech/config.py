"""YAML configuration shared by the CLI, Streamlit and Dagster."""

from __future__ import annotations

import copy
import math
from datetime import date
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/worldspeech.yaml")


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)
    return copy.deepcopy(config)


def genres(path: Path = Path("configs/genres.yaml")) -> list[str]:
    with Path(path).open(encoding="utf-8") as handle:
        return list(yaml.safe_load(handle)["genres"])


def validate_config(config: dict[str, Any]) -> None:
    dataset = config["dataset"]
    if dataset["repo_id"] != "disco-eth/WorldSpeech" or dataset["split"] != "train":
        raise ValueError("WorldSpeech import supports disco-eth/WorldSpeech, train split only")
    if dataset["language_config"] not in ("si_lk", "ta_lk"):
        raise ValueError("Select si_lk (Sinhala) or ta_lk (Sri Lankan Tamil)")
    selection = config["selection"]
    hours = float(selection["target_hours"])
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("Target hours must be a finite positive number")
    maximum = selection.get("max_records")
    if maximum is not None and (not isinstance(maximum, int) or maximum <= 0):
        raise ValueError("Max records must be a positive integer or null")
    if int(selection["shuffle_buffer_size"]) <= 0:
        raise ValueError("Shuffle buffer size must be positive")
    for value in [selection.get("date_from"), selection.get("date_to"), *selection.get("session_dates", [])]:
        if value:
            date.fromisoformat(str(value))
    if selection.get("date_from") and selection.get("date_to"):
        if str(selection["date_from"]) > str(selection["date_to"]):
            raise ValueError("Start date must not follow end date")
    if config["audio"] != {"sample_rate": 16000, "channels": 1, "pcm_bits": 16}:
        raise ValueError("WorldSpeech output must be 16 kHz, mono, PCM16 WAV")
    if config["publishing"]["genre"] not in genres(Path(config["paths"]["genre_config"])):
        raise ValueError("Choose a genre from the existing corpus vocabulary")
    if config["dedup"]["scope"] not in ("selected", "corpus"):
        raise ValueError("Dedup scope must be selected or corpus")
    if config["dedup"]["enabled"] and config["dedup"]["scope"] == "corpus":
        if not config["dedup"]["sync_drive"] and not config["dedup"]["reference_manifests"]:
            raise ValueError("Corpus dedup needs Drive sync or explicit local reference manifests")
