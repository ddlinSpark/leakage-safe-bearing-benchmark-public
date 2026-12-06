"""Load and audit the canonical window-to-recording metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..paths import PROJECT_ROOT
from .io import read_json


@dataclass
class LadderContext:
    root: Path
    config_path: Path
    config: dict[str, Any]
    canonical_config_path: Path
    canonical_config: dict[str, Any]
    canonical_results_path: Path
    cache_path: Path
    raw_cache_path: Path
    output_dir: Path
    dataset_metadata: dict[str, Any]
    samples: pd.DataFrame
    bearings: pd.DataFrame
    record_to_bearing: dict[int, str]
    bearing_to_record: dict[str, int]
    condition_to_load: dict[str, int]
    load_to_condition: dict[int, str]
    class_names: list[str]
    heldout_record_ids: tuple[int, ...]

    @property
    def models(self) -> list[str]:
        return list(self.config["models"])

    @property
    def model_seeds(self) -> list[int]:
        return [int(value) for value in self.canonical_config["seeds"]]

    @property
    def folds(self) -> list[int]:
        return [int(value) for value in self.canonical_config["folds"]]

    @property
    def training(self) -> dict[str, Any]:
        return dict(self.canonical_config["training"])

    @property
    def heldout_bearings(self) -> tuple[str, ...]:
        return tuple(
            sorted(self.record_to_bearing[value] for value in self.heldout_record_ids)
        )


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _same_array(
    first: np.lib.npyio.NpzFile,
    second: np.lib.npyio.NpzFile,
    field: str,
) -> bool:
    return bool(np.array_equal(first[field], second[field]))


def load_ladder_context(
    root: Path = PROJECT_ROOT,
    config_path: Path | None = None,
) -> LadderContext:
    root = root.resolve()
    config_path = (
        config_path.resolve()
        if config_path is not None
        else root / "configs" / "paderborn_protocol_ladder.json"
    )
    config = read_json(config_path)
    canonical_config_path = _resolve(root, config["canonical_config"])
    canonical_config = read_json(canonical_config_path)
    canonical_results_path = _resolve(root, config["canonical_results"])
    cache_path = _resolve(root, canonical_config["dataset"]["cache"])
    raw_cache_path = _resolve(root, config["raw_cache"])
    output_dir = _resolve(root, config["output_dir"])
    metadata_path = cache_path.with_suffix(".json")
    raw_metadata_path = raw_cache_path.with_suffix(".json")
    bearings_path = _resolve(root, config["bearing_metadata"])

    for required in (
        canonical_results_path,
        cache_path,
        raw_cache_path,
        metadata_path,
        raw_metadata_path,
        bearings_path,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Protocol-ladder input not found: {required}")

    dataset_metadata = read_json(metadata_path)
    raw_metadata = read_json(raw_metadata_path)
    if raw_metadata.get("windows_read") != dataset_metadata["shape"]["raw"][0]:
        raise ValueError("Raw source cache and canonical cache have different window counts")
    if raw_metadata.get("errors"):
        # Missing source files are represented by absent rows in both caches. They
        # are audited through bearing eligibility and do not make source IDs ambiguous.
        pass

    class_names = [str(value) for value in dataset_metadata["classes"]]
    bearing_to_record = {
        str(code): int(record_id)
        for code, record_id in dataset_metadata["record_ids"].items()
    }
    record_to_bearing = {value: key for key, value in bearing_to_record.items()}
    condition_to_load = {
        str(name): int(load)
        for name, load in dataset_metadata["condition_to_load"].items()
    }
    load_to_condition = {value: key for key, value in condition_to_load.items()}

    bearings = pd.read_csv(bearings_path)
    bearing_required = {
        "bearing_code",
        "class_id",
        "class_name",
        "fault_location",
        "damage_origin",
        "damage_type",
        "severity",
        "split_role",
    }
    missing_columns = sorted(bearing_required - set(bearings.columns))
    if missing_columns:
        raise ValueError(f"Bearing metadata is missing columns: {missing_columns}")
    if not bearings["bearing_code"].is_unique:
        raise ValueError("Bearing metadata contains duplicate bearing codes")
    bearings_by_code = bearings.set_index("bearing_code")
    missing_bearings = sorted(set(bearing_to_record) - set(bearings_by_code.index))
    if missing_bearings:
        raise ValueError(f"Bearing metadata does not cover cache codes: {missing_bearings}")

    with np.load(cache_path, allow_pickle=False) as canonical, np.load(
        raw_cache_path,
        allow_pickle=False,
    ) as raw:
        for field in ("labels", "loads", "record_ids", "starts"):
            if not _same_array(raw, canonical, field):
                raise ValueError(
                    f"Raw source cache field {field!r} does not match the canonical cache"
                )
        labels = canonical["labels"].astype(np.int64, copy=True)
        loads = canonical["loads"].astype(np.int64, copy=True)
        record_ids = canonical["record_ids"].astype(np.int64, copy=True)
        starts = canonical["starts"].astype(np.int64, copy=True)
        measurements = raw["measurements"].astype(np.int64, copy=True)
        source_files = raw["source_files"].astype(str)

    count = len(labels)
    if not (
        len(loads) == len(record_ids) == len(starts) == len(measurements) == len(source_files)
    ):
        raise ValueError("Canonical and source metadata arrays have inconsistent lengths")

    rows: list[dict[str, Any]] = []
    for index in range(count):
        record_id = int(record_ids[index])
        load = int(loads[index])
        class_id = int(labels[index])
        bearing_id = record_to_bearing[record_id]
        meta = bearings_by_code.loc[bearing_id]
        measurement = int(measurements[index])
        source_file = Path(source_files[index]).name
        if not source_file:
            raise ValueError(f"Window {index} has no source recording filename")
        if int(meta["class_id"]) != class_id or str(meta["class_name"]) != class_names[class_id]:
            raise ValueError(f"Class metadata mismatch for {bearing_id}")
        condition = load_to_condition[load]
        rows.append(
            {
                "window_id": index,
                "sample_id": f"paderborn_window_{index:06d}",
                "recording_id": f"{bearing_id}__{condition}__m{measurement:02d}",
                "source_file": source_file,
                "measurement": measurement,
                "window_start": int(starts[index]),
                "window_end_exclusive": int(starts[index]) + int(
                    dataset_metadata["window_size"]
                ),
                "bearing_id": bearing_id,
                "bearing_record_id": record_id,
                "operating_condition": condition,
                "operating_condition_id": load,
                "fault_class": class_names[class_id],
                "fault_class_id": class_id,
                "damage_origin": str(meta["damage_origin"]),
                "damage_location": str(meta["fault_location"]),
                "damage_type": str(meta["damage_type"]),
                "damage_severity": int(meta["severity"]),
            }
        )
    samples = pd.DataFrame(rows)
    _validate_recording_provenance(samples, int(dataset_metadata["window_size"]))

    heldout_record_ids = tuple(
        sorted(int(value) for value in canonical_config["dataset"]["heldout_record_ids"])
    )
    if not heldout_record_ids:
        raise ValueError("Canonical configuration has no held-out bearings")
    unknown_records = set(heldout_record_ids) - set(record_to_bearing)
    if unknown_records:
        raise ValueError(f"Canonical held-out record IDs are unknown: {sorted(unknown_records)}")

    return LadderContext(
        root=root,
        config_path=config_path,
        config=config,
        canonical_config_path=canonical_config_path,
        canonical_config=canonical_config,
        canonical_results_path=canonical_results_path,
        cache_path=cache_path,
        raw_cache_path=raw_cache_path,
        output_dir=output_dir,
        dataset_metadata=dataset_metadata,
        samples=samples,
        bearings=bearings,
        record_to_bearing=record_to_bearing,
        bearing_to_record=bearing_to_record,
        condition_to_load=condition_to_load,
        load_to_condition=load_to_condition,
        class_names=class_names,
        heldout_record_ids=heldout_record_ids,
    )


def _validate_recording_provenance(samples: pd.DataFrame, window_size: int) -> None:
    for recording_id, group in samples.groupby("recording_id", sort=False):
        if group["source_file"].nunique() != 1:
            raise ValueError(f"Recording {recording_id} spans multiple source files")
        for column in (
            "bearing_id",
            "operating_condition",
            "fault_class",
            "measurement",
        ):
            if group[column].nunique() != 1:
                raise ValueError(f"Recording {recording_id} has inconsistent {column}")
        ordered = group.sort_values("window_start")
        starts = ordered["window_start"].to_numpy(dtype=np.int64)
        ends = starts + window_size
        if np.any(starts[1:] < ends[:-1]):
            raise ValueError(f"Recording {recording_id} contains overlapping windows")
    duplicate_sources = samples.loc[
        samples.duplicated(["source_file", "window_start"]), "recording_id"
    ]
    if not duplicate_sources.empty:
        raise ValueError(
            f"Duplicate source-window mappings found: {sorted(duplicate_sources.unique())}"
        )


def build_bearing_eligibility(context: LadderContext) -> pd.DataFrame:
    conditions = sorted(context.condition_to_load)
    measurements = sorted(int(value) for value in context.samples["measurement"].unique())
    heldout = set(context.heldout_bearings)
    rows: list[dict[str, Any]] = []
    for bearing_id, group in context.samples.groupby("bearing_id", sort=True):
        available = sorted(group["operating_condition"].unique())
        expected_recordings = len(available) * len(measurements)
        recording_count = int(group["recording_id"].nunique())
        first = group.iloc[0]
        rows.append(
            {
                "bearing_id": bearing_id,
                "fault_class": first["fault_class"],
                "damage_origin": first["damage_origin"],
                "damage_location": first["damage_location"],
                "damage_severity": int(first["damage_severity"]),
                "available_conditions": ";".join(available),
                "condition_count": len(available),
                "has_all_canonical_conditions": len(available) == len(conditions),
                "recording_count": recording_count,
                "expected_full_grid_recordings": expected_recordings,
                "missing_recording_count": expected_recordings - recording_count,
                "window_count": int(len(group)),
                "is_canonical_heldout": bearing_id in heldout,
                "eligible": bool(recording_count > 0),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No bearings are eligible")
    return frame


def metadata_schema_frame(context: LadderContext) -> pd.DataFrame:
    descriptions = {
        "window_id": "Canonical zero-based row index; retained for exact reuse.",
        "sample_id": "Stable ladder sample identifier.",
        "recording_id": "Physical measurement recording derived from bearing, condition, measurement.",
        "source_file": "Original Paderborn measurement filename.",
        "measurement": "Canonical measurement file number (1 or 2).",
        "window_start": "Half-open window start sample in the source recording.",
        "window_end_exclusive": "Half-open window end sample.",
        "bearing_id": "Physical bearing code.",
        "bearing_record_id": "Integer code used by the canonical cache.",
        "operating_condition": "Canonical operating-condition name.",
        "operating_condition_id": "Integer condition code used by the canonical cache.",
        "fault_class": "Four-class diagnosis label.",
        "fault_class_id": "Integer diagnosis label.",
        "damage_origin": "real, artificial, or none from the bearing manifest.",
        "damage_location": "Damage location from the bearing manifest.",
        "damage_type": "Damage mechanism from the bearing manifest.",
        "damage_severity": "Severity value from the bearing manifest.",
    }
    return pd.DataFrame(
        [
            {
                "field": column,
                "dtype": str(context.samples[column].dtype),
                "source": (
                    "raw source cache"
                    if column
                    in {
                        "source_file",
                        "measurement",
                        "window_start",
                        "recording_id",
                    }
                    else "canonical cache + bearing manifest"
                ),
                "description": descriptions[column],
            }
            for column in context.samples.columns
        ]
    )


def json_dumps(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
