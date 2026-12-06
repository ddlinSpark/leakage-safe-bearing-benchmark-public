"""Construct the four protocol splits without changing canonical manifests."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .constants import PROTOCOL_BY_ID
from .io import read_json
from .metadata import LadderContext


@dataclass(frozen=True)
class SplitPlan:
    protocol: str
    split_id: str
    condition_fold: int | None
    split_seed: int | None
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    train_conditions: tuple[int, ...]
    validation_conditions: tuple[int, ...]
    test_conditions: tuple[int, ...]
    held_out_bearings: tuple[str, ...]
    construction: str
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return PROTOCOL_BY_ID[self.protocol].label

    @property
    def held_out_condition(self) -> str | None:
        if len(self.test_conditions) != 1:
            return None
        return str(self.test_conditions[0])

    @property
    def split_hash(self) -> str:
        digest = hashlib.sha256()
        for name, values in (
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        ):
            digest.update(name.encode("ascii"))
            digest.update(np.asarray(values, dtype="<i8").tobytes())
        return digest.hexdigest()


def _condition_values(
    context: LadderContext,
    indices: np.ndarray,
) -> tuple[int, ...]:
    return tuple(
        sorted(
            int(value)
            for value in context.samples.iloc[indices]["operating_condition_id"].unique()
        )
    )


def _indices_for(
    samples: pd.DataFrame,
    *,
    load_values: set[int] | None = None,
    bearing_values: set[str] | None = None,
) -> np.ndarray:
    mask = np.ones(len(samples), dtype=bool)
    if load_values is not None:
        mask &= samples["operating_condition_id"].isin(load_values).to_numpy()
    if bearing_values is not None:
        mask &= samples["bearing_id"].isin(bearing_values).to_numpy()
    return np.flatnonzero(mask).astype(np.int64)


def stratified_recording_assignment(
    samples: pd.DataFrame,
    *,
    fractions: dict[str, float],
    split_seed: int,
) -> pd.DataFrame:
    """Assign whole recordings by class without splitting any recording."""

    required = {"train", "validation", "test"}
    if set(fractions) != required:
        raise ValueError(f"Exactly these split fractions are required: {sorted(required)}")
    if any(float(value) <= 0 for value in fractions.values()):
        raise ValueError("Every split fraction must be positive")
    if not np.isclose(sum(float(value) for value in fractions.values()), 1.0):
        raise ValueError("Split fractions must sum to one")

    recording_table = (
        samples[["recording_id", "fault_class_id"]]
        .drop_duplicates()
        .sort_values(["fault_class_id", "recording_id"])
        .reset_index(drop=True)
    )
    if recording_table["recording_id"].duplicated().any():
        raise ValueError("A recording maps to more than one fault class")

    assignments: dict[str, str] = {}
    for class_id, group in recording_table.groupby("fault_class_id", sort=True):
        recording_ids = group["recording_id"].tolist()
        count = len(recording_ids)
        if count < len(required):
            raise ValueError(
                f"Class {class_id} has only {count} recordings; at least {len(required)} "
                "are needed for stratified train/validation/test splits"
            )
        validation_count = max(
            1,
            int(np.floor(count * float(fractions["validation"]) + 0.5)),
        )
        test_count = max(
            1,
            int(np.floor(count * float(fractions["test"]) + 0.5)),
        )
        while validation_count + test_count >= count:
            if validation_count > test_count and validation_count > 1:
                validation_count -= 1
            elif test_count > 1:
                test_count -= 1
            else:
                raise ValueError(f"Cannot allocate class {class_id} across three splits")

        rng = np.random.default_rng(np.random.SeedSequence([int(split_seed), int(class_id)]))
        shuffled = list(rng.permutation(recording_ids))
        for recording_id in shuffled[:validation_count]:
            assignments[str(recording_id)] = "validation"
        for recording_id in shuffled[
            validation_count : validation_count + test_count
        ]:
            assignments[str(recording_id)] = "test"
        for recording_id in shuffled[validation_count + test_count :]:
            assignments[str(recording_id)] = "train"

    result = recording_table.copy()
    result["split"] = result["recording_id"].map(assignments)
    if result["split"].isna().any():
        raise ValueError("At least one recording was not assigned to a split")
    return result


def build_p1_plans(context: LadderContext) -> list[SplitPlan]:
    fractions = {
        key: float(value)
        for key, value in context.config["p1"]["fractions"].items()
    }
    split_seeds = [int(value) for value in context.config["p1"]["split_seeds"]]
    replicates = int(context.config["p1"]["split_replicates"])
    if len(split_seeds) != replicates:
        raise ValueError(
            "p1.split_seeds length must equal p1.split_replicates"
        )
    if len(set(split_seeds)) != len(split_seeds):
        raise ValueError("P1 split seeds must be unique")

    all_conditions = tuple(sorted(context.condition_to_load.values()))
    plans: list[SplitPlan] = []
    for replicate, split_seed in enumerate(split_seeds, start=1):
        assignment = stratified_recording_assignment(
            context.samples,
            fractions=fractions,
            split_seed=split_seed,
        )
        split_by_recording = dict(
            zip(
                assignment["recording_id"],
                assignment["split"],
                strict=True,
            )
        )
        membership = context.samples["recording_id"].map(split_by_recording)
        split_id = f"p1_split_{replicate}"
        plans.append(
            SplitPlan(
                protocol="P1",
                split_id=split_id,
                condition_fold=None,
                split_seed=split_seed,
                train=np.flatnonzero(membership.eq("train")).astype(np.int64),
                validation=np.flatnonzero(
                    membership.eq("validation")
                ).astype(np.int64),
                test=np.flatnonzero(membership.eq("test")).astype(np.int64),
                train_conditions=all_conditions,
                validation_conditions=all_conditions,
                test_conditions=all_conditions,
                held_out_bearings=(),
                construction=(
                    "Class-stratified random assignment of complete source "
                    "recordings using target fractions 70/15/15."
                ),
                provenance={
                    "split_replicate": replicate,
                    "target_fractions": fractions,
                    "grouping_field": "recording_id",
                    "stratification_field": "fault_class_id",
                },
            )
        )
    return plans


def build_p2_plan(context: LadderContext) -> SplitPlan:
    split_seed = int(context.config["p2"]["split_seed"])
    heldout_bearings = set(context.heldout_bearings)
    eligible = context.bearings.loc[context.bearings["bearing_code"].notna()].copy()
    candidates = eligible.loc[~eligible["bearing_code"].isin(heldout_bearings)]
    validation_bearings: set[str] = set()
    rng = np.random.default_rng(np.random.SeedSequence([split_seed, 2]))
    for class_id, group in candidates.groupby("class_id", sort=True):
        bearing_ids = sorted(group["bearing_code"].astype(str).tolist())
        if len(bearing_ids) < 2:
            raise ValueError(
                f"Cannot construct a bearing-disjoint development split for class {class_id}"
            )
        shuffled = list(rng.permutation(bearing_ids))
        validation_bearings.add(str(shuffled[0]))
    train_bearings = set(candidates["bearing_code"].astype(str)) - validation_bearings
    if not (train_bearings and validation_bearings and heldout_bearings):
        raise ValueError("P2 has an empty bearing partition")
    train = _indices_for(context.samples, bearing_values=train_bearings)
    validation = _indices_for(context.samples, bearing_values=validation_bearings)
    test = _indices_for(context.samples, bearing_values=heldout_bearings)
    all_conditions = tuple(sorted(context.condition_to_load.values()))
    return SplitPlan(
        protocol="P2",
        split_id="p2_canonical_bearing_holdout",
        condition_fold=None,
        split_seed=split_seed,
        train=train,
        validation=validation,
        test=test,
        train_conditions=_condition_values(context, train),
        validation_conditions=_condition_values(context, validation),
        test_conditions=_condition_values(context, test),
        held_out_bearings=tuple(sorted(heldout_bearings)),
        construction=(
            "Canonical held-out bearing identities form test. One remaining "
            "bearing per fault class is selected deterministically for validation; "
            "the other eligible bearings form train. All conditions are retained."
        ),
        provenance={
            "test_bearing_source": "canonical heldout_record_ids",
            "validation_bearing_selection": (
                "one seeded random bearing per class from canonical training candidates"
            ),
            "all_conditions": list(all_conditions),
            "validation_bearings": sorted(validation_bearings),
        },
    )


def _condition_partition(
    context: LadderContext,
    *,
    test_condition: int,
    bearing_values: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...], int]:
    all_conditions = sorted(int(value) for value in context.folds)
    if test_condition not in all_conditions:
        raise ValueError(
            f"Condition fold {test_condition} is not in canonical conditions {all_conditions}"
        )
    remaining = [value for value in all_conditions if value != test_condition]
    if len(remaining) < 2:
        raise ValueError("At least two development conditions are required")
    validation_condition = remaining[test_condition % len(remaining)]
    train_conditions = tuple(value for value in remaining if value != validation_condition)
    train = _indices_for(
        context.samples,
        load_values=set(train_conditions),
        bearing_values=bearing_values,
    )
    validation = _indices_for(
        context.samples,
        load_values={validation_condition},
        bearing_values=bearing_values,
    )
    test = _indices_for(
        context.samples,
        load_values={test_condition},
        bearing_values=bearing_values,
    )
    return train, validation, test, train_conditions, validation_condition


def build_p3_plans(context: LadderContext) -> list[SplitPlan]:
    plans: list[SplitPlan] = []
    for fold in context.folds:
        train, validation, test, train_conditions, validation_condition = (
            _condition_partition(context, test_condition=fold)
        )
        plans.append(
            SplitPlan(
                protocol="P3",
                split_id=f"p3_condition_fold_{fold}",
                condition_fold=fold,
                split_seed=None,
                train=train,
                validation=validation,
                test=test,
                train_conditions=train_conditions,
                validation_conditions=(validation_condition,),
                test_conditions=(fold,),
                held_out_bearings=(),
                construction=(
                    "One canonical condition is test; one development condition is "
                    "validation; the other two conditions are train. All bearings are eligible."
                ),
                provenance={
                    "condition_fold_source": "canonical_config.folds",
                    "validation_condition_source": (
                        "canonical load_fold_indices rule: remaining[fold % len(remaining)]"
                    ),
                },
            )
        )
    return plans


def _split_hash_sha(values: list[int]) -> str:
    array = np.asarray(values, dtype="<i8")
    return hashlib.sha256(array.tobytes()).hexdigest()


def _verify_canonical_fold(
    context: LadderContext,
    *,
    fold: int,
    plan: SplitPlan,
) -> dict[str, Any]:
    path = context.canonical_results_path.parent / "splits" / f"fold{fold}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Canonical P4 split manifest not found: {path}")
    manifest = read_json(path)
    heldout = [int(value) for value in manifest.get("heldout_record_ids", [])]
    if tuple(heldout) != context.heldout_record_ids:
        raise ValueError(f"Canonical fold {fold} uses a different held-out bearing set")
    if int(manifest["test_condition"]) != int(plan.test_conditions[0]):
        raise ValueError(f"Canonical fold {fold} test condition does not match its fold")
    if tuple(int(v) for v in manifest["train_conditions"]) != plan.train_conditions:
        raise ValueError(f"Canonical fold {fold} train conditions do not match the ladder")
    if int(manifest["validation_condition"]) != plan.validation_conditions[0]:
        raise ValueError(f"Canonical fold {fold} validation condition does not match")

    for name, actual in (
        ("train", plan.train),
        ("validation", plan.validation),
        ("test", plan.test),
    ):
        stored = [int(value) for value in manifest[name]["indices"]]
        if stored != actual.tolist():
            raise ValueError(f"Canonical fold {fold} {name} indices do not match")
        stored_hash = str(manifest[name]["indices_sha256"])
        if stored_hash != _split_hash_sha(stored):
            raise ValueError(f"Canonical fold {fold} {name} stored hash is invalid")
    return {
        "path": path.relative_to(context.root).as_posix(),
        "fold": fold,
        "heldout_record_ids": heldout,
        "test_condition": int(manifest["test_condition"]),
        "validation_condition": int(manifest["validation_condition"]),
        "train_conditions": list(plan.train_conditions),
    }


def build_p4_plans(context: LadderContext) -> list[SplitPlan]:
    heldout_bearings = set(context.heldout_bearings)
    heldout_records = set(context.heldout_record_ids)
    plans: list[SplitPlan] = []
    for fold in context.folds:
        train, validation, test, train_conditions, validation_condition = (
            _condition_partition(
                context,
                test_condition=fold,
                bearing_values=set(context.samples["bearing_id"].unique()) - heldout_bearings,
            )
        )
        # The canonical test contains only the held-out bearings at the test condition.
        test = _indices_for(
            context.samples,
            load_values={fold},
            bearing_values=heldout_bearings,
        )
        if set(context.samples.iloc[test]["bearing_record_id"].unique()) != heldout_records:
            raise ValueError("Canonical held-out records do not resolve to P4 test data")
        plan = SplitPlan(
            protocol="P4",
            split_id=f"p4_condition_fold_{fold}",
            condition_fold=fold,
            split_seed=None,
            train=train,
            validation=validation,
            test=test,
            train_conditions=train_conditions,
            validation_conditions=(validation_condition,),
            test_conditions=(fold,),
            held_out_bearings=tuple(sorted(heldout_bearings)),
            construction=(
                "Read-only reuse of the canonical joint unseen-bearing and "
                "unseen-condition fold."
            ),
            provenance={
                "construction_source": "results/splits/foldN.json",
                "read_only": True,
            },
        )
        plan.provenance["canonical_manifest"] = _verify_canonical_fold(
            context,
            fold=fold,
            plan=plan,
        )
        plans.append(plan)
    return plans


def _plan_sort_key(plan: SplitPlan) -> tuple[int, str]:
    return (int(plan.protocol[1:]), plan.split_id)


def build_protocol_plans(context: LadderContext) -> list[SplitPlan]:
    models = set(context.models)
    if models != {"raw_cnn", "cwt_cnn", "cwt_gru"}:
        raise ValueError(
            "Protocol ladder v1 must contain exactly raw_cnn, cwt_cnn, and cwt_gru"
        )
    if len(context.model_seeds) != 5:
        raise ValueError(
            f"Canonical seed registry must contain five model seeds, found {context.model_seeds}"
        )
    if set(context.folds) != set(context.condition_to_load.values()):
        raise ValueError("Canonical folds must cover each operating condition exactly once")
    p1_seeds = [int(value) for value in context.config["p1"]["split_seeds"]]
    if not set(p1_seeds).issubset(set(context.model_seeds)):
        raise ValueError(
            "P1 split seeds must come from the existing canonical seed registry; "
            "they must not introduce new random seeds"
        )
    return sorted(
        [
            *build_p1_plans(context),
            build_p2_plan(context),
            *build_p3_plans(context),
            *build_p4_plans(context),
        ],
        key=_plan_sort_key,
    )
