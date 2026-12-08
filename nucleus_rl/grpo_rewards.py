"""Reward components and group advantages for GRPO from an SFT policy.

Every component lies in [0, 1] and is zero for an unparsable completion. The
training reward is a weighted sum chosen on the command line, e.g.
``format=1,pq=1``. Instance maps and raw masks are in original crop pixels.

``wpq`` is PQ with its false-positive and false-negative weights exposed:
sum of matched IoU / (TP + w_fp*FP + w_fn*FN), same IoU > 0.5 matching. At
w_fp = w_fn = 0.5 it equals ``pq`` exactly; w_fn > w_fp favours recall.

``obj`` is per-object credit: sum of matched IoU minus lambda per false positive,
(sum IoU - lambda*FP + lambda*M) / (G + lambda*M), with G ground-truth nuclei and
M the object cap. FP is capped at M, so the value lies in [0, 1], and within one
image (fixed G and M) it is an affine map of sum IoU - lambda*FP, which GRPO's
group-normalized advantages do not see. An extra box therefore pays off when its
chance of a match exceeds about lambda / (IoU + lambda); unlike PQ, a missed
nucleus costs nothing beyond the credit it did not earn, and a valid empty answer
scores lambda*M / (G + lambda*M), never below a box-filled answer that is all wrong.

Near-miss forgiveness (``obj_forgive_iou`` = t, off by default) changes only obj.
After the IoU > 0.5 matching, unmatched predictions and still-unmatched GT nuclei
are paired one-to-one, greedily by mask IoU, among pairs with IoU >= t, i.e. up to
and including 0.5, which is not a match. A paired prediction is not a false
positive and earns nothing. A duplicate box on a matched nucleus, or a second near
miss on one nucleus, still costs lambda. The forgiven counts (OBJ_FORGIVEN_KEYS:
total, IoU below 0.4, IoU 0.4 and up) are then added to the components dict; they
are diagnostics, not reward components.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from nucleus_rl.ablation_metrics import duplicate_metrics
from nucleus_rl.rewards import foreground_iou, instance_ious, instance_metrics

COMPONENTS = ("format", "fg_iou", "pq", "count", "separation", "wpq", "obj")
PQ_ERROR_WEIGHT = 0.5  # the FP and FN weight inside standard PQ
OBJ_FP_WEIGHT = 0.5  # default lambda of the obj reward
OBJ_CAP = 8  # default M of the obj reward (the runner passes --max-objects)
MATCH_IOU = 0.5  # instance_metrics matches at IoU > 0.5
OBJ_FORGIVEN_SPLIT = 0.4  # the forgiven counts are split into IoU [t, 0.4) and [0.4, 0.5]
OBJ_FORGIVEN_KEYS = ("obj_forgiven", "obj_forgiven_iou_lt40", "obj_forgiven_iou_ge40")


def parse_reward_spec(spec: str) -> dict[str, float]:
    """Parse ``name=weight`` pairs; unknown names, duplicates and all-zero specs fail."""
    weights: dict[str, float] = {}
    for item in (part.strip() for part in str(spec).split(",")):
        if not item:
            continue
        name, separator, value = item.partition("=")
        name = name.strip()
        if not separator or name not in COMPONENTS:
            raise ValueError(f"Reward items must be name=weight with name in {COMPONENTS}: {item!r}")
        if name in weights:
            raise ValueError(f"Duplicate reward component: {name}")
        weight = float(value)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"Reward weight must be finite and nonnegative: {item!r}")
        weights[name] = weight
    if not weights or not any(weights.values()):
        raise ValueError("At least one reward component needs a positive weight")
    return weights


def merge_extras(raw_masks: Any, reference: Any, coverage: float = 0.5) -> int:
    """Count extra nuclei swallowed by single masks.

    A raw mask "covers" a reference instance when it contains at least
    ``coverage`` of that instance's pixels; a mask covering k instances adds k-1.
    """
    gt = np.asarray(reference)
    masks = np.asarray(raw_masks, dtype=bool)
    if masks.size == 0:
        return 0
    if masks.ndim != 3 or masks.shape[1:] != gt.shape:
        raise ValueError("raw_masks must have shape (N,H,W) matching reference")
    extras = 0
    gt_ids = np.unique(gt[gt > 0])
    areas = {int(gt_id): int(np.count_nonzero(gt == gt_id)) for gt_id in gt_ids}
    for mask in masks:
        if not mask.any():
            continue
        inside, counts = np.unique(gt[mask & (gt > 0)], return_counts=True)
        covered = sum(count >= coverage * areas[int(gt_id)] for gt_id, count in zip(inside, counts))
        extras += max(int(covered) - 1, 0)
    return extras


def check_wpq_weights(fp_weight: float, fn_weight: float) -> None:
    for name, weight in (("wpq FP weight", fp_weight), ("wpq FN weight", fn_weight)):
        if isinstance(weight, bool) or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"{name} must be finite and positive: {weight!r}")


def weighted_pq(metrics: Mapping[str, Any], fp_weight: float = PQ_ERROR_WEIGHT,
                fn_weight: float = PQ_ERROR_WEIGHT) -> float:
    """Re-weight ``instance_metrics`` PQ: matched IoU / (TP + fp_weight*FP + fn_weight*FN).

    Matched IoU sum = pq * standard denominator, so the result is pq rescaled by
    the ratio of denominators; the ratio is exactly 1.0 at the standard weights.
    Both denominators are zero only when prediction and reference are both
    empty, where PQ is 1 and so is this.
    """
    check_wpq_weights(fp_weight, fn_weight)
    tp, fp, fn = metrics["tp"], metrics["fp"], metrics["fn"]
    standard = tp + PQ_ERROR_WEIGHT * fp + PQ_ERROR_WEIGHT * fn
    weighted = tp + fp_weight * fp + fn_weight * fn
    if not weighted:
        return float(metrics["pq"])
    return float(metrics["pq"]) * (standard / weighted)


def check_obj_settings(fp_weight: float, cap: int, forgive_iou: float | None = None) -> None:
    if isinstance(fp_weight, bool) or not math.isfinite(fp_weight) or fp_weight <= 0:
        raise ValueError(f"obj FP weight (lambda) must be finite and positive: {fp_weight!r}")
    if isinstance(cap, bool) or int(cap) != cap or cap < 1:
        raise ValueError(f"obj object cap must be a positive integer: {cap!r}")
    if forgive_iou is not None and (isinstance(forgive_iou, bool) or not 0 < forgive_iou < MATCH_IOU):
        raise ValueError(f"obj forgiveness IoU must lie in (0, {MATCH_IOU}): {forgive_iou!r}")


def forgiven_near_misses(ious: Any, threshold: float) -> list[float]:
    """IoUs of the near misses obj forgives, paired greedily one-to-one, highest IoU first.

    ``ious`` is instance_ious (predictions x GT). Rows and columns in an IoU > 0.5 match
    are out; any other pair with IoU >= threshold may pair. Each row and column pairs at
    most once, so one nucleus forgives one box. Ties go to the lower row, then column.
    """
    ious = np.asarray(ious, dtype=float)
    matched = ious > MATCH_IOU
    candidates = (ious >= threshold) & ~matched.any(axis=1)[:, None] & ~matched.any(axis=0)[None, :]
    rows, cols = np.nonzero(candidates)
    used_rows, used_cols, forgiven = set(), set(), []
    for index in np.argsort(-ious[rows, cols], kind="stable"):
        row, col = int(rows[index]), int(cols[index])
        if row not in used_rows and col not in used_cols:
            used_rows.add(row)
            used_cols.add(col)
            forgiven.append(float(ious[row, col]))
    return forgiven


def forgiven_counts(forgiven: Sequence[float]) -> dict[str, int]:
    """Forgiven near misses in total and by IoU band, keyed by OBJ_FORGIVEN_KEYS."""
    low = int(sum(iou < OBJ_FORGIVEN_SPLIT for iou in forgiven))
    return dict(zip(OBJ_FORGIVEN_KEYS, (len(forgiven), low, len(forgiven) - low)))


def object_credit(metrics: Mapping[str, Any], fp_weight: float = OBJ_FP_WEIGHT, cap: int = OBJ_CAP,
                  forgiven: int = 0) -> float:
    """(sum matched IoU - lambda*min(FP - forgiven, M) + lambda*M) / (G + lambda*M), in [0, 1].

    ``forgiven`` near misses (forgiven_near_misses) leave the FP count; being unmatched, they earn no IoU.
    """
    check_obj_settings(fp_weight, cap)
    tp, fp, fn = metrics["tp"], metrics["fp"], metrics["fn"]
    if isinstance(forgiven, bool) or int(forgiven) != forgiven or not 0 <= forgiven <= fp:
        raise ValueError(f"Forgiven near misses must be an integer from 0 to FP={fp}: {forgiven!r}")
    standard = tp + PQ_ERROR_WEIGHT * fp + PQ_ERROR_WEIGHT * fn
    matched_iou = float(metrics["pq"]) * standard if standard else 0.0
    offset = fp_weight * cap
    return (matched_iou - fp_weight * min(fp - forgiven, cap) + offset) / (metrics["gt_count"] + offset)


def reward_components(valid: bool, object_count: int, instances: Any, raw_masks: Any,
                      reference: Any, wpq_fp_weight: float = PQ_ERROR_WEIGHT,
                      wpq_fn_weight: float = PQ_ERROR_WEIGHT, obj_fp_weight: float = OBJ_FP_WEIGHT,
                      obj_cap: int = OBJ_CAP, obj_forgive_iou: float | None = None) -> dict[str, float]:
    """All components for one completion. Invalid answers earn nothing; a valid empty answer
    earns only format and the obj credit of an answer with no boxes. With obj_forgive_iou set,
    obj forgives near misses and the dict also holds the forgiven counts (zero without boxes)."""
    check_wpq_weights(wpq_fp_weight, wpq_fn_weight)
    check_obj_settings(obj_fp_weight, obj_cap, obj_forgive_iou)
    if not valid or object_count == 0:
        out = {name: (1.0 if name == "format" and valid else 0.0) for name in COMPONENTS}
        if valid:
            gt_count = int(np.count_nonzero(np.unique(np.asarray(reference))))
            out["obj"] = object_credit({"tp": 0, "fp": 0, "fn": gt_count, "pq": 0.0, "gt_count": gt_count},
                                       obj_fp_weight, obj_cap)
        if obj_forgive_iou is not None:
            out.update(forgiven_counts([]))
        return out
    metrics = instance_metrics(instances, reference)
    forgiven = ([] if obj_forgive_iou is None
                else forgiven_near_misses(instance_ious(instances, reference), obj_forgive_iou))
    duplicates = duplicate_metrics(raw_masks, reference)["same_gt_duplicate_count"]
    mistakes = duplicates + merge_extras(raw_masks, reference)
    raw_count = max(len(np.asarray(raw_masks)), 1)
    gt_count = metrics["gt_count"]
    out = {
        "format": 1.0,
        "fg_iou": float(foreground_iou(instances, reference)),
        "pq": float(metrics["pq"]),
        "count": 1.0 - min(abs(metrics["pred_count"] - gt_count) / max(gt_count, 1), 1.0),
        "separation": max(0.0, 1.0 - mistakes / raw_count),
        "wpq": weighted_pq(metrics, wpq_fp_weight, wpq_fn_weight),
        "obj": object_credit(metrics, obj_fp_weight, obj_cap, len(forgiven)),
    }
    if obj_forgive_iou is not None:
        out.update(forgiven_counts(forgiven))
    return out


def total_reward(components: Mapping[str, float], weights: Mapping[str, float]) -> float:
    return float(sum(weight * components[name] for name, weight in weights.items()))


def group_advantages(rewards: Sequence[float], epsilon: float = 1e-4) -> list[float]:
    """GRPO advantages: reward minus group mean, divided by population std."""
    values = np.asarray(rewards, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("Group advantages need at least two finite rewards")
    spread = float(values.std())
    if spread < 1e-8:
        return [0.0] * len(values)
    return ((values - values.mean()) / (spread + epsilon)).tolist()


def completion_lengths(token_rows: Iterable[Sequence[int]], eos_ids: Iterable[int]) -> list[tuple[int, bool]]:
    """Tokens to train on per sampled row, through the first end token.

    Returns (length, finished). Rows without an end token keep every sampled
    token and are reported as unfinished (truncated at the token limit).
    """
    stops = set(int(token) for token in eos_ids)
    result = []
    for row in token_rows:
        row = list(row)
        end = next((index for index, token in enumerate(row) if int(token) in stops), None)
        result.append((end + 1, True) if end is not None else (len(row), False))
    return result
