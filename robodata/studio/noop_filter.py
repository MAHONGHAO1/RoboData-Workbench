"""Mid-episode no-op frame detection and deterministic export frame-picking (pure NumPy).

Supports Delta End-Effector (LIBERO / Bridge / RLDS) and Absolute Joint/Pose (SO-101 / ALOHA)
action spaces while preserving frames outside `[trim_in, trim_out]`, segment endpoints,
gripper actuation transitions, and splice continuity across slow position drifts.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .channel_semantics import fast_percentiles_pair
from .cohort_curation import (
    _arm_continuous_dims,
    _classify_episode_space,
    _detect_mat_gripper_dims,
    _extract_gripper_mask,
)
from .transforms import resample_indices

MID_NOOP_INFO_RATIO = 0.03
MID_NOOP_WARN_RATIO = 0.12
_GRIPPER_DELTA_EPS = 1e-3

__all__ = [
    "MID_NOOP_INFO_RATIO",
    "MID_NOOP_WARN_RATIO",
    "build_mid_noop_issue",
    "build_segment_pick_indices",
    "detect_mid_noop_mask",
]


def _coerce_2d(mat: np.ndarray | None) -> np.ndarray | None:
    if mat is None or not isinstance(mat, np.ndarray) or mat.size == 0:
        return None
    arr = np.asarray(mat, dtype=np.float64)
    arr = arr[:, None] if arr.ndim == 1 else (arr.reshape(arr.shape[0], -1) if arr.ndim > 2 else arr)
    return arr if (arr.shape[0] > 0 and arr.shape[1] > 0) else None


def _normalize_ep_meta(ep_meta: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(ep_meta, dict):
        return {}
    return ep_meta if "metrics" in ep_meta else ({"metrics": ep_meta} if "action_space" in ep_meta else ep_meta)


def _resolve_bounds(
    s_arr: np.ndarray | None,
    a_arr: np.ndarray | None,
    trim: list[int] | tuple[int, int] | None,
) -> tuple[int, int, int]:
    lengths = [int(m.shape[0]) for m in (s_arr, a_arr) if m is not None]
    if not lengths:
        return 0, 0, -1
    n = min(lengths)
    if trim is not None and len(trim) == 2:
        t_in = max(0, min(n - 1, int(trim[0])))
        return n, t_in, max(t_in, min(n - 1, int(trim[1])))
    return n, 0, n - 1


def _channel_spans(mat: np.ndarray) -> np.ndarray:
    raw_span = mat.max(axis=0) - mat.min(axis=0)
    if mat.shape[0] >= 10:
        p5, p95 = fast_percentiles_pair(mat, 5.0, 95.0)
        robust = p95 - p5
        raw_span = np.where(robust > 1e-5, robust, raw_span)
    return np.maximum(raw_span, 1e-4)


def _gripper_unchanged_interior(
    mat: np.ndarray | None,
    grip_dims: list[int],
    *,
    rel_eps: float | None,
    abs_eps: float,
) -> np.ndarray:
    n_int = max(0, (int(mat.shape[0]) - 2) if mat is not None else 0)
    if mat is None or not grip_dims or n_int == 0:
        return np.ones(n_int, dtype=bool)
    g = mat[:, grip_dims]
    thresh: np.ndarray | float = (
        abs_eps if rel_eps is None else np.maximum(rel_eps * (g.max(axis=0) - g.min(axis=0)), abs_eps)
    )
    return np.all(np.abs(g[1:-1] - g[:-2]) < thresh, axis=1)


def _find_true_runs(mask: np.ndarray, min_run: int) -> list[tuple[int, int]]:
    if mask.size == 0 or not bool(mask.any()):
        return []
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8, copy=False), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist()) if (int(e) - int(s) + 1) >= min_run]


def _delta_candidate_interior(
    a_act: np.ndarray | None,
    a_move_dims: list[int],
    a_grip_dims: list[int],
    grip_mask: np.ndarray,
    delta_eps: float,
) -> np.ndarray:
    if a_act is None or not a_move_dims or a_act.shape[0] < 3:
        return np.zeros(0, dtype=bool)
    quiet = np.max(np.abs(a_act[1:-1, a_move_dims]), axis=1) < delta_eps
    g_ok = _gripper_unchanged_interior(a_act, a_grip_dims, rel_eps=None, abs_eps=_GRIPPER_DELTA_EPS)
    return quiet & g_ok & (~grip_mask[1:-1])


def _position_candidate_interior(
    s_act: np.ndarray | None,
    a_act: np.ndarray | None,
    s_move_dims: list[int],
    a_move_dims: list[int],
    s_grip_dims: list[int],
    a_grip_dims: list[int],
    grip_mask: np.ndarray,
    abs_rel_eps: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if (s_act is None and a_act is None) or (s_act is not None and not s_move_dims) or (
        a_act is not None and not a_move_dims
    ):
        return np.zeros(0, dtype=bool), None, None
    m = int(s_act.shape[0]) if s_act is not None else int(a_act.shape[0])  # type: ignore[union-attr]
    if m < 3:
        return np.zeros(0, dtype=bool), None, None

    quiet = np.ones(m - 2, dtype=bool)
    guard_mat: np.ndarray | None = None
    guard_span: np.ndarray | None = None
    for mat, dims in ((s_act, s_move_dims), (a_act, a_move_dims)):
        if mat is None:
            continue
        sub = mat[:, dims]
        span = _channel_spans(sub)
        quiet &= np.max(np.abs(sub[1:-1] - sub[:-2]) / span, axis=1) < abs_rel_eps
        if guard_mat is None:
            guard_mat, guard_span = sub, span

    g_ok = ~grip_mask[1:-1]
    for mat, g_dims in ((s_act, s_grip_dims), (a_act, a_grip_dims)):
        if mat is not None:
            g_ok &= _gripper_unchanged_interior(mat, g_dims, rel_eps=abs_rel_eps, abs_eps=_GRIPPER_DELTA_EPS)
    return quiet & g_ok, guard_mat, guard_span


def _empty_result(n: int, active_frames: int, space: str) -> dict[str, Any]:
    return {
        "space": space,
        "keep_mask": np.ones(n, dtype=bool),
        "dropped_count": 0,
        "active_frames": active_frames,
        "mid_noop_ratio": 0.0,
        "spans": [],
    }


def detect_mid_noop_mask(
    state: np.ndarray | None,
    action: np.ndarray | None,
    *,
    ep_meta: dict[str, Any] | None = None,
    feature_names: list[str] | None = None,
    fps: float = 30.0,
    trim: list[int] | tuple[int, int] | None = None,
    delta_eps: float = 1e-4,
    abs_rel_eps: float = 0.005,
    max_splice_drift_rel: float = 0.02,
    min_run: int = 2,
) -> dict[str, Any]:
    """Detect contiguous mid-episode no-op runs strictly inside `(trim_in, trim_out)`."""
    meta = _normalize_ep_meta(ep_meta)
    declared = str((meta.get("metrics") or {}).get("action_space") or "unknown")
    s_arr, a_arr = _coerce_2d(state), _coerce_2d(action)
    n, t_in, t_out = _resolve_bounds(s_arr, a_arr, trim)
    active_frames = max(0, t_out - t_in + 1) if n > 0 else 0
    min_run_i = max(1, int(min_run))
    if n == 0 or active_frames < max(4, min_run_i + 2):
        return _empty_result(n, active_frames, declared)

    s_act = s_arr[t_in : t_out + 1] if s_arr is not None else None
    a_act = a_arr[t_in : t_out + 1] if a_arr is not None else None
    if (s_act is not None and not np.isfinite(s_act).all()) or (a_act is not None and not np.isfinite(a_act).all()):
        return _empty_result(n, active_frames, declared)

    s_dims = _arm_continuous_dims(s_act, feature_names) if s_act is not None else []
    a_dims = _arm_continuous_dims(a_act, feature_names) if a_act is not None else []
    space = _classify_episode_space(meta, s_act, a_act, s_dims, a_dims)
    s_grip = _detect_mat_gripper_dims(s_act, feature_names) if s_act is not None else []
    a_grip = _detect_mat_gripper_dims(a_act, feature_names) if a_act is not None else []
    s_move = [d for d in s_dims if d not in set(s_grip)]
    a_move = [d for d in a_dims if d not in set(a_grip)]
    grip_mask = _extract_gripper_mask(
        None if space == "delta" else s_act,
        a_act,
        feature_names,
        max(1.0, float(fps or 30.0)),
        active_frames,
    )

    guard_mat: np.ndarray | None = None
    guard_span: np.ndarray | None = None
    if space == "delta":
        cand_int = _delta_candidate_interior(a_act, a_move, a_grip, grip_mask, max(0.0, float(delta_eps)))
    elif space == "position":
        cand_int, guard_mat, guard_span = _position_candidate_interior(
            s_act, a_act, s_move, a_move, s_grip, a_grip, grip_mask, max(0.0, float(abs_rel_eps))
        )
    else:
        return _empty_result(n, active_frames, space)

    if cand_int.size != active_frames - 2 or not bool(cand_int.any()):
        return _empty_result(n, active_frames, space)

    cand_full = np.zeros(active_frames, dtype=bool)
    cand_full[1:-1] = cand_int
    runs = _find_true_runs(cand_full, min_run_i)
    if not runs:
        return _empty_result(n, active_frames, space)

    keep_mask = np.ones(n, dtype=bool)
    spans: list[list[int]] = []
    max_drift = max(0.0, float(max_splice_drift_rel))
    for r0, r1 in runs:
        if guard_mat is not None and guard_span is not None:
            if float(np.max(np.abs(guard_mat[r1 + 1] - guard_mat[r0 - 1]) / guard_span)) > max_drift:
                continue
        g0, g1 = t_in + r0, t_in + r1
        keep_mask[g0 : g1 + 1] = False
        spans.append([g0, g1])

    dropped = int((~keep_mask).sum())
    return {
        "space": space,
        "keep_mask": keep_mask,
        "dropped_count": dropped,
        "active_frames": active_frames,
        "mid_noop_ratio": round(float(dropped) / float(active_frames), 6) if active_frames > 0 else 0.0,
        "spans": spans,
    }


def build_segment_pick_indices(
    c_in: int,
    c_out: int,
    *,
    keep_mask_full: np.ndarray | None,
    src_fps: float,
    target_fps: float | None,
) -> np.ndarray:
    """Return monotonic 0-based `int64` frame indices relative to `c_in` after no-op pruning & FPS resampling."""
    c_in_i, c_out_i = int(c_in), int(c_out)
    seg_len = c_out_i - c_in_i + 1
    if seg_len <= 0:
        return np.zeros(0, dtype=np.int64)

    if keep_mask_full is None:
        kept = np.arange(seg_len, dtype=np.int64)
    else:
        mask = np.asarray(keep_mask_full, dtype=bool).reshape(-1)
        seg_mask = np.ones(seg_len, dtype=bool)
        lo, hi = max(0, c_in_i), min(int(mask.size) - 1, c_out_i)
        if lo <= hi:
            seg_mask[lo - c_in_i : hi - c_in_i + 1] = mask[lo : hi + 1]
        kept = np.flatnonzero(seg_mask).astype(np.int64)
        if kept.size == 0:
            kept = np.array([0], dtype=np.int64)

    res_idx = resample_indices(int(kept.size), src_fps, target_fps)
    return np.asarray(kept[res_idx], dtype=np.int64)


def build_mid_noop_issue(result: dict[str, Any]) -> dict[str, Any] | None:
    """Build a bilingual Studio issue dict for mid-episode no-op frames, or None below 3%."""
    if not isinstance(result, dict):
        return None
    dropped = int(result.get("dropped_count") or 0)
    active_frames = int(result.get("active_frames") or 0)
    raw_ratio = result.get("mid_noop_ratio")
    ratio = float(raw_ratio) if raw_ratio is not None else (float(dropped) / float(active_frames) if active_frames > 0 else 0.0)
    if not math.isfinite(ratio) or dropped <= 0 or ratio < MID_NOOP_INFO_RATIO:
        return None

    spans = [[int(s[0]), int(s[1])] for s in (result.get("spans") or ()) if len(s) == 2]
    pct, n_spans = ratio * 100.0, len(spans)
    if ratio >= MID_NOOP_WARN_RATIO:
        severity = "warning"
        msg_zh = f"轨中检测到 {dropped} 帧无动作冗余（占比 {pct:.1f}%，共 {n_spans} 段），建议导出时开启去无动作帧"
        msg_en = f"Detected {dropped} mid-episode no-op frames ({pct:.1f}% across {n_spans} span(s)); enable prune_noops on export"
    else:
        severity = "info"
        msg_zh = f"轨中含少量无动作冗余 {dropped} 帧（占比 {pct:.1f}%，共 {n_spans} 段，不扣健康分）"
        msg_en = f"{dropped} minor mid-episode no-op frames ({pct:.1f}% across {n_spans} span(s), zero score penalty)"

    return {
        "rule": "mid_noop_frames",
        "label": "轨中无动作冗余帧",
        "label_en": "Mid-episode No-op Frames",
        "severity": severity,
        "message": f"{msg_zh} / {msg_en}",
        "message_zh": msg_zh,
        "message_en": msg_en,
        "frame_index": spans[0][0] if spans else None,
        "timestamp": None,
        "evidence": {
            "space": str(result.get("space") or "unknown"),
            "dropped_count": dropped,
            "active_frames": active_frames,
            "mid_noop_ratio": round(ratio, 6),
            "span_count": n_spans,
            "spans": spans,
        },
    }
