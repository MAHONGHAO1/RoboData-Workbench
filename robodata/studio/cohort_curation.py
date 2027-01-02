"""Layer-3 Coverage-Preserving Cohort Curation (CPCC) engine (pure NumPy, zero-label).

Computes five unsupervised, scale-free cohort signals for absolute-position and Delta-EEF
action spaces (`mid_hesitation_ratio`, `path_excess_ratio`, `smoothness_z`,
`conflict_culpability`, `cell_footprint`) and maximizes:
    Gain(e | S) = q_hat(e) - conflict_weight * c(e | S) + coverage_weight * delta_cov_8x8(e | S)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .channel_semantics import classify_channels, fast_percentiles_pair
from .dataset_toxicity import _GRID_SIZE, _active_continuous_dims, _pick_2d_projection, _slice_mat
from .outcome_triage import _is_cartesian_pos_name, _is_explicit_non_gripper_name
from .physics_qc import compute_sparc_and_ldj

_GRIPPER_TOKENS = ("gripper", "finger", "jaw", "claw", "hand", "pinch")
_DELTA_SKIP_RULES = frozenset({
    "high_action_jerk", "state_action_lag", "action_tracking_stall", "joint_limit_saturation",
})


def _select_translation_subdims(s_dims: list[int], feature_names: list[str] | None, common_d: int) -> tuple[list[int], bool]:
    """Return (local_indices, is_isotropic_cartesian) inside `pos[:, :common_d]`."""
    if not feature_names or not s_dims or common_d <= 0:
        return list(range(common_d)), False
    local_pos = [
        loc_i for loc_i, orig_d in enumerate(s_dims[:common_d])
        if orig_d < len(feature_names) and _is_cartesian_pos_name(str(feature_names[orig_d]))
    ]
    return (local_pos, True) if len(local_pos) >= 2 else (list(range(common_d)), False)


def _robust_zscores(values: np.ndarray, *, min_scale: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr)
    med = float(np.median(arr))
    mad = 1.4826 * float(np.median(np.abs(arr - med)))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    scale = max(float(min_scale), mad, 0.5 * float(q75 - q25) / 1.349, 0.25 * float(np.std(arr)), 1e-6)
    return np.clip((arr - med) / scale, -4.0, 4.0)


def _detect_mat_gripper_dims(mat: np.ndarray, feature_names: list[str] | None) -> list[int]:
    if mat.ndim != 2 or mat.shape[0] < 4 or mat.shape[1] == 0:
        return []
    n_dims, names = int(mat.shape[1]), feature_names or []
    named = [d for d in range(min(n_dims, len(names))) if any(t in str(names[d]).lower() for t in _GRIPPER_TOKENS)]
    found = sorted(set(named) | {int(d) for d in (classify_channels(mat, names).get("discrete_dims") or ())})
    if found or n_dims not in (6, 7, 8, 14, 16):
        return found
    for d in ([n_dims // 2 - 1, n_dims - 1] if n_dims in (14, 16) else [n_dims - 1]):
        if d < len(names) and _is_explicit_non_gripper_name(str(names[d])):
            continue
        col = mat[:, d].astype(np.float64, copy=False)
        lo, hi = float(np.min(col)), float(np.max(col))
        if hi - lo > 0.05 and float((((col - lo) / (hi - lo) <= 0.25) | ((col - lo) / (hi - lo) >= 0.75)).mean()) >= 0.55:
            found.append(d)
    return sorted(set(found))


def _extract_gripper_mask(
    s_mat: np.ndarray | None, a_mat: np.ndarray | None, feature_names: list[str] | None, fps: float, n_steps: int,
) -> np.ndarray:
    mask, events = np.zeros(max(1, n_steps), dtype=bool), np.zeros(max(1, n_steps), dtype=bool)
    for mat in (s_mat, a_mat):
        if mat is None or mat.ndim != 2 or mat.shape[0] < 4 or not np.isfinite(mat).all():
            continue
        for d in _detect_mat_gripper_dims(mat, feature_names):
            col = mat[:, d].astype(np.float64, copy=False)
            span = float(np.max(col) - np.min(col))
            if span > 1e-4:
                hit = np.abs(np.diff(col)) >= max(0.08 * span, 0.02)
                events[: min(hit.size, events.size)] |= hit[: min(hit.size, events.size)]
    idx_hits = np.flatnonzero(events).tolist()
    for pad in (max(2, int(round(max(1.0, fps) * 0.20))), 1):
        if not idx_hits:
            break
        mask[:] = False
        for idx in idx_hits:
            mask[max(0, idx - pad) : min(mask.size, idx + pad + 1)] = True
        if float(mask.mean()) <= 0.45:
            break
    return mask


def _mean_col_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape[0] < 6 or a.shape != b.shape or a.shape[1] == 0:
        return 0.0
    ac, bc = a - a.mean(axis=0, keepdims=True), b - b.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.sum(ac * ac, axis=0) * np.sum(bc * bc, axis=0))
    valid = denom > 1e-8
    return float(np.mean(np.sum(ac[:, valid] * bc[:, valid], axis=0) / denom[valid])) if bool(valid.any()) else 0.0


def _arm_continuous_dims(mat: np.ndarray, feature_names: list[str] | None) -> list[int]:
    if mat.ndim != 2 or mat.shape[0] < 4 or mat.shape[1] == 0 or not np.isfinite(mat).all():
        return []
    sem = classify_channels(mat, feature_names)
    base_skip = set(sem.get("discrete_dims") or ()) | set(sem.get("quat_dims") or ())
    skip = base_skip | set(_detect_mat_gripper_dims(mat, feature_names))
    spans = mat.max(axis=0) - mat.min(axis=0)
    return [d for d in range(mat.shape[1]) if d not in skip and float(spans[d]) > 1e-5] or [
        d for d in range(mat.shape[1]) if d not in base_skip and float(spans[d]) > 1e-5
    ]


def _classify_episode_space(
    ep: dict[str, Any], s_mat: np.ndarray | None, a_mat: np.ndarray | None, s_dims: list[int], a_dims: list[int],
) -> str:
    declared = str((ep.get("metrics") or {}).get("action_space") or "unknown")
    if declared == "delta":
        return "delta"
    if a_mat is None or not a_dims or a_mat.shape[0] < 8:
        return "position" if (s_mat is not None and s_dims) else declared
    if s_mat is not None and s_dims and s_mat.shape[0] >= 8:
        shared = sorted(set(s_dims) & set(a_dims)) if s_mat.shape == a_mat.shape else []
        if shared:
            sc, ac = s_mat[:, shared].astype(np.float64, copy=False), a_mat[:, shared].astype(np.float64, copy=False)
            rel_err = float(np.median(np.median(np.abs(ac - sc), axis=0) / np.maximum(sc.max(axis=0) - sc.min(axis=0), 1e-4)))
            if rel_err < 0.40 and _mean_col_corr(sc, ac) > 0.55:
                return "position"
        return "delta"
    a64 = a_mat[:, a_dims].astype(np.float64, copy=False)
    step_a = float(np.median(np.median(np.abs(np.diff(a64, axis=0)), axis=0) / np.maximum(a64.max(axis=0) - a64.min(axis=0), 1e-4)))
    zero_ends = float(np.median(np.max(np.abs(a64[[0, -1]]), axis=0) / np.maximum(np.max(np.abs(a64), axis=0), 1e-6))) < 0.08
    return "delta" if (_mean_col_corr(a64[:-1], a64[1:]) < 0.88 or step_a > 0.10 or zero_ends) else "position"


def _extract_episode_kinematics(
    ep: dict[str, Any], pair: tuple[np.ndarray | None, np.ndarray | None],
    trim: list[int] | tuple[int, int] | None, feature_names: list[str] | None,
) -> dict[str, Any]:
    s, a = _slice_mat(pair[0], trim), _slice_mat(pair[1], trim)
    s = s if (s is not None and np.isfinite(s).all()) else None
    a = a if (a is not None and np.isfinite(a).all()) else None
    s_dims, a_dims = (_arm_continuous_dims(s, feature_names) if s is not None else []), (_arm_continuous_dims(a, feature_names) if a is not None else [])
    space = _classify_episode_space(ep, s, a, s_dims, a_dims)
    pos = vel = cov_mat = None
    if s is not None and s_dims and s.shape[0] >= 4:
        pos = s[:, s_dims].astype(np.float64, copy=False)
        vel, cov_mat = np.diff(pos, axis=0), s.astype(np.float64, copy=False)
    elif a is not None and a_dims and a.shape[0] >= 4:
        a_sub = a[:, a_dims].astype(np.float64, copy=False)
        if space == "delta":
            vel = a_sub
            pos = cov_mat = np.vstack([np.zeros((1, a_sub.shape[1]), dtype=np.float64), np.cumsum(a_sub, axis=0)])
        else:
            pos, vel, cov_mat = a_sub, np.diff(a_sub, axis=0), a.astype(np.float64, copy=False)
    return {"space": space, "s": s, "a": a, "pos": pos, "vel": vel, "cov_mat": cov_mat, "pos_dims": s_dims if (s is not None and s_dims and s.shape[0] >= 4) else a_dims, "trimmed": bool(trim)}


def _compute_cell_footprints(cov_mats: list[tuple[int, np.ndarray]], feature_names: list[str] | None) -> tuple[dict[int, list[int]], str]:
    common_d = min((int(m.shape[1]) for _, m in cov_mats), default=0)
    if not cov_mats or common_d <= 0:
        return {}, "pca_2d"
    chunks, lens, starts, ends = [], [], [], []
    for _, mat in cov_mats:
        sub = mat[:, :common_d]
        picks = np.linspace(0, sub.shape[0] - 1, min(8, sub.shape[0])).round().astype(int)
        chunks.append(sub[picks]); lens.append(int(picks.size))
        starts.append(np.mean(sub[: min(3, sub.shape[0])], axis=0)); ends.append(np.mean(sub[-min(3, sub.shape[0]) :], axis=0))
    n_samp, all_pts = sum(lens), np.vstack([*chunks, np.vstack(starts), np.vstack(ends)])
    dims = _active_continuous_dims(all_pts[:n_samp], feature_names)
    if not dims:
        return {}, "pca_2d"
    proj, mode, _ = _pick_2d_projection(all_pts, dims, feature_names)
    u = np.clip((proj[:n_samp] - np.min(proj, axis=0)) / np.maximum(np.max(proj, axis=0) - np.min(proj, axis=0), 1e-6), 0.0, 1.0)
    cells_all = (np.minimum(_GRID_SIZE - 1, (u[:, 1] * _GRID_SIZE).astype(int)) * _GRID_SIZE + np.minimum(_GRID_SIZE - 1, (u[:, 0] * _GRID_SIZE).astype(int))).tolist()
    footprints, cur = {}, 0
    for (ep_idx, _), length in zip(cov_mats, lens):
        footprints[ep_idx], cur = sorted(set(cells_all[cur : cur + length])), cur + length
    return footprints, mode


def _sustained_pause_fraction(speed: np.ndarray, grip_mask: np.ndarray, v_ref: float, fps: float) -> float:
    if speed.size < 4 or v_ref <= 1e-8:
        return 0.0
    pad_s = np.pad(speed, (1, 1), mode="edge")
    smooth_v = (pad_s[:-2] + pad_s[1:-1] + pad_s[2:]) / 3.0
    active_idx = np.flatnonzero(smooth_v >= 0.22 * v_ref)
    if active_idx.size < 2 or int(active_idx[-1]) - int(active_idx[0]) < 3:
        return 1.0
    a0, a1 = int(active_idx[0]), int(active_idx[-1])
    span_g = grip_mask[a0 : a1 + 1]
    non_grip = int((~span_g).sum())
    if non_grip <= 0:
        return 0.0
    edges = np.diff(np.concatenate(([0], ((smooth_v[a0 : a1 + 1] < 0.20 * v_ref) & (~span_g)).astype(np.int8), [0])))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return float(min(1.0, int(runs[runs >= max(3, int(round(max(1.0, fps) * 0.15)))].sum()) / max(1, non_grip)))


def _measure_task_cohort_kinematics(
    group: list[dict[str, Any]], kin_map: dict[int, dict[str, Any]], feature_names: list[str] | None, fps: float, cohort_space: str,
) -> dict[int, dict[str, Any]]:
    def _fopt(v: Any) -> float | None:
        return float(v) if (v is not None and not isinstance(v, bool) and math.isfinite(float(v))) else None

    valid_ids = [int(ep["episode_index"]) for ep in group if kin_map[int(ep["episode_index"])]["pos"] is not None]
    common_d, cohort_span, speeds_by_ep, v_ref = 0, np.ones(1), {}, 1.0
    aligned_pos: dict[int, np.ndarray] = {}
    aligned_vel: dict[int, np.ndarray] = {}
    aligned_dims: list[int] = []
    if valid_ids:
        # Align columns across the task cohort when all episodes share the same state matrix width
        can_align_raw = all(
            kin_map[i]["cov_mat"] is not None and kin_map[i]["s"] is not None and kin_map[i]["s"].shape[0] >= 4
            for i in valid_ids
        ) and len({int(kin_map[i]["cov_mat"].shape[1]) for i in valid_ids}) == 1
        if can_align_raw:
            union_dims = sorted({d for i in valid_ids for d in (kin_map[i].get("pos_dims") or ())})
            if union_dims:
                aligned_dims = union_dims
                for i in valid_ids:
                    mat_i = kin_map[i]["cov_mat"][:, union_dims]
                    aligned_pos[i] = mat_i
                    aligned_vel[i] = np.diff(mat_i, axis=0)
        if not aligned_pos:
            common_d = min(int(kin_map[i]["pos"].shape[1]) for i in valid_ids)
            aligned_dims = list(kin_map[valid_ids[0]].get("pos_dims") or range(common_d))[:common_d]
            for i in valid_ids:
                aligned_pos[i] = kin_map[i]["pos"][:, :common_d]
                aligned_vel[i] = kin_map[i]["vel"][:, :common_d]
        else:
            common_d = len(aligned_dims)
        spans = [
            np.maximum(p95 - p5, (p.max(axis=0) - p.min(axis=0)) * 0.25)
            for p in (aligned_pos[i] for i in valid_ids)
            for p5, p95 in (fast_percentiles_pair(p, 5.0, 95.0),)
        ]
        cohort_span = np.maximum(np.median(np.vstack(spans), axis=0), 1e-4)
        speeds_by_ep = {i: np.linalg.norm(aligned_vel[i] / cohort_span, axis=1) / math.sqrt(max(1, common_d)) for i in valid_ids}
        v_ref = max(float(np.median([float(np.percentile(speeds_by_ep[i], 75.0)) for i in valid_ids])), 1e-5)

    all_cached_pos = cohort_space == "position" and all(
        (not kin_map[i]["trimmed"]) and _fopt((ep.get("metrics") or {}).get("sparc_score")) is not None and _fopt((ep.get("metrics") or {}).get("ldj_score")) is not None
        for ep in group for i in (int(ep["episode_index"]),) if i in speeds_by_ep
    )
    recs: dict[int, dict[str, Any]] = {}
    for ep in group:
        idx, kin = int(ep["episode_index"]), kin_map[int(ep["episode_index"])]
        if idx not in speeds_by_ep or common_d <= 0:
            recs[idx] = {"valid": False, "hes": 0.0, "arc": 1.0, "tort": 1.0, "dur": float(max(1, int(ep.get("row_count") or 1))), "sparc": None, "ldj": None, "path_excess_ratio": 1.0, "z_hes": 0.0, "z_path": 0.0, "z_dur": 0.0, "z_term": 0.0, "smoothness_z": 0.0}
            continue
        sp, pos_n = speeds_by_ep[idx], aligned_pos[idx] / cohort_span
        arc = float(np.sum(sp))
        exc = max(float(np.linalg.norm(pos_n[-1] - pos_n[0])), float(np.max(np.linalg.norm(pos_n - pos_n[0], axis=1)))) / math.sqrt(common_d)
        src = (ep.get("metrics") or {}) if all_cached_pos else compute_sparc_and_ldj(aligned_pos[idx], fps)
        recs[idx] = {"valid": True, "hes": _sustained_pause_fraction(sp, _extract_gripper_mask(kin["s"], kin["a"], feature_names, fps, sp.size), v_ref, fps), "arc": arc, "tort": arc / max(exc, 0.15), "dur": float(sp.size), "sparc": _fopt(src.get("sparc_score")), "ldj": _fopt(src.get("ldj_score")), "z_dur": 0.0, "z_term": 0.0}

    if valid_ids:
        med_arc, med_tort, med_dur = max(float(np.median([recs[i]["arc"] for i in valid_ids])), 1e-4), max(float(np.median([recs[i]["tort"] for i in valid_ids])), 1e-4), max(float(np.median([recs[i]["dur"] for i in valid_ids])), 1.0)
        path_arr = np.asarray([0.35 * (recs[i]["arc"] / med_arc) + 0.25 * (recs[i]["tort"] / med_tort) + 0.40 * (recs[i]["dur"] / med_dur) for i in valid_ids])
        dur_arr = np.asarray([recs[i]["dur"] / med_dur for i in valid_ids])
        z_hes = _robust_zscores(np.asarray([recs[i]["hes"] for i in valid_ids]), min_scale=0.08)
        z_path = _robust_zscores(np.log(np.maximum(path_arr, 0.1)), min_scale=0.15)
        z_dur = _robust_zscores(np.log(np.maximum(dur_arr, 0.1)), min_scale=0.15)
        z_term_map: dict[int, float] = {i: 0.0 for i in valid_ids}
        if len(valid_ids) >= 12:
            sub_dims, is_iso_pos = _select_translation_subdims(aligned_dims, feature_names, common_d)
            raw_sub_span = cohort_span[sub_dims]
            max_sub = max(float(np.max(raw_sub_span)), 1e-4)
            sub_scale = np.full_like(raw_sub_span, max_sub) if is_iso_pos else np.maximum(raw_sub_span, max(1e-4, 0.15 * max_sub))
            term_mat = np.vstack([np.mean(aligned_pos[i][-min(3, aligned_pos[i].shape[0]) :, sub_dims], axis=0) / sub_scale for i in valid_ids])
            pose_arcs = [float(np.sum(np.linalg.norm(np.diff(aligned_pos[i][:, sub_dims] / sub_scale, axis=0), axis=1))) for i in valid_ids]
            med_pose_arc = float(np.median(pose_arcs))
            ref_n = len(valid_ids)
            ref_idx = np.arange(ref_n, dtype=np.int64) if ref_n <= 512 else np.linspace(0, ref_n - 1, 512).round().astype(np.int64)
            ref_mat = term_mat[ref_idx]
            k_nn = min(3, max(2, ref_mat.shape[0] // 15), max(1, ref_mat.shape[0] - 1))
            if k_nn >= 1 and med_pose_arc > 0.15:
                mu_t = term_mat.mean(axis=0, keepdims=True)
                tc, rc = term_mat - mu_t, ref_mat - mu_t
                dmat = np.sqrt(np.maximum(0.0, np.sum(tc * tc, axis=1, keepdims=True) + np.sum(rc * rc, axis=1, keepdims=True).T - 2.0 * (tc @ rc.T)))
                dmat[np.arange(ref_n, dtype=np.int64)[:, None] == ref_idx[None, :]] = np.inf
                knn_d = np.median(np.partition(dmat, k_nn - 1, axis=1)[:, :k_nn], axis=1)
                med_knn = float(np.median(knn_d))
                if (med_knn / med_pose_arc) < 0.18:
                    knn_floor = max(med_knn, 0.06 * med_pose_arc, 1e-4)
                    zt = _robust_zscores(np.log1p(knn_d / knn_floor), min_scale=0.22)
                    z_term_map = dict(zip(valid_ids, zt.tolist()))
        sp_ids, ld_ids = [i for i in valid_ids if recs[i]["sparc"] is not None], [i for i in valid_ids if recs[i]["ldj"] is not None]
        z_sp = dict(zip(sp_ids, _robust_zscores(np.asarray([recs[i]["sparc"] for i in sp_ids]), min_scale=0.5).tolist())) if sp_ids else {}
        z_ld = dict(zip(ld_ids, _robust_zscores(np.asarray([recs[i]["ldj"] for i in ld_ids]), min_scale=1.5).tolist())) if ld_ids else {}
        for k, ep_i in enumerate(valid_ids):
            zs, zl = z_sp.get(ep_i), z_ld.get(ep_i)
            sm_z = (0.5 * (zs + zl)) if (zs is not None and zl is not None) else (zs if zs is not None else (zl or 0.0))
            recs[ep_i].update({"path_excess_ratio": float(path_arr[k]), "z_hes": float(z_hes[k]), "z_path": float(z_path[k]), "z_dur": float(z_dur[k]), "z_term": float(z_term_map.get(ep_i, 0.0)), "smoothness_z": float(sm_z)})
    return recs


def _compute_conflict_culpability(
    ep_ids: list[int], base_q: dict[int, float], action_conflicts: dict[str, Any],
) -> tuple[dict[int, float], dict[int, list[tuple[int, float]]]]:
    id_set, culp, partners, deg, filtered, seen = set(ep_ids), {i: 0.0 for i in ep_ids}, {i: [] for i in ep_ids}, {i: 0 for i in ep_ids}, [], set()
    for pair in (action_conflicts.get("all_conflicts") or action_conflicts.get("top_conflicts") or ()):
        ea, eb = int(pair.get("episode_a", -1)), int(pair.get("episode_b", -1))
        key = (min(ea, eb), max(ea, eb))
        if ea == eb or ea not in id_set or eb not in id_set or key in seen:
            continue
        seen.add(key)
        filtered.append((key[0], key[1], max(0.25, min(1.0, (-float(pair.get("cosine_sim", -0.8)) - 0.50) / 0.50))))
        deg[key[0]], deg[key[1]] = deg[key[0]] + 1, deg[key[1]] + 1
    for ea, eb, sev in filtered:
        share_a = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, 2.0 * (base_q[eb] - base_q[ea]) + 1.2 * (math.log1p(deg[ea]) - math.log1p(deg[eb]))))))
        culp[ea], culp[eb] = culp[ea] + sev * share_a, culp[eb] + sev * (1.0 - share_a)
        partners[ea].append((eb, sev)); partners[eb].append((ea, sev))
    return culp, partners


def _greedy_cpcc_select(
    ep_ids: list[int], q_hat: dict[int, float], culp: dict[int, float], partners: dict[int, list[tuple[int, float]]],
    footprints: dict[int, list[int]], cov_elig: dict[int, float], *, coverage_weight: float, conflict_weight: float, keep_ratio: float | None,
) -> tuple[list[dict[str, Any]], int]:
    n, cell_freq = len(ep_ids), {}
    for i in ep_ids:
        for cell in footprints.get(i, ()):
            cell_freq[cell] = cell_freq.get(cell, 0) + 1
    cell_w = {
        c: (0.30 if (n >= 16 and cnt == 1) else 1.0) * 3.6 * math.exp(-6.0 * (cnt - 1) / float(max(1, n - 1)))
        for c, cnt in cell_freq.items()
    }
    selected, covered, remaining, ordered = set(), set(), set(ep_ids), []
    for rank in range(1, n + 1):
        best_key, best_rec = None, None
        for i in remaining:
            cov_term = coverage_weight * cov_elig[i] * min(5.2, sum(cell_w[c] for c in footprints.get(i, ()) if c not in covered))
            gain = q_hat[i] - conflict_weight * (0.5 * culp[i] + sum(sev for p, sev in partners[i] if p in selected)) + cov_term
            cand_key = (round(gain, 9), round(q_hat[i], 9), -i)
            if best_key is None or cand_key > best_key:
                best_key, best_rec = cand_key, {"episode_index": i, "selection_rank": rank, "marginal_gain": gain, "coverage_bonus": cov_term}
        assert best_rec is not None
        chosen = int(best_rec["episode_index"])
        ordered.append(best_rec); selected.add(chosen); covered.update(footprints.get(chosen, ())); remaining.remove(chosen)
    if keep_ratio is not None:
        return ordered, max(1, min(n, int(round(n * float(keep_ratio)))))
    bad_tail = 0 if n <= 2 else sum(1 for item in ordered if float(item["marginal_gain"]) < -0.45)
    return ordered, max(max(1, math.ceil(0.5 * n)), n - min(bad_tail, n // 2))


def _build_episode_reasons(
    rec: dict[str, Any], triage_item: dict[str, Any] | None, l12_pen: float, ep_score: int,
    *, recommended_action: str, coverage_bonus: float,
) -> tuple[list[str], str, str]:
    hes, path_r, sm_z, culp = float(rec["hes"]), float(rec["path_excess_ratio"]), float(rec["smoothness_z"]), float(rec["conflict_culpability"])
    z_term, z_dur = float(rec.get("z_term") or 0.0), float(rec.get("z_dur") or 0.0)
    rules = [
        (hes >= 0.18 or float(rec["z_hes"]) >= 1.1, "high_mid_hesitation", f"轨中犹豫停顿 {round(hes * 100)}%", f"Mid-trajectory hesitation {round(hes * 100)}%"),
        (path_r >= 1.30 or float(rec["z_path"]) >= 1.1, "excessive_path", f"路径/耗时冗余 {path_r:.2f}×", f"Path/duration excess {path_r:.2f}x"),
        (z_dur <= -1.2, "premature_short", f"轨迹偏短疑似提前中断 (z={z_dur:.2f})", f"Abnormally short duration (z={z_dur:.2f})"),
        (z_term >= 1.3, "terminal_pose_drift", f"终点落点偏离同任务聚类 (z={z_term:.2f})", f"Terminal pose drift from peers (z={z_term:.2f})"),
        (sm_z <= -1.0, "rough_motion", f"动作平滑度偏低 (z={sm_z:.2f})", f"Low smoothness (z={sm_z:.2f})"),
        (culp >= 0.35, "action_conflict_culpable", f"多模态冲突主责 ({culp:.2f})", f"Action-conflict culpability ({culp:.2f})"),
        (triage_item is not None, "suspected_failure", str((triage_item or {}).get("summary_zh") or "疑似任务未完成"), str((triage_item or {}).get("summary_en") or "Suspected task failure")),
        (l12_pen >= 0.45, "low_qc_score", f"底层体检硬错/告警 ({ep_score}分)", f"Layer-1/2 QC error/warning (score {ep_score})"),
    ]
    codes, zh, en = [c for ok, c, _, _ in rules if ok], [z for ok, _, z, _ in rules if ok], [e for ok, _, _, e in rules if ok]
    if codes:
        return codes, " + ".join(zh), " + ".join(en)
    if recommended_action == "drop":
        return ["cohort_budget_tail"], "同任务队列综合排序靠后（预算截断）", "Lower-ranked peer in task cohort (keep_ratio cutoff)"
    if coverage_bonus >= 0.35:
        return ["coverage_protected"], "保留（贡献稀缺 8×8 工作空间覆盖）", "Kept (preserves rare 8x8 workspace coverage)"
    return [], "队列运动质量达标", "Clean cohort kinematics"


def apply_keep_ratio_to_curation(curation: dict[str, Any], keep_ratio: float) -> list[int]:
    """Slice an already-ranked CPCC result at a custom keep_ratio in [0.2, 0.98]."""
    ratio = float(keep_ratio)
    if not math.isfinite(ratio) or ratio < 0.2 or ratio > 0.98:
        raise ValueError("keep_ratio 必须在 [0.2, 0.98] 范围内")
    by_task: dict[str, list[dict[str, Any]]] = {}
    for item in curation.get("episodes") or ():
        by_task.setdefault(str(item.get("task") or "default"), []).append(item)
    return sorted({
        int(it["episode_index"]) for group in by_task.values()
        for it in sorted(group, key=lambda x: (int(x.get("selection_rank", 10**9)), int(x["episode_index"])))[max(1, min(len(group), int(round(len(group) * ratio)))) :]
    })


def _cohort_l12_penalty(ep: dict[str, Any], space: str, warn_counts: dict[str, int], n_group: int) -> tuple[float, bool]:
    issues = ep.get("issues") or ()
    has_err = (ep.get("grade") == "error") or any(it.get("severity") == "error" for it in issues)
    if issues:
        rare = {str(it.get("rule") or "") for it in issues if it.get("severity") != "error" and not (space == "delta" and str(it.get("rule") or "") in _DELTA_SKIP_RULES) and (n_group < 4 or warn_counts.get(str(it.get("rule") or ""), 0) / n_group <= 0.35)}
        soft_pen = min(0.9, 0.30 * len(rare))
    else:
        soft_pen = min(1.0, max(0.0, (80.0 - int(ep.get("score", 100))) / 40.0)) if not has_err else 0.0
    return (1.6 if has_err else 0.0) + soft_pen, has_err


def _curate_task_cohort(
    task: str, group: list[dict[str, Any]], kin_map: dict[int, dict[str, Any]], footprints: dict[int, list[int]],
    triage_by_ep: dict[int, dict[str, Any]], action_conflicts: dict[str, Any], feature_names: list[str] | None, *,
    safe_fps: float, cov_w: float, conf_w: float, kr: float | None,
) -> tuple[list[dict[str, Any]], list[int], list[int]]:
    ep_by_id = {int(ep["episode_index"]): ep for ep in group}
    ep_ids, n_group = sorted(ep_by_id), len(ep_by_id)
    n_delta, n_pos = sum(1 for i in ep_ids if kin_map[i]["space"] == "delta"), sum(1 for i in ep_ids if kin_map[i]["space"] == "position")
    cohort_space = "delta" if (n_delta >= n_pos and n_delta > 0) else ("position" if n_pos > 0 else "unknown")
    recs, warn_counts = _measure_task_cohort_kinematics(group, kin_map, feature_names, safe_fps, cohort_space), {}
    for ep in group:
        for rule in {str(it.get("rule") or "") for it in (ep.get("issues") or ()) if it.get("severity") != "error"}:
            warn_counts[rule] = warn_counts.get(rule, 0) + 1
    has_valid, q_hat, l12_map, cov_elig = any(recs[i]["valid"] for i in ep_ids), {}, {}, {}
    for i in ep_ids:
        ep, tr_it = ep_by_id[i], triage_by_ep.get(i)
        l12_map[i], has_err = _cohort_l12_penalty(ep, cohort_space, warn_counts, n_group)
        tr_pen = 1.6 * float(tr_it.get("confidence", 0.8)) if tr_it is not None else 0.0
        zp, zd, zt = float(recs[i]["z_path"]), float(recs[i].get("z_dur") or 0.0), float(recs[i].get("z_term") or 0.0)
        path_term = -0.45 * max(0.0, zp - 0.30) + 0.20 * min(0.9, max(0.0, -zp)) - 0.35 * max(0.0, -zd - 1.1)
        term_pen = -0.60 * max(0.0, zt - 0.70)
        q_hat[i] = -0.30 * max(0.0, recs[i]["z_hes"] - 0.25) + path_term + term_pen + 0.22 * recs[i]["smoothness_z"] - l12_map[i] - tr_pen - (1.0 if (has_valid and not recs[i]["valid"]) else 0.0)
        cov_elig[i] = 0.0 if (has_err or tr_it is not None or zt >= 1.35 or (has_valid and not recs[i]["valid"])) else max(0.0, min(1.0, (q_hat[i] + 1.05) / 0.85))
    culp, partners = _compute_conflict_culpability(ep_ids, q_hat, action_conflicts)
    ordered, k_keep = _greedy_cpcc_select(ep_ids, q_hat, culp, partners, footprints, cov_elig, coverage_weight=cov_w, conflict_weight=conf_w, keep_ratio=kr)
    rows, keep_ids, drop_ids = [], [], []
    for pos_idx, step in enumerate(ordered):
        i, act_lbl = int(step["episode_index"]), ("keep" if pos_idx < k_keep else "drop")
        (keep_ids if act_lbl == "keep" else drop_ids).append(i); recs[i]["conflict_culpability"] = culp[i]
        codes, r_zh, r_en = _build_episode_reasons(recs[i], triage_by_ep.get(i), l12_map[i], int(ep_by_id[i].get("score", 100)), recommended_action=act_lbl, coverage_bonus=float(step["coverage_bonus"]))
        mg, cells = float(step["marginal_gain"]), footprints.get(i, [])
        rows.append({
            "episode_index": i, "task": task, "action_space": cohort_space, "selection_rank": int(step["selection_rank"]),
            "recommended_action": act_lbl, "quality_score": round(q_hat[i], 4),
            "curation_score": round(100.0 / (1.0 + math.exp(-1.15 * max(-8.0, min(8.0, mg)))), 2),
            "marginal_gain": round(mg, 4), "coverage_bonus": round(float(step["coverage_bonus"]), 4),
            "mid_hesitation_ratio": round(float(recs[i]["hes"]), 4), "path_excess_ratio": round(float(recs[i]["path_excess_ratio"]), 4),
            "smoothness_z": round(float(recs[i]["smoothness_z"]), 4), "conflict_culpability": round(float(culp[i]), 4),
            "cell_footprint": cells, "cell_count": len(cells), "reasons": codes, "reason_zh": r_zh, "reason_en": r_en,
        })
    return rows, keep_ids, drop_ids


def compute_cohort_curation(
    active_eps: list[dict[str, Any]], eff_mats: dict[int, tuple[np.ndarray | None, np.ndarray | None]],
    trims: dict[str, Any], task_overrides: dict[str, str], action_conflicts: dict[str, Any],
    outcome_triage: dict[str, Any], feature_names: list[str] | None = None, *,
    fps: float = 30.0, keep_ratio: float | None = None, coverage_weight: float = 0.35, conflict_weight: float = 0.30,
) -> dict[str, Any]:
    """Return per-episode CPCC quality rankings, conflict culpability, keep/drop plan, and 8x8 retention."""
    cov_w, conf_w = max(0.0, float(coverage_weight)), max(0.0, float(conflict_weight))
    kr = float(keep_ratio) if keep_ratio is not None else None
    if kr is not None and (not math.isfinite(kr) or kr <= 0.0 or kr > 1.0):
        raise ValueError("keep_ratio must be finite and within (0.0, 1.0]")
    safe_fps = max(1.0, float(fps or 30.0))
    triage_by_ep = {int(it["episode_index"]): it for it in (outcome_triage.get("flagged_episodes") or ())}
    by_task, kin_map, cov_mats = {}, {}, []
    for ep in active_eps:
        idx = int(ep["episode_index"])
        by_task.setdefault((task_overrides.get(str(idx)) or ep.get("task") or "default").strip() or "default", []).append(ep)
        kin = _extract_episode_kinematics(ep, eff_mats.get(idx, (None, None)), trims.get(str(idx)), feature_names)
        kin_map[idx] = kin
        if kin["cov_mat"] is not None and kin["cov_mat"].shape[0] >= 2:
            cov_mats.append((idx, kin["cov_mat"]))
    footprints, proj_mode = _compute_cell_footprints(cov_mats, feature_names)
    ep_rows, keep_ids, drop_ids = [], [], []
    for task, group in sorted(by_task.items()):
        rows, k_ids, d_ids = _curate_task_cohort(
            task, group, kin_map, footprints, triage_by_ep, action_conflicts, feature_names,
            safe_fps=safe_fps, cov_w=cov_w, conf_w=conf_w, kr=kr,
        )
        ep_rows.extend(rows); keep_ids.extend(k_ids); drop_ids.extend(d_ids)
    ep_rows.sort(key=lambda r: (0 if r["recommended_action"] == "keep" else 1, -r["marginal_gain"], r["selection_rank"], r["episode_index"]))
    keep_set = set(keep_ids)
    cells_b, cells_a = {c for cs in footprints.values() for c in cs}, {c for i in keep_set for c in footprints.get(i, ())}
    n_cells = float(_GRID_SIZE * _GRID_SIZE)
    return {
        "evaluated_episodes": len(active_eps), "task_cohorts": len(by_task),
        "keep_ratio_requested": kr, "keep_ratio_effective": round(len(keep_set) / len(active_eps), 4) if active_eps else 1.0,
        "coverage_weight": cov_w, "conflict_weight": conf_w,
        "recommended_keep_count": len(keep_set), "recommended_drop_count": len(drop_ids),
        "recommended_keep_indices": sorted(keep_set), "recommended_drop_indices": sorted(set(drop_ids)),
        "ranked_episode_indices": [int(r["episode_index"]) for r in ep_rows],
        "coverage_before_pct": round(100.0 * len(cells_b) / n_cells, 1),
        "coverage_after_pct": round(100.0 * len(cells_a) / n_cells, 1),
        "coverage_retention_pct": round(100.0 * len(cells_a) / len(cells_b), 1) if cells_b else 100.0,
        "occupied_cells_before": len(cells_b), "occupied_cells_after": len(cells_a),
        "projection_mode": proj_mode, "episodes": ep_rows,
        "dropped_reasons": [
            {"episode_index": r["episode_index"], "task": r["task"], "curation_score": r["curation_score"],
             "quality_score": r["quality_score"], "reasons": r["reasons"], "reason_zh": r["reason_zh"], "reason_en": r["reason_en"]}
            for r in reversed(ep_rows) if r["recommended_action"] == "drop"
        ],
    }
