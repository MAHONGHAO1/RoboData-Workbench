"""Phase 1 zero-injection local RoboMimic-MH curation probe (pure CPU, zero label leakage).

Downloads official Stanford/NVIDIA RoboMimic `Can-MH` and `Square-MH` low-dim HDF5 files
into gitignored `work/robomimic_probe/`, verifies RoboData's native `hdf5_robomimic` loader,
and benchmarks zero-label episode ranking / curation methods against official read-only
post-hoc `mask/better`, `mask/okay`, `mask/worse` splits.

Strict Zero Label Leakage Contract:
  - `run_zero_label_methods(session, ks)` NEVER receives the HDF5 path or any `mask/*` split.
  - `load_posthoc_eval_masks(hdf5_path)` is called ONLY after all scores/selections freeze.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import h5py
import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robodata.studio.dataset_toxicity import (
    _GRID_SIZE,
    _active_continuous_dims,
    _pick_2d_projection,
    _slice_mat,
)
from robodata.studio.engine import StudioManager
from robodata.studio.formats_common import _natural_sort_key
from robodata.studio.hdf5_loader import probe_hdf5

DEFAULT_CACHE_DIR = REPO_ROOT / "work" / "robomimic_probe"
DEFAULT_KS = (100, 150, 200)

DATASET_URLS: dict[str, tuple[str, ...]] = {
    "can": (
        "http://downloads.cs.stanford.edu/downloads/rt_benchmark/can/mh/low_dim_v141.hdf5",
        "https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/main/v1.5/can/mh/low_dim_v15.hdf5",
    ),
    "square": (
        "http://downloads.cs.stanford.edu/downloads/rt_benchmark/square/mh/low_dim_v141.hdf5",
        "https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/main/v1.5/square/mh/low_dim_v15.hdf5",
    ),
}


def _is_valid_robomimic_hdf5(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1_000_000:
        return False
    try:
        with h5py.File(path, "r") as hf:
            return "data" in hf and "mask" in hf and len(hf["data"]) > 0
    except OSError:
        return False


def ensure_robomimic_lowdim(task: str, cache_dir: Path) -> Path:
    """Download official RoboMimic-MH low-dim HDF5 (Stanford primary, HuggingFace fallback)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"{task}_mh_low_dim_v141.hdf5"
    if _is_valid_robomimic_hdf5(dst):
        return dst

    errors: list[str] = []
    for url in DATASET_URLS[task]:
        tmp = dst.with_suffix(".hdf5.part")
        try:
            print(f"[download] {task}-mh <- {url}", flush=True)
            t0 = time.perf_counter()
            with requests.get(url, stream=True, timeout=90) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            tmp.replace(dst)
            if _is_valid_robomimic_hdf5(dst):
                mb = dst.stat().st_size / (1024 * 1024)
                print(f"[download] {dst.name} ({mb:.1f} MB in {time.perf_counter() - t0:.1f}s)", flush=True)
                return dst
            errors.append(f"{url}: failed HDF5 validation")
        except (requests.RequestException, OSError) as exc:
            errors.append(f"{url}: {exc}")
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download RoboMimic {task}-mh HDF5: {'; '.join(errors)}")


def open_robomimic_session(hdf5_path: Path, scratch_root: Path) -> tuple[Any, dict[str, Any]]:
    """Verify native `hdf5_robomimic` schema probe and open via StudioManager (zero-copy)."""
    probe = probe_hdf5(hdf5_path)
    if probe.get("layout") != "hdf5_robomimic" or not probe.get("confident"):
        raise RuntimeError(f"Unexpected native probe result for {hdf5_path.name}: {probe}")

    home_dir = scratch_root / f"studio_{hdf5_path.stem}"
    shutil.rmtree(home_dir, ignore_errors=True)
    home_dir.mkdir(parents=True, exist_ok=True)
    mgr = StudioManager(
        recipe_cache_root=home_dir / "recipes",
        demo_cache_root=home_dir / "demo",
        mapping_cache_root=home_dir / "mapping",
    )
    t0 = time.perf_counter()
    session = mgr.open_dataset(kind="local", path=str(hdf5_path), start_deep_scan=False, ignore_sidecar=True)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if len(session.episodes) != int(probe["episode_count"]):
        raise RuntimeError(f"Episode count mismatch: {len(session.episodes)} vs {probe['episode_count']}")
    loader_info = {
        "layout": probe["layout"],
        "preset": probe["preset"],
        "episode_count": len(session.episodes),
        "fps": session.fps,
        "suggested_mapping": probe["suggested_mapping"],
        "open_ms": elapsed_ms,
        "stage1_ms": session.stage1_ms,
    }
    return session, loader_info


def build_fixed_workspace_footprints(session: Any) -> tuple[dict[int, set[tuple[int, int]]], int]:
    """Compute per-episode 8x8 workspace footprints in the FIXED full-cohort 2D projection frame."""
    ep_mats: list[tuple[int, np.ndarray]] = []
    for ep_idx in sorted(session.episodes):
        cached = session.episodes_cache.get(ep_idx) or {}
        s = _slice_mat(cached.get("state"), None)
        if s is None or s.shape[0] < 2 or not np.isfinite(s).all():
            s = _slice_mat(cached.get("action"), None)
        if s is not None and s.shape[0] >= 2 and np.isfinite(s).all():
            ep_mats.append((ep_idx, s.astype(np.float64)))
    if not ep_mats:
        return {}, 0

    common_d = min(mat.shape[1] for _, mat in ep_mats)
    chunks, start_rows, end_rows, slices, cursor = [], [], [], [], 0
    for ep_idx, mat in ep_mats:
        sub = mat[:, :common_d]
        picks = np.linspace(0, sub.shape[0] - 1, min(8, sub.shape[0])).round().astype(int)
        pts = sub[picks]
        chunks.append(pts)
        start_rows.append(np.mean(sub[: min(3, sub.shape[0])], axis=0))
        end_rows.append(np.mean(sub[-min(3, sub.shape[0]) :], axis=0))
        slices.append((ep_idx, cursor, cursor + pts.shape[0]))
        cursor += pts.shape[0]

    n_samp = cursor
    all_pts = np.vstack([*chunks, np.vstack(start_rows), np.vstack(end_rows)])
    dims = _active_continuous_dims(all_pts[:n_samp], session.feature_names)
    if not dims:
        return {}, 0
    proj, _, _ = _pick_2d_projection(all_pts, dims, session.feature_names)
    lo = np.min(proj, axis=0)
    u = np.clip((proj[:n_samp] - lo) / np.maximum(np.max(proj, axis=0) - lo, 1e-6), 0.0, 1.0)
    gx = np.minimum(_GRID_SIZE - 1, (u[:, 0] * _GRID_SIZE).astype(int))
    gy = np.minimum(_GRID_SIZE - 1, (u[:, 1] * _GRID_SIZE).astype(int))

    footprints: dict[int, set[tuple[int, int]]] = {}
    all_cells: set[tuple[int, int]] = set()
    for ep_idx, start, end in slices:
        cells = set(zip(gy[start:end].tolist(), gx[start:end].tolist()))
        footprints[ep_idx] = cells
        all_cells.update(cells)
    return footprints, len(all_cells)


def _coverage_retention_pct(
    selected_eps: list[int],
    footprints: dict[int, set[tuple[int, int]]],
    total_occupied_cells: int,
) -> float:
    if total_occupied_cells <= 0:
        return 100.0
    covered: set[tuple[int, int]] = set()
    for ep_idx in selected_eps:
        covered.update(footprints.get(ep_idx, ()))
    return round(100.0 * len(covered) / float(total_occupied_cells), 2)


def _select_top_k(scores: dict[int, float], k: int) -> list[int]:
    ordered = sorted(scores.keys(), key=lambda ep_i: (-scores[ep_i], ep_i))
    return ordered[: min(k, len(ordered))]


def _extract_cpcc_scores(cpcc_res: dict[str, Any], ep_ids: list[int]) -> dict[int, float]:
    """Extract higher-is-better per-episode ranking scores from cohort_curation output."""
    scores: dict[int, float] = {}
    items = cpcc_res.get("episodes")
    if isinstance(items, list) and items:
        for pos, row in enumerate(items):
            if not isinstance(row, dict) or "episode_index" not in row:
                continue
            ep_i = int(row["episode_index"])
            s_rank = row.get("selection_rank")
            if isinstance(s_rank, (int, float)) and np.isfinite(s_rank):
                scores[ep_i] = -float(s_rank)
            else:
                q_val = row.get("quality_score")
                scores[ep_i] = float(q_val) if isinstance(q_val, (int, float)) else float(len(items) - pos)
        if len(scores) == len(ep_ids):
            return scores

    ranked = [int(x) for x in (cpcc_res.get("ranked_episode_indices") or [])]
    n_tot = max(1, len(ep_ids))
    for pos, ep_i in enumerate(ranked):
        scores.setdefault(ep_i, float(n_tot - pos))
    for ep_i in ep_ids:
        scores.setdefault(ep_i, 0.0)
    return scores


def _try_load_cpcc_fn() -> Any | None:
    try:
        mod = importlib.import_module("robodata.studio.cohort_curation")
    except ModuleNotFoundError:
        return None
    return getattr(mod, "compute_cohort_curation", None)


def _run_cpcc_variant(
    cpcc_fn: Any,
    session: Any,
    insights: dict[str, Any],
    ks: tuple[int, ...],
    *,
    coverage_weight: float | None,
) -> dict[str, Any]:
    active_eps = list(session.episodes.values())
    n_eps = len(active_eps)
    ep_ids = sorted(int(ep["episode_index"]) for ep in active_eps)
    eff_mats = {
        int(ep["episode_index"]): (
            session.episodes_cache[int(ep["episode_index"])].get("state"),
            session.episodes_cache[int(ep["episode_index"])].get("action"),
        )
        for ep in active_eps
        if int(ep["episode_index"]) in session.episodes_cache
    }

    def _call(keep_ratio: float | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"fps": session.fps, "keep_ratio": keep_ratio}
        if coverage_weight is not None:
            kwargs["coverage_weight"] = coverage_weight
        return cpcc_fn(
            active_eps, eff_mats, {}, {}, insights["action_conflicts"],
            insights["outcome_triage"], session.feature_names, **kwargs,
        )

    auto_res = _call(None)
    scores = _extract_cpcc_scores(auto_res, ep_ids)
    selections: dict[int, list[int]] = {}
    for k in ks:
        res_k = _call(min(0.98, max(0.20, float(k) / float(max(1, n_eps)))))
        kept = [int(x) for x in (res_k.get("recommended_keep_indices") or [])]
        if len(kept) > k:
            kept = kept[:k]
        elif len(kept) < k:
            seen = set(kept)
            kept.extend([e for e in _select_top_k(scores, n_eps) if e not in seen][: k - len(kept)])
        selections[k] = kept
    return {
        "scores": scores,
        "selections": selections,
        "auto_keep": [int(x) for x in (auto_res.get("recommended_keep_indices") or [])],
        "auto_reported_cov_retention_pct": auto_res.get("coverage_retention_pct"),
    }


def run_zero_label_methods(
    session: Any,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run all zero-label curation baselines + CPCC (STRICTLY zero access to HDF5 masks)."""
    insights = session.insights()
    ep_map = session.episodes
    ep_ids = sorted(ep_map.keys())

    dur_scores: dict[int, float] = {}
    sparc_scores: dict[int, float] = {}
    jerk_scores: dict[int, float] = {}
    v262_scores: dict[int, float] = {}
    sparc_valid: list[float] = []

    for ep_i in ep_ids:
        ep = ep_map[ep_i]
        m = ep.get("metrics") or {}
        dur_scores[ep_i] = -float(ep.get("row_count") or 0)
        sp = m.get("sparc_score")
        if isinstance(sp, (int, float)) and np.isfinite(sp):
            sparc_scores[ep_i] = float(sp)
            sparc_valid.append(float(sp))
        else:
            sparc_scores[ep_i] = float("-inf")
        jk = m.get("jerk_index")
        jerk_scores[ep_i] = -float(jk) if isinstance(jk, (int, float)) and np.isfinite(jk) else -1e6
        v262_scores[ep_i] = float(ep.get("score") or 0.0)

    sparc_fallback = (min(sparc_valid) - 1.0) if sparc_valid else -100.0
    for ep_i in ep_ids:
        if not np.isfinite(sparc_scores[ep_i]):
            sparc_scores[ep_i] = sparc_fallback

    methods: dict[str, dict[str, Any]] = {
        name: {"scores": sc, "selections": {k: _select_top_k(sc, k) for k in ks}}
        for name, sc in (
            ("duration_shortest", dur_scores),
            ("sparc_only", sparc_scores),
            ("jerk_only", jerk_scores),
            ("robodata_v262_score", v262_scores),
        )
    }
    cpcc_fn = _try_load_cpcc_fn()
    if cpcc_fn is not None:
        methods["robodata_v280_cpcc_nocov"] = _run_cpcc_variant(cpcc_fn, session, insights, ks, coverage_weight=0.0)
        methods["robodata_v280_cpcc"] = _run_cpcc_variant(cpcc_fn, session, insights, ks, coverage_weight=None)

    rc = np.asarray([int(ep_map[i]["row_count"]) for i in ep_ids], dtype=np.float64)
    v262_arr = np.asarray([v262_scores[i] for i in ep_ids], dtype=np.float64)
    kinematic_diag = {
        "episodes": len(ep_ids),
        "cpcc_available": cpcc_fn is not None,
        "action_spaces_detected": sorted({str((ep_map[i].get("metrics") or {}).get("action_space")) for i in ep_ids}),
        "row_count_p10_p50_p90": [round(float(x), 1) for x in np.percentile(rc, [10, 50, 90])],
        "v262_unique_scores": int(len(np.unique(v262_arr))),
        "v262_score_min_med_max": [float(v262_arr.min()), float(np.median(v262_arr)), float(v262_arr.max())],
        "action_conflict_pairs": int(insights["action_conflicts"]["conflict_pair_count"]),
        "workspace_occupied_cells": int(insights["workspace_coverage"]["occupied_cells"]),
        "workspace_coverage_pct": float(insights["workspace_coverage"]["grid_coverage_pct"]),
    }
    return methods, kinematic_diag


def load_posthoc_eval_masks(hdf5_path: Path) -> dict[str, set[int]]:
    """READ-ONLY post-hoc ground-truth mask loader (`better`, `okay`, `worse`)."""
    with h5py.File(hdf5_path, "r") as hf:
        demos = sorted(
            [k for k in hf["data"].keys() if isinstance(hf["data"][k], h5py.Group)],
            key=_natural_sort_key,
        )
        demo_to_idx = {name: idx for idx, name in enumerate(demos)}
        masks: dict[str, set[int]] = {}
        for tier in ("better", "okay", "worse"):
            if tier not in hf["mask"]:
                raise RuntimeError(f"Missing official mask/{tier} in {hdf5_path.name}")
            tier_ids: set[int] = set()
            for raw in hf["mask"][tier][:]:
                name = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray, np.bytes_)) else str(raw)
                if name in demo_to_idx:
                    tier_ids.add(demo_to_idx[name])
            masks[tier] = tier_ids
    return masks


def compute_roc_auc_tie_aware(scores: list[float], labels: list[int]) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC (pure NumPy, zero sklearn dependency)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i, n = 0, s_sorted.size
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * ((i + 1) + j)
        i = j
    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    u_stat = float(np.sum(inv_ranks[y == 1])) - (n_pos * (n_pos + 1)) / 2.0
    return round(u_stat / float(n_pos * n_neg), 4)


def evaluate_method_posthoc(
    method_out: dict[str, Any],
    masks: dict[str, set[int]],
    all_ep_ids: set[int],
    footprints: dict[int, set[tuple[int, int]]],
    total_occupied_cells: int,
    ks: tuple[int, ...],
) -> dict[str, Any]:
    """Post-hoc read-only evaluation of one zero-label method against official MH masks."""
    scores: dict[int, float] = method_out["scores"]
    better, okay, worse = masks["better"], masks["okay"], masks["worse"]
    better_okay = better | okay
    bw_ids = sorted(better | worse)
    all_ids = sorted(better_okay | worse)
    auc_bw = compute_roc_auc_tie_aware([scores[i] for i in bw_ids], [1 if i in better else 0 for i in bw_ids])
    auc_bow = compute_roc_auc_tie_aware([scores[i] for i in all_ids], [1 if i in better_okay else 0 for i in all_ids])

    by_k: dict[str, dict[str, float]] = {}
    for k in ks:
        sel = list(method_out["selections"][k])
        sel_set, dropped = set(sel), all_ep_ids - set(sel)
        by_k[str(k)] = {
            "precision_bo_pct": round(100.0 * len(sel_set & better_okay) / float(max(1, len(sel))), 2),
            "worse_drop_recall_pct": round(100.0 * len(dropped & worse) / float(max(1, len(worse))), 2),
            "cov_retention_pct": _coverage_retention_pct(sel, footprints, total_occupied_cells),
        }

    result: dict[str, Any] = {"roc_auc_better_vs_worse": auc_bw, "roc_auc_bo_vs_worse": auc_bow, "by_k": by_k}
    if method_out.get("auto_keep"):
        ak = list(method_out["auto_keep"])
        ak_set, adrop = set(ak), all_ep_ids - set(ak)
        result["auto_selection"] = {
            "kept": len(ak),
            "dropped": len(adrop),
            "precision_bo_pct": round(100.0 * len(ak_set & better_okay) / float(max(1, len(ak))), 2),
            "worse_drop_recall_pct": round(100.0 * len(adrop & worse) / float(max(1, len(worse))), 2),
            "cov_retention_pct": _coverage_retention_pct(ak, footprints, total_occupied_cells),
            "reported_cov_retention_pct": method_out.get("auto_reported_cov_retention_pct"),
        }
    return result


def format_task_markdown(task_name: str, eval_map: dict[str, dict[str, Any]], ks: tuple[int, ...]) -> str:
    header = (
        f"\n### {task_name} (Zero-Injection Real Multi-Human Probe)\n\n"
        "| Method | ROC-AUC (B vs W) | ROC-AUC (B+O vs W) "
        + "".join(f"| P@{k} (B+O) | Drop-W@{k} | Cov@{k} " for k in ks)
        + "|\n|---|---:|---:" + "".join("|---:|---:|---:" for _ in ks) + "|\n"
    )
    lines = [header]
    for m_name, st in eval_map.items():
        row = f"| `{m_name}` | {st['roc_auc_better_vs_worse']:.4f} | {st['roc_auc_bo_vs_worse']:.4f} "
        for k in ks:
            m = st["by_k"][str(k)]
            row += f"| {m['precision_bo_pct']:.1f}% | {m['worse_drop_recall_pct']:.1f}% | {m['cov_retention_pct']:.1f}% "
        lines.append(row + "|\n")
    return "".join(lines)


def run_probe(tasks: tuple[str, ...], cache_dir: Path, ks: tuple[int, ...]) -> dict[str, Any]:
    report: dict[str, Any] = {"tasks": {}, "ks": list(ks)}
    for task in tasks:
        hdf5_path = ensure_robomimic_lowdim(task, cache_dir)
        session, loader_info = open_robomimic_session(hdf5_path, cache_dir / "_studio_scratch")
        footprints, total_cells = build_fixed_workspace_footprints(session)

        # Phase A: Zero-label scoring & curation (masks NOT loaded yet!)
        methods_out, kinematic_diag = run_zero_label_methods(session, ks=ks)
        all_ep_ids = set(session.episodes.keys())

        # Phase B: Strictly read-only post-hoc evaluation against official MH tiers
        masks = load_posthoc_eval_masks(hdf5_path)
        eval_map = {
            m_name: evaluate_method_posthoc(m_out, masks, all_ep_ids, footprints, total_cells, ks)
            for m_name, m_out in methods_out.items()
        }
        task_label = f"{task.capitalize()}-MH"
        print(format_task_markdown(task_label, eval_map, ks), flush=True)
        report["tasks"][task_label] = {
            "hdf5_file": hdf5_path.name,
            "loader_verification": loader_info,
            "fixed_grid_occupied_cells": total_cells,
            "mask_counts": {k: len(v) for k, v in masks.items()},
            "kinematic_diagnostics": kinematic_diag,
            "methods": eval_map,
        }

    out_json = cache_dir / "probe_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[saved] {out_json}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-injection RoboMimic-MH curation probe.")
    parser.add_argument("--tasks", type=str, default="can,square", help="Comma-separated tasks (can,square)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    tasks = tuple(t.strip().lower() for t in args.tasks.split(",") if t.strip())
    run_probe(tasks=tasks, cache_dir=args.cache_dir, ks=DEFAULT_KS)


if __name__ == "__main__":
    main()
