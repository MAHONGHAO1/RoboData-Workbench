"""Wild-RoboQC Bench v1: Zero-Injection Real-World Fault Benchmark.

Evaluates BOTH a 30-Line Simple Threshold Script Baseline and RoboData Studio (Stage 1 + Stage 2)
against the independently audited physical/visual ground-truth manifest in
`benchmarks/wild_roboqc_v1.json` (133 real physical robot episodes across 7 pinned HuggingFace
datasets and 4 real robot platforms, ZERO synthetic fault injection).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq

from robodata.config import PROJECT_ROOT
from robodata.hf_hub import fetch_hf_dataset
from robodata.studio.engine import StudioManager

CATEGORIES = (
    "tactile_or_signal_spike",
    "head_tail_idle",
    "severe_control_lag",
    "camera_blackout_or_freeze",
    "visual_defect",
    "control_stall_or_saturation",
)

ROBODATA_RULE_MAP: dict[str, tuple[str, ...]] = {
    "tactile_or_signal_spike": ("signal_step_spike",),
    "head_tail_idle": ("head_tail_idle",),
    "severe_control_lag": ("state_action_lag",),
    "camera_blackout_or_freeze": ("camera_blackout_or_freeze",),
    "visual_defect": ("visual_blur", "visual_exposure", "visual_occlusion_or_flash"),
    "control_stall_or_saturation": ("action_tracking_stall", "joint_limit_saturation"),
}


def resolve_dataset_dir(ds_meta: dict[str, Any], cache_dir: Path) -> Path:
    """Reuse local cached dataset directory if intact, else fetch pinned SHA via hf_hub."""
    slug = str(ds_meta["slug"])
    candidates = [cache_dir / slug]
    hint = str(ds_meta.get("local_cache_hint") or "").strip()
    if hint:
        candidates.append(PROJECT_ROOT / hint)
    for cand in candidates:
        if (cand / "meta" / "info.json").is_file():
            return cand
    fetched = fetch_hf_dataset(
        str(ds_meta["repo_id"]),
        revision=str(ds_meta["revision"]),
        cache_dir=cache_dir,
        skip_video=False,
    )
    return Path(fetched["data_root"])


def _sample_camera_grays(
    ds_dir: Path,
    info: dict[str, Any],
    ep_meta: dict[str, Any],
    cam: str,
    n_samples: int = 12,
) -> list[np.ndarray]:
    fps = max(1.0, float(info.get("fps", 30.0)))
    vpath = ds_dir / info["video_path"].format(
        video_key=cam,
        chunk_index=int(ep_meta[f"videos/{cam}/chunk_index"]),
        file_index=int(ep_meta[f"videos/{cam}/file_index"]),
    )
    t0 = float(ep_meta[f"videos/{cam}/from_timestamp"])
    t1 = float(ep_meta[f"videos/{cam}/to_timestamp"])
    targets = np.linspace(t0, max(t0, t1 - 1.0 / fps), n_samples)
    grays: list[np.ndarray] = []
    with av.open(str(vpath)) as container:
        st = container.streams.video[0]
        tb = float(st.time_base)
        try:
            container.seek(int(max(0.0, t0 - 0.15) / tb), stream=st, backward=True, any_frame=False)
        except av.error.FFmpegError:
            container.seek(0, stream=st)
        ti = 0
        for fr in container.decode(st):
            pts = float(fr.pts * st.time_base) if fr.pts is not None else 0.0
            if pts < t0 - 0.02:
                continue
            if pts > t1 + 0.02:
                break
            if ti < len(targets) and pts >= targets[ti] - (0.5 / fps):
                g = fr.reformat(width=320, height=180, format="gray").to_ndarray().astype(np.float32)
                grays.append(g)
                ti += 1
                while ti < len(targets) and pts >= targets[ti] - (0.5 / fps):
                    ti += 1
            if ti >= len(targets):
                break
    return grays


# --- 30-Line Simple Threshold Script Baseline (standard ad-hoc engineering rules) ---
def baseline_30line_detect(
    state: np.ndarray,
    action: np.ndarray | None,
    cam_grays: dict[str, list[np.ndarray]],
    fps: float,
) -> dict[str, bool]:
    """~30-line conventional threshold QC script (MAD/sigma steps, global corr lag, naive pixel diff)."""
    n = state.shape[0]
    ds = np.abs(np.diff(state, axis=0))
    mad_s = np.median(np.abs(ds - np.median(ds, axis=0)), axis=0) * 1.4826
    spike = bool(np.any(ds > np.maximum.reduce([5.0 * mad_s, 4.0 * ds.std(axis=0), np.full(state.shape[1], 2.5)])))
    span = np.maximum(np.ptp(state, axis=0), 1e-3)
    vel = (ds / span).max(axis=1)
    mov = np.flatnonzero(vel > 0.01)
    idle_f = n if mov.size == 0 else int(mov[0]) + max(0, (n - 1) - int(mov[-1] + 1))
    idle = (idle_f / max(1, n) >= 0.15) or (idle_f / max(fps, 1.0) >= 2.0)

    lag = stall = False
    if action is not None and action.shape == state.shape and n >= 20:
        da = np.diff(action, axis=0)
        ds_v = np.diff(state, axis=0)
        best_k, best_c = 0, -1.0
        for k in range(0, min(10, n // 4)):
            x, y = (da[:-k] if k else da), (ds_v[k:] if k else ds_v)
            xc, yc = x - x.mean(0), y - y.mean(0)
            den = np.sqrt((xc * xc).sum(0) * (yc * yc).sum(0))
            ok = den > 1e-8
            c = float(((xc[:, ok] * yc[:, ok]).sum(0) / den[ok]).mean()) if ok.any() else 0.0
            if c > best_c:
                best_k, best_c = k, c
        lag = best_k >= 2 and best_c >= 0.75
        err = (np.abs(action - state) / span)[:-1].max(axis=1)
        st = (err > 0.25) & (vel < 0.01)
        cur = mx = 0
        for fl in st.tolist():
            cur = cur + 1 if fl else 0
            mx = max(mx, cur)
        stall = mx >= max(10, int(round(fps * 0.4)))

    freeze = vis = False
    for grays in cam_grays.values():
        if len(grays) < 2:
            continue
        means = [float(g.mean()) for g in grays]
        stds = [float(g.std()) for g in grays]
        diffs = [float(np.abs(grays[i] - grays[i - 1]).mean()) for i in range(1, len(grays))]
        laps = [float(np.var(-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])) for g in grays]
        if any(m < 8.0 and sd < 4.0 for m, sd in zip(means, stds)) or float(np.median(diffs)) < 1.0:
            freeze = True
        if min(laps) < 20.0 or max(float((g >= 248).mean()) for g in grays) >= 0.4 or max(abs(means[i] - means[i - 1]) for i in range(1, len(means))) >= 45.0:
            vis = True
    return {
        "tactile_or_signal_spike": spike,
        "head_tail_idle": idle,
        "severe_control_lag": lag,
        "camera_blackout_or_freeze": freeze,
        "visual_defect": vis,
        "control_stall_or_saturation": stall,
    }


def run_baseline_on_corpus(
    manifest: dict[str, Any],
    ds_paths: dict[str, Path],
) -> tuple[dict[str, dict[str, bool]], float]:
    t0 = time.perf_counter()
    preds: dict[str, dict[str, bool]] = {}
    for ds_meta in manifest["datasets"]:
        slug = str(ds_meta["slug"])
        ds_dir = ds_paths[slug]
        info = json.loads((ds_dir / "meta/info.json").read_text(encoding="utf-8"))
        fps = float(info["fps"])
        cams = [k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"]
        ep_rows: list[dict[str, Any]] = []
        for f in sorted((ds_dir / "meta/episodes").rglob("*.parquet")):
            ep_rows.extend(pq.read_table(f).to_pylist())
        ep_rows.sort(key=lambda r: int(r["episode_index"]))
        pq_cache: dict[tuple[int, int], pq.Table] = {}

        for em in ep_rows:
            ep_idx = int(em["episode_index"])
            key = (int(em["data/chunk_index"]), int(em["data/file_index"]))
            if key not in pq_cache:
                rel = info["data_path"].format(chunk_index=key[0], file_index=key[1])
                pq_cache[key] = pq.read_table(ds_dir / rel)
            tbl = pq_cache[key]
            sub = tbl.take(np.flatnonzero(tbl["episode_index"].to_numpy() == ep_idx).tolist())
            state = np.asarray(sub["observation.state"].to_pylist(), dtype=np.float64)
            action = np.asarray(sub["action"].to_pylist(), dtype=np.float64) if "action" in sub.column_names else None
            cam_grays = {c: _sample_camera_grays(ds_dir, info, em, c, n_samples=12) for c in cams}
            ep_id = f"{slug}:ep{ep_idx:03d}"
            preds[ep_id] = baseline_30line_detect(state, action, cam_grays, fps)
    return preds, time.perf_counter() - t0


def run_robodata_on_corpus(
    manifest: dict[str, Any],
    ds_paths: dict[str, Path],
    cache_dir: Path,
) -> tuple[dict[str, dict[str, bool]], float]:
    t0 = time.perf_counter()
    mgr = StudioManager(recipe_cache_root=cache_dir / "tmp_recipes")
    preds: dict[str, dict[str, bool]] = {}
    for ds_meta in manifest["datasets"]:
        slug = str(ds_meta["slug"])
        ds_dir = ds_paths[slug]
        session = mgr.open_dataset(kind="local", path=str(ds_dir.resolve()), start_deep_scan=True)
        deadline = time.perf_counter() + 180.0
        while session.deep_scan_status == "running" and time.perf_counter() < deadline:
            time.sleep(0.03)
        snap = session.snapshot()
        for ep in snap["episodes"]:
            ep_idx = int(ep["episode_index"])
            active_rules = {str(i["rule"]) for i in ep["issues"] if i.get("severity") != "info"}
            ep_id = f"{slug}:ep{ep_idx:03d}"
            preds[ep_id] = {
                cat: any(r in active_rules for r in mapped_rules)
                for cat, mapped_rules in ROBODATA_RULE_MAP.items()
            }
    return preds, time.perf_counter() - t0


def _score_binary(y_true: list[bool], y_pred: list[bool]) -> dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))
    tn = sum(1 for t, p in zip(y_true, y_pred) if (not t) and (not p))
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else None
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else None
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else (0.0 if (tp + fn) > 0 else None)
    fpr = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 1) if prec is not None else None,
        "recall": round(rec, 1) if rec is not None else None,
        "f1": round(f1, 1) if f1 is not None else None,
        "fpr": round(fpr, 1),
    }


def evaluate_system(
    manifest: dict[str, Any],
    preds: dict[str, dict[str, bool]],
    elapsed_s: float,
) -> dict[str, Any]:
    episodes = manifest["episodes"]
    total_frames = sum(int(ep["frames"]) for ep in episodes)
    per_cat: dict[str, Any] = {}
    for cat in CATEGORIES:
        yt = [bool(ep["ground_truth"][cat]) for ep in episodes]
        yp = [bool(preds[ep["id"]][cat]) for ep in episodes]
        per_cat[cat] = _score_binary(yt, yp)

    # Overall any-defect classification
    yt_any = [not bool(ep["clean_negative_control"]) for ep in episodes]
    yp_any = [any(preds[ep["id"]].values()) for ep in episodes]
    overall_any = _score_binary(yt_any, yp_any)

    # Clean negative-control subset FPR (overall, excluding wrist-f0 trap, and hard-control faults only)
    clean_eps = [ep for ep in episodes if ep["clean_negative_control"]]
    clean_fp_any = sum(1 for ep in clean_eps if any(preds[ep["id"]].values()))
    clean_fp_nonvis = sum(
        1 for ep in clean_eps
        if any(preds[ep["id"]][c] for c in CATEGORIES if c != "visual_defect")
    )
    hard_cats = ("tactile_or_signal_spike", "severe_control_lag", "camera_blackout_or_freeze", "control_stall_or_saturation")
    clean_fp_hard = sum(1 for ep in clean_eps if any(preds[ep["id"]][c] for c in hard_cats))
    clean_fp_by_cat = {
        cat: sum(1 for ep in clean_eps if preds[ep["id"]][cat])
        for cat in CATEGORIES
    }

    # Hard negative-trap audit
    traps: dict[str, dict[str, int]] = {}
    trap_cat_map = {
        "cohort_pd_servo_lead_3to4f": "severe_control_lag",
        "mechanical_gripper_bottom_out": "tactile_or_signal_spike",
        "moving_wrist_cam_white_table_f0": "visual_defect",
        "bimanual_parked_arm_static_wrist_cam": "camera_blackout_or_freeze",
        "parked_arm_zero_span_offset": "control_stall_or_saturation",
        "parked_gripper_zero_span_offset": "control_stall_or_saturation",
        "compliant_gripper_grasp_contact": "control_stall_or_saturation",
    }
    for trap_name, target_cat in trap_cat_map.items():
        matched = [ep for ep in episodes if trap_name in ep.get("hard_negative_traps", [])]
        if matched:
            fp_cnt = sum(1 for ep in matched if preds[ep["id"]][target_cat] and not ep["ground_truth"][target_cat])
            traps[trap_name] = {
                "category": target_cat,
                "fp": fp_cnt,
                "total": len(matched),
                "fpr_pct": round(fp_cnt / len(matched) * 100.0, 1),
            }

    return {
        "elapsed_s": round(elapsed_s, 2),
        "episodes_per_sec": round(len(episodes) / max(elapsed_s, 1e-6), 2),
        "frames_per_sec": round(total_frames / max(elapsed_s, 1e-6), 1),
        "per_category": per_cat,
        "overall_any_defect": overall_any,
        "clean_negative_controls": {
            "total_clean_episodes": len(clean_eps),
            "fp_any_defect": clean_fp_any,
            "fpr_any_pct": round(clean_fp_any / max(1, len(clean_eps)) * 100.0, 1),
            "fp_excluding_visual_trap": clean_fp_nonvis,
            "fpr_excluding_visual_trap_pct": round(clean_fp_nonvis / max(1, len(clean_eps)) * 100.0, 1),
            "fp_hard_control_only": clean_fp_hard,
            "fpr_hard_control_only_pct": round(clean_fp_hard / max(1, len(clean_eps)) * 100.0, 1),
            "fp_by_category": clean_fp_by_cat,
        },
        "hard_negative_trap_audit": traps,
    }


def _fmt_pct(val: float | None) -> str:
    return f"{val:5.1f}%" if val is not None else "  N/A "


def print_report(manifest: dict[str, Any], base_res: dict[str, Any], rd_res: dict[str, Any]) -> None:
    s = manifest["summary"]
    print("=" * 98)
    print(
        f"Wild-RoboQC Bench v1 | {s['total_episodes']} Real Robot Episodes "
        f"({s['total_frames']:,} frames) | {s['datasets_count']} Pinned HF Datasets | ZERO Injection"
    )
    print("=" * 98)
    print(
        f"{'Defect Category':28s} | {'Pos/Neg':7s} | "
        f"{'30L-Base P / R / F1 / FPR':27s} | {'RoboData P / R / F1 / FPR':27s}"
    )
    print("-" * 98)
    for cat in CATEGORIES:
        b = base_res["per_category"][cat]
        r = rd_res["per_category"][cat]
        pos = b["tp"] + b["fn"]
        neg = b["fp"] + b["tn"]
        b_s = f"{_fmt_pct(b['precision'])}/{_fmt_pct(b['recall'])}/{_fmt_pct(b['f1'])}/{b['fpr']:4.1f}%"
        r_s = f"{_fmt_pct(r['precision'])}/{_fmt_pct(r['recall'])}/{_fmt_pct(r['f1'])}/{r['fpr']:4.1f}%"
        print(f"{cat:28s} | {pos:3d}/{neg:<3d} | {b_s:27s} | {r_s:27s}")
    print("-" * 98)
    b_any, r_any = base_res["overall_any_defect"], rd_res["overall_any_defect"]
    print(
        f"{'OVERALL (any defect)':28s} | {b_any['tp']+b_any['fn']:3d}/{b_any['fp']+b_any['tn']:<3d} | "
        f"{_fmt_pct(b_any['precision'])}/{_fmt_pct(b_any['recall'])}/{_fmt_pct(b_any['f1'])}/{b_any['fpr']:4.1f}% | "
        f"{_fmt_pct(r_any['precision'])}/{_fmt_pct(r_any['recall'])}/{_fmt_pct(r_any['f1'])}/{r_any['fpr']:4.1f}%"
    )

    bc, rc = base_res["clean_negative_controls"], rd_res["clean_negative_controls"]
    print(f"\nClean Negative-Control FPR ({bc['total_clean_episodes']} verified clean real episodes):")
    print(
        f"  30-Line Baseline: any={bc['fp_any_defect']}/{bc['total_clean_episodes']} ({bc['fpr_any_pct']}%) | "
        f"hard_signal/ctrl={bc['fp_hard_control_only']}/{bc['total_clean_episodes']} ({bc['fpr_hard_control_only_pct']}%) | "
        f"by cat: {bc['fp_by_category']}"
    )
    print(
        f"  RoboData Studio : any={rc['fp_any_defect']}/{rc['total_clean_episodes']} ({rc['fpr_any_pct']}%) | "
        f"hard_signal/ctrl={rc['fp_hard_control_only']}/{rc['total_clean_episodes']} ({rc['fpr_hard_control_only_pct']}%) | "
        f"by cat: {rc['fp_by_category']}"
    )

    print("\nHard Real-World Negative-Trap FP Audit:")
    for trap, bt in base_res["hard_negative_trap_audit"].items():
        rt = rd_res["hard_negative_trap_audit"][trap]
        print(
            f"  {trap:38s} ({bt['category']:27s}): "
            f"30L={bt['fp']:2d}/{bt['total']:<2d} ({bt['fpr_pct']:5.1f}%) | "
            f"RoboData={rt['fp']:2d}/{rt['total']:<2d} ({rt['fpr_pct']:5.1f}%)"
        )

    print(
        f"\nThroughput: 30L-Baseline={base_res['elapsed_s']}s ({base_res['frames_per_sec']} fps) | "
        f"RoboData={rd_res['elapsed_s']}s ({rd_res['frames_per_sec']} fps, {rd_res['episodes_per_sec']} ep/s)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "benchmarks" / "wild_roboqc_v1.json")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "work" / "wild_roboqc")
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "work" / "wild_roboqc" / "wild_roboqc_results.json")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    ds_paths = {str(d["slug"]): resolve_dataset_dir(d, args.cache_dir) for d in manifest["datasets"]}

    base_preds, base_s = run_baseline_on_corpus(manifest, ds_paths)
    rd_preds, rd_s = run_robodata_on_corpus(manifest, ds_paths, args.cache_dir)

    base_res = evaluate_system(manifest, base_preds, base_s)
    rd_res = evaluate_system(manifest, rd_preds, rd_s)
    print_report(manifest, base_res, rd_res)

    payload = {
        "benchmark": "wild_roboqc_v1",
        "manifest_path": str(args.manifest),
        "corpus_summary": manifest["summary"],
        "baseline_30line": base_res,
        "robodata": rd_res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full JSON results -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
