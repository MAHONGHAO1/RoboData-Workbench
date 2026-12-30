"""Gate-0 zero-GPU raw LIBERO HDF5 auditor (multi-file HDF5 + no-op + language QC + CPCC + Block-QA).

Supports offline auditing of a local raw LIBERO HDF5 directory (or synthetic test dir) as well as
optional download from the official HuggingFace mirror `yifengzhu-hf/LIBERO-datasets`.
Outputs per-task mid-episode no-op ratios, CPCC/QC anomaly rates, visual Block-QA defect rates,
and the Gate-0 dynamic Arm C2 cutoff recommendation (< 2% visual/hard-failure rate => skip Arm C2
on zero-injection Track 7A/7B and focus Arm C2 on Track 7C mixed faults).
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robodata.studio.block_qa import evaluate_block_qa_gate
from robodata.studio.cohort_curation import compute_cohort_curation
from robodata.studio.engine import StudioManager
from robodata.studio.hdf5_loader import load_hdf5_dataset, probe_hdf5
from robodata.studio.language_qc import analyze_dataset_language_quality
from robodata.studio.noop_filter import detect_mid_noop_mask

HF_LIBERO_REPO_ID = "yifengzhu-hf/LIBERO-datasets"
VALID_LIBERO_SUITES = ("libero_spatial", "libero_10", "libero_object", "libero_goal", "libero_90")
DEFAULT_CACHE_DIR = REPO_ROOT / "work" / "libero_raw"


def download_libero_suites(suites: list[str], cache_dir: Path) -> Path:
    """Download raw uncleaned LIBERO HDF5 suites from HuggingFace (`yifengzhu-hf/LIBERO-datasets`)."""
    unknown = [s for s in suites if s not in VALID_LIBERO_SUITES]
    if unknown:
        raise ValueError(f"Unknown LIBERO suite(s): {unknown}. Valid: {VALID_LIBERO_SUITES}")
    try:
        hf_hub = importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for --download-suites (pip/uv install huggingface_hub)."
        ) from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    patterns = [f"{s}/*" for s in suites]
    hf_hub.snapshot_download(
        repo_id=HF_LIBERO_REPO_ID,
        repo_type="dataset",
        local_dir=str(cache_dir),
        allow_patterns=patterns,
    )
    return cache_dir


def _discover_suite_dirs(data_root: Path, requested_suites: list[str] | None = None) -> list[tuple[str, Path]]:
    root = data_root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root}")
    if root.is_file():
        return [(root.stem, root)]

    direct_h5 = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".hdf5", ".h5"}]
    if direct_h5:
        return [(root.name, root)]

    suite_dirs: list[tuple[str, Path]] = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if requested_suites and sub.name not in requested_suites:
            continue
        if any(f.is_file() and f.suffix.lower() in {".hdf5", ".h5"} for f in sub.iterdir()):
            suite_dirs.append((sub.name, sub))
    if not suite_dirs:
        raise ValueError(f"No .hdf5/.h5 files found directly or 1-level below {root}")
    return suite_dirs


def _rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def _audit_episode_visual_qa(cached: dict[str, Any], cameras: list[str], *, fps: float, stride: int) -> dict[str, Any]:
    if stride <= 0 or not cameras:
        return {"checked": False, "has_defect": False, "dominant_defect": "skipped"}
    providers = cached.get("frame_providers") or {}
    cam = next((c for c in cameras if c in providers), None)
    if cam is None:
        return {"checked": False, "has_defect": False, "dominant_defect": "no_camera"}
    prov = providers[cam]
    n_frames = int(getattr(prov, "frame_count", 0) or 0)
    if n_frames <= 0:
        return {"checked": False, "has_defect": False, "dominant_defect": "empty"}
    indices = list(range(0, n_frames, max(1, stride)))
    if indices[-1] != n_frames - 1:
        indices.append(n_frames - 1)
    grays = [_rgb_to_luma(prov.get_rgb(i)) for i in indices]
    res = evaluate_block_qa_gate(grays, fps=max(1.0, fps / max(1, stride)))
    return {
        "checked": True,
        "camera": cam,
        "sampled_frames": len(grays),
        "has_defect": bool(res["has_defect"]),
        "dominant_defect": str(res["dominant_defect"]),
        "seq_score": float(res["seq_score"]),
    }


def _aggregate_per_task_stats(ep_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = {}
    for rec in ep_records:
        by_task.setdefault(str(rec["task"]), []).append(rec)
    rows: list[dict[str, Any]] = []
    for task, items in sorted(by_task.items()):
        n = len(items)
        active_sum = sum(int(it["active_frames"]) for it in items)
        noop_sum = sum(int(it["noop_dropped"]) for it in items)
        ratios = [float(it["mid_noop_ratio"]) for it in items]
        rows.append({
            "task": task,
            "episodes": n,
            "total_active_frames": active_sum,
            "total_noop_frames": noop_sum,
            "noop_ratio_mean": round(float(np.mean(ratios)), 4) if ratios else 0.0,
            "noop_ratio_p95": round(float(np.percentile(ratios, 95)), 4) if ratios else 0.0,
            "noop_ratio_global": round(float(noop_sum) / float(max(1, active_sum)), 4),
            "cpcc_drop_count": sum(1 for it in items if it["cpcc_action"] == "drop"),
            "stage1_error_count": sum(1 for it in items if it["stage1_grade"] == "error"),
            "triage_flagged_count": sum(1 for it in items if it["triage_flagged"]),
            "visual_defect_count": sum(1 for it in items if it["visual_defect"]),
        })
    return rows


def audit_libero_suite(
    suite_name: str,
    suite_dir: Path,
    *,
    max_episodes: int | None,
    visual_stride: int,
) -> dict[str, Any]:
    """Run zero-GPU Gate-0 audit on one raw LIBERO HDF5 suite directory."""
    t0 = time.perf_counter()
    probe = probe_hdf5(suite_dir)
    loaded = load_hdf5_dataset(suite_dir, probe["suggested_mapping"], max_episodes=max_episodes)

    with tempfile.TemporaryDirectory(prefix=f"robodata_gate0_{suite_name}_") as tmp_dir:
        tmp = Path(tmp_dir)
        manager = StudioManager(
            recipe_cache_root=tmp / "recipes",
            mapping_cache_root=tmp / "mappings",
        )
        session = manager.open_dataset(
            kind="local",
            path=str(suite_dir),
            start_deep_scan=False,
            ignore_sidecar=True,
            max_episodes=max_episodes,
        )
        insights = session.insights()
        ep_summaries = [dict(ep) for ep in session.episodes.values()]
        ep_summaries.sort(key=lambda e: int(e["episode_index"]))
        eff_mats = {
            int(ep["episode_index"]): (
                (session.episodes_cache.get(int(ep["episode_index"])) or {}).get("state"),
                (session.episodes_cache.get(int(ep["episode_index"])) or {}).get("action"),
            )
            for ep in ep_summaries
        }
        cpcc = compute_cohort_curation(
            ep_summaries,
            eff_mats,
            trims={},
            task_overrides={},
            action_conflicts=insights.get("action_conflicts") or {},
            outcome_triage=insights.get("outcome_triage") or {},
            feature_names=session.feature_names,
            fps=float(session.fps),
        )
        lang_qc = analyze_dataset_language_quality(ep_summaries)

        triage_ids = {
            int(it["episode_index"])
            for it in ((insights.get("outcome_triage") or {}).get("flagged_episodes") or ())
        }
        cpcc_by_ep = {int(r["episode_index"]): r for r in (cpcc.get("episodes") or ())}
        ep_records: list[dict[str, Any]] = []
        for ep in ep_summaries:
            ep_idx = int(ep["episode_index"])
            cached = session.episodes_cache.get(ep_idx) or {}
            noop = detect_mid_noop_mask(
                cached.get("state"),
                cached.get("action"),
                ep_meta=ep,
                feature_names=session.feature_names,
                fps=float(session.fps),
            )
            vis = _audit_episode_visual_qa(cached, list(session.cameras), fps=float(session.fps), stride=visual_stride)
            cpcc_row = cpcc_by_ep.get(ep_idx) or {}
            ep_records.append({
                "episode_index": ep_idx,
                "task": str(ep.get("task") or ""),
                "frames": int(ep.get("row_count") or 0),
                "action_space": str(noop["space"]),
                "active_frames": int(noop["active_frames"]),
                "noop_dropped": int(noop["dropped_count"]),
                "mid_noop_ratio": float(noop["mid_noop_ratio"]),
                "stage1_score": int(ep.get("score") or 0),
                "stage1_grade": str(ep.get("grade") or "good"),
                "triage_flagged": ep_idx in triage_ids,
                "visual_defect": bool(vis["has_defect"]),
                "visual_dominant_defect": str(vis["dominant_defect"]),
                "cpcc_action": str(cpcc_row.get("recommended_action") or "keep"),
                "cpcc_score": float(cpcc_row.get("curation_score") or 0.0),
            })

    n_eps = len(ep_records)
    total_active = sum(r["active_frames"] for r in ep_records)
    total_noop = sum(r["noop_dropped"] for r in ep_records)
    n_stage1_err = sum(1 for r in ep_records if r["stage1_grade"] == "error")
    n_stage1_warn = sum(1 for r in ep_records if r["stage1_grade"] == "warn")
    n_triage = sum(1 for r in ep_records if r["triage_flagged"])
    n_vis_def = sum(1 for r in ep_records if r["visual_defect"])
    n_hard_or_vis = sum(
        1 for r in ep_records if r["stage1_grade"] == "error" or r["visual_defect"] or r["triage_flagged"]
    )
    return {
        "suite": suite_name,
        "path": str(suite_dir),
        "layout": probe["layout"],
        "fps": float(loaded["fps"]),
        "cameras": list(loaded["cameras"]),
        "episodes_audited": n_eps,
        "total_active_frames": total_active,
        "total_noop_frames": total_noop,
        "global_mid_noop_ratio": round(float(total_noop) / float(max(1, total_active)), 4),
        "stage1_error_episodes": n_stage1_err,
        "stage1_warning_episodes": n_stage1_warn,
        "outcome_triage_flagged_episodes": n_triage,
        "visual_defect_episodes": n_vis_def,
        "hard_or_visual_failure_episodes": n_hard_or_vis,
        "hard_or_visual_failure_rate_pct": round(100.0 * n_hard_or_vis / max(1, n_eps), 2),
        "cpcc_summary": {
            "recommended_keep": int(cpcc["recommended_keep_count"]),
            "recommended_drop": int(cpcc["recommended_drop_count"]),
            "drop_rate_pct": round(100.0 * int(cpcc["recommended_drop_count"]) / max(1, n_eps), 2),
            "coverage_before_pct": float(cpcc["coverage_before_pct"]),
            "coverage_after_pct": float(cpcc["coverage_after_pct"]),
            "coverage_retention_pct": float(cpcc["coverage_retention_pct"]),
        },
        "language_qc": {
            "unique_task_count": int(lang_qc["unique_task_count"]),
            "missing_or_placeholder_count": len(lang_qc["missing_or_placeholder_episodes"]),
            "phrasing_cluster_count": len(lang_qc["phrasing_clusters"]),
            "imbalance_flagged": lang_qc["imbalance_info"] is not None,
        },
        "per_task": _aggregate_per_task_stats(ep_records),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def build_gate0_assessment(suite_reports: list[dict[str, Any]], *, cutoff_pct: float) -> dict[str, Any]:
    """Compute Gate-0 dynamic Arm C2 cutoff decision across all audited suites."""
    total_eps = sum(int(r["episodes_audited"]) for r in suite_reports)
    total_active = sum(int(r["total_active_frames"]) for r in suite_reports)
    total_noop = sum(int(r["total_noop_frames"]) for r in suite_reports)
    total_hard_or_vis = sum(int(r["hard_or_visual_failure_episodes"]) for r in suite_reports)
    total_cpcc_drop = sum(int(r["cpcc_summary"]["recommended_drop"]) for r in suite_reports)
    fail_rate = round(100.0 * total_hard_or_vis / max(1, total_eps), 2)
    skip_c2_raw = fail_rate < cutoff_pct
    return {
        "total_episodes": total_eps,
        "total_active_frames": total_active,
        "total_noop_frames": total_noop,
        "global_mid_noop_ratio_pct": round(100.0 * total_noop / max(1, total_active), 2),
        "cpcc_recommended_drop_episodes": total_cpcc_drop,
        "cpcc_drop_rate_pct": round(100.0 * total_cpcc_drop / max(1, total_eps), 2),
        "hard_or_visual_failure_episodes": total_hard_or_vis,
        "hard_or_visual_failure_rate_pct": fail_rate,
        "arm_c2_cutoff_pct": cutoff_pct,
        "decision": "skip_arm_c2_on_raw_focus_track7c" if skip_c2_raw else "run_arm_c2_on_raw_and_track7c",
        "recommendation": (
            f"Estimated visual/hard-failure rate ({fail_rate:.2f}%) < {cutoff_pct:.1f}% cutoff: "
            "skip Arm C2 (VLM review) on zero-injection Track 7A/7B and focus Arm C2 GPU budget on Track 7C mixed faults."
            if skip_c2_raw
            else f"Estimated visual/hard-failure rate ({fail_rate:.2f}%) >= {cutoff_pct:.1f}% cutoff: "
            "keep Arm C2 (VLM 1x3 review) active on both zero-injection raw tracks and Track 7C."
        ),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    gate = report["gate0_assessment"]
    lines = [
        "# Gate-0 Raw LIBERO HDF5 Audit Report",
        "",
        f"- **Data Root**: `{report['data_root']}`",
        f"- **Total Episodes Audited**: `{gate['total_episodes']}`",
        f"- **Global Mid-Episode No-Op Ratio**: `{gate['global_mid_noop_ratio_pct']:.2f}%` "
        f"(`{gate['total_noop_frames']}/{gate['total_active_frames']}` frames)",
        f"- **CPCC Recommended Drop Rate**: `{gate['cpcc_drop_rate_pct']:.2f}%` "
        f"(`{gate['cpcc_recommended_drop_episodes']}/{gate['total_episodes']}` eps)",
        f"- **Visual / Hard Failure Rate**: `{gate['hard_or_visual_failure_rate_pct']:.2f}%` "
        f"(cutoff `{gate['arm_c2_cutoff_pct']:.1f}%`)",
        f"- **Gate-0 Decision**: `{gate['decision']}` -- {gate['recommendation']}",
        "",
        "## Per-Suite Summary",
        "",
        "| Suite | Eps | Mid No-Op % | CPCC Drop % | Cov Retention % | Visual/Hard Fail % | Phrasing Clusters |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report["suites"]:
        cp = s["cpcc_summary"]
        lq = s["language_qc"]
        lines.append(
            f"| `{s['suite']}` | {s['episodes_audited']} | {s['global_mid_noop_ratio'] * 100:.2f}% "
            f"| {cp['drop_rate_pct']:.2f}% | {cp['coverage_retention_pct']:.1f}% "
            f"| {s['hard_or_visual_failure_rate_pct']:.2f}% | {lq['phrasing_cluster_count']} |"
        )
    lines.extend(["", "## Per-Task Mid-No-Op & Anomaly Breakdown", ""])
    lines.append("| Suite | Task | Eps | No-Op % | CPCC Drop | Visual Defect | Stage-1 Err |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for s in report["suites"]:
        for t in s["per_task"]:
            lines.append(
                f"| `{s['suite']}` | {t['task']} | {t['episodes']} | {t['noop_ratio_global'] * 100:.2f}% "
                f"| {t['cpcc_drop_count']} | {t['visual_defect_count']} | {t['stage1_error_count']} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate-0 zero-GPU raw LIBERO HDF5 auditor.")
    parser.add_argument("--data-root", type=str, default=None, help="Local raw LIBERO HDF5 directory.")
    parser.add_argument(
        "--download-suites",
        nargs="+",
        choices=list(VALID_LIBERO_SUITES),
        default=None,
        help="Optional suites to download from yifengzhu-hf/LIBERO-datasets before auditing.",
    )
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR), help="Download cache directory.")
    parser.add_argument("--max-episodes", type=int, default=None, help="Optional max episodes per suite.")
    parser.add_argument(
        "--visual-stride",
        type=int,
        default=4,
        help="Frame stride for pure-NumPy Block-QA visual scan (0 disables visual scan).",
    )
    parser.add_argument(
        "--arm-c2-cutoff-pct",
        type=float,
        default=2.0,
        help="Dynamic Gate-0 Arm C2 cutoff percentage (default 2.0%%).",
    )
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON report output path.")
    parser.add_argument("--output-md", type=str, default=None, help="Optional Markdown report output path.")
    args = parser.parse_args(argv)

    if args.download_suites:
        root_dir = download_libero_suites(list(args.download_suites), Path(args.cache_dir).expanduser().resolve())
    elif args.data_root:
        root_dir = Path(args.data_root).expanduser().resolve()
    else:
        parser.error("Provide either --data-root <path> or --download-suites <suite ...>.")
        return 2

    suites = _discover_suite_dirs(root_dir, requested_suites=args.download_suites)
    suite_reports = [
        audit_libero_suite(
            name, sdir, max_episodes=args.max_episodes, visual_stride=max(0, int(args.visual_stride)),
        )
        for name, sdir in suites
    ]
    report = {
        "data_root": str(root_dir),
        "hf_repo_id": HF_LIBERO_REPO_ID,
        "suites": suite_reports,
        "gate0_assessment": build_gate0_assessment(suite_reports, cutoff_pct=float(args.arm_c2_cutoff_pct)),
    }

    if args.output_json:
        p_json = Path(args.output_json).expanduser().resolve()
        p_json.parent.mkdir(parents=True, exist_ok=True)
        p_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        p_md = Path(args.output_md).expanduser().resolve()
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(render_markdown_report(report), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
