#!/usr/bin/env python3
"""Pure-Python zero-TensorFlow BridgeData V2 RLDS quality audit script.

Uses RoboData's native `StudioManager` + `rlds_loader.py` + `block_qa.py` directly on
BridgeData V2 `.tfrecord` shards (zero `tensorflow` import). Supports `--data-dir`,
`--sample-url` (Berkeley RAIL shard or `default`), and `--synthetic-smoke` (offline).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import platform
import shutil
import struct
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
import requests

from robodata.config import APP_VERSION, PROJECT_ROOT, RULE_VERSION
from robodata.studio.engine import StudioManager
from robodata.studio.rlds_loader import discover_rlds_files, iter_tfrecord_examples, probe_rlds
from robodata.studio.visual_qc import run_deep_visual_audit_episode

DEFAULT_BRIDGE_BASE_URL = (
    "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/"
)
DEFAULT_SAMPLE_SHARD = "bridge_dataset-train.tfrecord-00597-of-01024"
DEFAULT_BRIDGE_FPS = 5.0


def _varint(val: int) -> bytes:
    val = val + (1 << 64) if val < 0 else val
    out = bytearray()
    while True:
        b, val = val & 0x7F, val >> 7
        out.append(b | 0x80 if val else b)
        if not val:
            return bytes(out)


def _pb_ld(fno: int, data: bytes) -> bytes:
    return _varint((fno << 3) | 2) + _varint(len(data)) + data


def _build_tf_example(features: dict[str, tuple[str, list[Any]]]) -> bytes:
    entries = bytearray()
    for key, (kind, vals) in features.items():
        if kind == "bytes":
            feat = _pb_ld(1, b"".join(_pb_ld(1, bytes(v)) for v in vals))
        elif kind == "float":
            feat = _pb_ld(2, _pb_ld(1, struct.pack(f"<{len(vals)}f", *[float(v) for v in vals])))
        else:
            feat = _pb_ld(3, _pb_ld(1, b"".join(_varint(int(v)) for v in vals)))
        entries.extend(_pb_ld(1, _pb_ld(1, key.encode("utf-8")) + _pb_ld(2, feat)))
    return _pb_ld(1, bytes(entries))


def _make_kitchen_jpeg(ep: int, f: int, *, blackout: bool = False, blur: bool = False, glare: bool = False) -> bytes:
    h = w = 128
    if blackout:
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
    else:
        yy, xx = np.mgrid[0:h, 0:w]
        chk = (((xx // 8) + (yy // 8)) % 2) * 38
        rgb = np.stack([
            np.clip(95 + (xx * 90) // w + chk + ((ep * 17 + f * 3) % 25), 0, 255),
            np.clip(80 + (yy * 95) // h + chk // 2 + ((f * 2) % 20), 0, 255),
            np.clip(75 + ((xx ^ yy) % 60) + ((ep * 13) % 30), 0, 255),
        ], axis=-1).astype(np.uint8)
        cx, cy = int(28 + (f * 2 + ep * 7) % 72), int(28 + (f + ep * 11) % 72)
        rgb[max(0, cy - 8) : min(h, cy + 8), max(0, cx - 8) : min(w, cx + 8)] = (210, 65, 50)
    img = Image.fromarray(rgb, mode="RGB")
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=6.5))
    elif glare:
        img = Image.fromarray(np.clip(np.asarray(img, dtype=np.float32) * 0.15 + 245.0, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _synthetic_trajectory(ep_idx: int) -> tuple[str, np.ndarray, np.ndarray, list[bytes]]:
    if ep_idx == 15:
        return _synthetic_trajectory(0)  # exact duplicate of ep 0
    task = "put spoon on towel" if ep_idx % 2 == 0 else "put carrot on plate"
    n_steps = 8 if ep_idx == 11 else (46 if ep_idx == 12 else 36)
    t, ang = np.linspace(0.0, 1.0, n_steps, dtype=np.float32), (ep_idx + 1) * 0.62
    state = np.zeros((n_steps, 7), dtype=np.float32)
    state[:, 0] = 0.15 + 0.08 * (ep_idx % 4) + 0.18 * np.cos(ang) * np.sin(np.pi * t * (0.7 + 0.05 * ep_idx))
    state[:, 1] = -0.18 + 0.09 * ((ep_idx // 4) % 4) + 0.16 * np.sin(ang) * (t ** (0.8 + 0.07 * (ep_idx % 5)))
    state[:, 2] = 0.12 + 0.06 * np.sin(np.pi * t + 0.25 * ep_idx)
    state[:, 3], state[:, 4] = 0.08 * np.sin(np.pi * t + ep_idx * 0.35), 0.06 * np.cos(np.pi * t + ep_idx * 0.25)
    state[:, 6] = np.where((t >= 0.30) & (t <= 0.78), 0.0, 1.0).astype(np.float32)
    if ep_idx == 12:
        state[:10], state[18:29], state[-9:] = state[0], state[18], state[-1]
    elif ep_idx in (13, 14):
        task, sign, div = "put spoon on towel", (1.0 if ep_idx == 13 else -1.0), np.maximum(0.0, t - 0.35)
        state[:, 0] = 0.25 + 0.10 * np.minimum(t, 0.35) + sign * 0.32 * div
        state[:, 1] = 0.02 + 0.06 * np.minimum(t, 0.35) + sign * 0.26 * div
        state[:, 2], state[:, 3:6], state[:, 6] = 0.14 + 0.04 * np.sin(np.pi * t), 0.0, 1.0
    action = np.zeros_like(state)
    action[:-1, :6], action[:, 6] = state[1:, :6] - state[:-1, :6], state[:, 6]
    frames = [
        _make_kitchen_jpeg(
            ep_idx, f, blackout=(ep_idx == 8 and n_steps // 3 <= f <= (2 * n_steps) // 3),
            blur=(ep_idx == 9 and f >= n_steps // 4), glare=(ep_idx == 10 and n_steps // 4 <= f <= (3 * n_steps) // 4),
        )
        for f in range(n_steps)
    ]
    return task, state, action, frames


def generate_synthetic_bridge_rlds(out_dir: Path, n_episodes: int = 16) -> Path:
    """Create a BridgeData V2-schema RLDS `.tfrecord` shard for offline zero-TF verification."""
    ver_dir = out_dir / "1.0.0"
    shutil.rmtree(ver_dir, ignore_errors=True)
    ver_dir.mkdir(parents=True, exist_ok=True)
    (ver_dir / "dataset_info.json").write_text('{"name":"bridge_synthetic_smoke","description":"5 Hz"}', encoding="utf-8")
    with open(ver_dir / "bridge_dataset-synthetic.tfrecord-00000-of-00001", "wb") as fh:
        for ei in range(n_episodes):
            task, state, action, frames = _synthetic_trajectory(ei)
            n = int(state.shape[0])
            ex = _build_tf_example({
                "steps/observation/state": ("float", state.reshape(-1).tolist()),
                "steps/action": ("float", action.reshape(-1).tolist()),
                "steps/observation/image_0": ("bytes", frames),
                "steps/is_first": ("int64", [1] + [0] * (n - 1)), "steps/is_last": ("int64", [0] * (n - 1) + [1]),
                "steps/is_terminal": ("int64", [0] * (n - 1) + [1]),
                "steps/language_instruction": ("bytes", [task.encode("utf-8")] * n),
                "episode_metadata/has_image_0": ("int64", [1]), "episode_metadata/has_language": ("int64", [1]),
            })
            fh.write(struct.pack("<QI", len(ex), 0) + ex + struct.pack("<I", 0))
    return ver_dir


def _stream_exact_tfrecords(resp: requests.Response, dest: Path, max_records: int | None) -> int:
    raw = resp.raw
    raw.decode_content = True
    written, tmp = 0, dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as fh:
        while max_records is None or written < max_records:
            hdr = raw.read(12)
            if not hdr:
                break
            if len(hdr) < 12:
                raise ValueError("Truncated TFRecord header during stream download")
            rem = struct.unpack("<QI", hdr)[0] + 4
            fh.write(hdr)
            while rem > 0:
                chunk = raw.read(min(262_144, rem))
                if not chunk:
                    raise ValueError("Truncated TFRecord payload during stream download")
                fh.write(chunk)
                rem -= len(chunk)
            written += 1
    tmp.replace(dest)
    return written


def download_sample_bridge_shard(sample_url: str, out_dir: Path, *, max_episodes: int | None = None) -> Path:
    """Download 1 real BridgeData V2 TFRecord shard (or first K intact records) from Berkeley RAIL."""
    ver_dir = out_dir / "1.0.0"
    ver_dir.mkdir(parents=True, exist_ok=True)
    raw = sample_url.strip()
    base_url = DEFAULT_BRIDGE_BASE_URL if raw.lower() == "default" else (raw if raw.endswith("/") else raw.rsplit("/", 1)[0] + "/")
    shard_url = base_url + DEFAULT_SAMPLE_SHARD if (raw.lower() == "default" or raw.endswith("/")) else raw
    dest = ver_dir / shard_url.rsplit("/", 1)[-1]
    if not dest.is_file() or dest.stat().st_size == 0:
        cap = f"first {max_episodes} records" if max_episodes else "full shard"
        print(f"[download] Streaming real BridgeData V2 ({cap}): {shard_url}", flush=True)
        with requests.get(shard_url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            n_rec = _stream_exact_tfrecords(resp, dest, max_episodes)
        print(f"[download] Saved {n_rec} real TFRecord episode(s) ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
    for meta_name in ("dataset_info.json", "features.json"):
        mp = ver_dir / meta_name
        if not mp.is_file():
            try:
                r = requests.get(base_url + meta_name, timeout=20)
                if r.ok:
                    mp.write_bytes(r.content)
            except requests.RequestException:
                pass
    return ver_dir


def _inspect_bridge_metadata(shards: list[Path], max_episodes: int | None) -> dict[str, Any]:
    """Detect real active cameras (non-dummy JPEG >2.5 KB) & non-empty language coverage."""
    cam_counts, has_lang, total = Counter(), 0, 0
    for shard in shards:
        for feat in iter_tfrecord_examples(shard):
            if max_episodes and total >= max_episodes:
                break
            total += 1
            for k in range(4):
                vals = feat.get(f"steps/observation/image_{k}", ("", []))[1]
                if vals and (int(vals[0][2]) if isinstance(vals[0], tuple) else len(vals[0])) > 2500:
                    cam_counts[f"image_{k}"] += 1
            lvals = feat.get("steps/language_instruction", ("", []))[1]
            if lvals and isinstance(lvals[0], (bytes, bytearray)) and bytes(lvals[0]).decode("utf-8", "ignore").strip():
                has_lang += 1
        if max_episodes and total >= max_episodes:
            break
    return {
        "scanned_records": total, "has_language_count": has_lang,
        "has_language_pct": round(100.0 * has_lang / max(1, total), 1),
        "active_cameras": {f"image_{k}": cam_counts.get(f"image_{k}", 0) for k in range(4)},
    }


def _compute_mid_hesitation_ratio(state: np.ndarray | None, action: np.ndarray | None) -> float:
    mat = state if (isinstance(state, np.ndarray) and state.ndim == 2 and state.shape[0] >= 8) else action
    if mat is None or mat.ndim != 2 or mat.shape[0] < 8 or not np.isfinite(mat).all():
        return 0.0
    d = int(mat.shape[1])
    vel = np.linalg.norm(np.diff(mat[:, : max(1, d - 1) if d in (6, 7, 8) else d].astype(np.float64), axis=0), axis=1)
    scale = float(np.percentile(vel, 90))
    if scale < 1e-6:
        return 1.0
    act = np.flatnonzero(vel > scale * 0.12)
    if act.size < 4 or int(act[-1]) - int(act[0]) < 4:
        return 0.0
    s0, s1 = int(act[0]), int(act[-1])
    paused = vel[s0 : s1 + 1] <= scale * 0.08
    if d in (6, 7, 8):
        g_vel = np.abs(np.diff(mat[:, d - 1].astype(np.float64)))[s0 : s1 + 1]
        paused = paused & (g_vel <= max(float(np.ptp(mat[:, d - 1])) * 0.08, 1e-3))
    return round(float(np.mean(paused)), 4)


def _summarize_block_qa(session: Any, *, sample_fps: float, max_episodes: int) -> tuple[dict[str, Any], dict[int, dict[str, Any]], float]:
    t0, dom_counts, scores, flagged, per_ep = time.perf_counter(), Counter(), [], [], {}
    ep_ids = sorted(session.episodes.keys())[:max_episodes]
    for ei in ep_ids:
        cached = session.episodes_cache.get(ei) or {}
        res = run_deep_visual_audit_episode(
            cameras=session.cameras, media_kind=session.media_kind, cam_paths=cached.get("camera_paths") or {},
            cam_segments=cached.get("camera_segments") or {}, frame_providers=cached.get("frame_providers") or {},
            expected_frames=int(session.episodes[ei].get("row_count") or 0), fps=session.fps, sample_fps=sample_fps, max_samples_per_cam=90,
        )
        doms = [str(v.get("dominant_defect") or "clean") for v in res["cameras"].values()]
        bvals = [float(v["block_qa_score"]) for v in res["cameras"].values() if v.get("block_qa_score") is not None]
        dom, bsc = next((d for d in doms if d != "clean"), "clean"), (max(bvals) if bvals else 0.0)
        scores.append(bsc)
        dom_counts[dom] += 1
        if dom != "clean":
            flagged.append(ei)
        per_ep[ei] = {"dominant_defect": dom, "seq_score": round(bsc, 3), "issues": len(res["issues"])}
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "audited_episodes": len(ep_ids), "flagged_episodes_count": len(flagged), "flagged_episode_indices": flagged[:30],
        "dominant_defect_counts": dict(dom_counts), "mean_seq_score": round(float(np.mean(scores)), 3) if scores else 0.0,
        "p95_seq_score": round(float(np.percentile(scores, 95)), 3) if scores else 0.0, "elapsed_ms": ms,
    }, per_ep, ms


def _extract_cpcc_summary(
    insights: dict[str, Any], episodes: list[dict[str, Any]], hesitation_map: dict[int, float], keep_ratio: float | None
) -> dict[str, Any]:
    native = insights.get("cohort_curation")
    if isinstance(native, dict) and native:
        drops = [int(i) for i in (native.get("recommended_drop_indices") or [])]
        cov_before = native.get("coverage_before_pct")
        cov_after, cov_ret = native.get("coverage_after_pct"), native.get("coverage_retention_pct")
        dropped_reasons = list(native.get("dropped_reasons") or [])
        if keep_ratio is not None:
            try:
                from robodata.studio.cohort_curation import apply_keep_ratio_to_curation
            except ImportError:
                apply_keep_ratio_to_curation = None
            if apply_keep_ratio_to_curation is not None:
                drops = apply_keep_ratio_to_curation(native, float(keep_ratio))
                drop_set = set(drops)
                ep_rows = list(native.get("episodes") or [])
                cells_all = {c for r in ep_rows for c in (r.get("cell_footprint") or ())}
                cells_kept = {c for r in ep_rows if int(r["episode_index"]) not in drop_set for c in (r.get("cell_footprint") or ())}
                cov_after = round(100.0 * len(cells_kept) / 64.0, 1) if ep_rows else cov_after
                cov_ret = round(100.0 * len(cells_kept) / len(cells_all), 1) if cells_all else 100.0
                dropped_reasons = [
                    {"episode_index": int(r["episode_index"]), "task": r.get("task"), "curation_score": r.get("curation_score"), "reasons": r.get("reasons"), "reason_en": r.get("reason_en")}
                    for r in reversed(ep_rows) if int(r["episode_index"]) in drop_set
                ]
        return {
            "source": "native_insights.cohort_curation", "available": True,
            "recommended_keep_count": max(0, len(episodes) - len(drops)), "recommended_drop_count": len(drops),
            "recommended_drop_indices": sorted(drops)[:40],
            "coverage_before_pct": cov_before, "coverage_after_pct": cov_after,
            "coverage_retention_pct": cov_ret, "dropped_reasons": dropped_reasons[:12],
        }
    n, ratio = len(episodes), float(keep_ratio) if keep_ratio is not None else 0.80
    keep_n = max(1, min(n, int(round(n * ratio))))
    conf = set((insights.get("action_conflicts") or {}).get("conflict_episode_indices") or [])
    dups = set((insights.get("diversity_selection") or {}).get("recommended_drop_indices") or [])
    fails = set((insights.get("outcome_triage") or {}).get("suspected_episode_indices") or [])
    ranked = sorted(
        (
            (float(e.get("score", 100)) / 100.0 - 0.35 * hesitation_map.get(int(e["episode_index"]), 0.0)
             - 0.25 * (int(e["episode_index"]) in conf) - 0.45 * (int(e["episode_index"]) in dups)
             - 0.40 * (int(e["episode_index"]) in fails), int(e["episode_index"]))
            for e in episodes
        ),
        key=lambda x: (-x[0], x[1]),
    )
    return {
        "source": "fallback_preview", "available": False, "keep_ratio_used": round(ratio, 3),
        "recommended_keep_count": keep_n, "recommended_drop_count": max(0, n - keep_n),
        "recommended_drop_indices": sorted(ei for _, ei in ranked[keep_n:])[:40], "coverage_retention_pct": None,
    }


def _collect_episode_stats(sess: Any, eps: list[dict[str, Any]], bqa_by_ep: dict[int, dict[str, Any]], native_cpcc: dict[str, Any] | None) -> dict[str, Any]:
    rc, cpcc_hes = Counter(), {int(r["episode_index"]): float(r["mid_hesitation_ratio"]) for r in ((native_cpcc or {}).get("episodes") or []) if "mid_hesitation_ratio" in r}
    hes_map, scores, idle_ratios, worst, total_f, trim_f, idle_n = {}, [], [], [], 0, 0, 0
    for ep in eps:
        ei, n, m = int(ep["episode_index"]), int(ep["row_count"]), ep["metrics"]
        total_f += n
        scores.append(int(ep["score"]))
        idle_ratios.append(float(m.get("idle_ratio") or 0.0))
        idle_n += int(bool(m.get("head_tail_idle_flagged")))
        if m.get("suggested_trim_in") is not None and m.get("suggested_trim_out") is not None:
            trim_f += max(0, n - (int(m["suggested_trim_out"]) - int(m["suggested_trim_in"]) + 1))
        ep_rules = sorted({it["rule"] for it in ep["issues"] if it.get("severity") != "info"})
        for r in ep_rules:
            rc[r] += 1
        cached = sess.episodes_cache.get(ei) or {}
        hes_map[ei] = round(cpcc_hes.get(ei, _compute_mid_hesitation_ratio(cached.get("state"), cached.get("action"))), 4)
        if ep["score"] < 85 or ep["grade"] == "error" or bqa_by_ep.get(ei, {}).get("dominant_defect", "clean") != "clean":
            worst.append({"episode_index": ei, "task": ep.get("task"), "frames": n, "score": ep["score"], "grade": ep["grade"], "rules": ep_rules, "idle_ratio": round(float(m.get("idle_ratio") or 0.0), 3), "mid_hesitation_ratio": hes_map[ei], "block_qa": bqa_by_ep.get(ei)})
    return {"rule_counts": rc, "hesitation_map": hes_map, "scores": scores, "idle_ratios": idle_ratios, "total_frames": total_f, "trim_save_frames": trim_f, "idle_flagged": idle_n, "worst": sorted(worst, key=lambda x: (x["score"], x["episode_index"]))[:15]}


def _build_markdown_report(p: dict[str, Any]) -> str:
    vis, kin, tox, cpcc, t_ms = p["visual_and_block_qa"], p["kinematics_and_triage"], p["dataset_toxicity"], p["cpcc_curation"], p["timing_ms"]
    return "\n".join([
        f"# BridgeData V2 RLDS Zero-TensorFlow Quality Audit (`robodata {p['robodata_version']}`)", "",
        f"> Generated `{p['generated_at']}` · Python `{p['python']}` · `tensorflow_imported={p['tensorflow_imported']}`.", "",
        "## 1. Corpus & Zero-TF Ingestion", "",
        f"- **Source**: `{p['source_dir']}` ({p['shard_count']} shard(s), **{p['episodes_audited']} eps / {p['total_frames']:,} frames** @ `{p['fps']} Hz`)",
        f"- **Audited Cameras**: `{p['cameras_audited']}` (active: `{p['camera_availability']['active_cameras']}`, language: `{p['camera_availability']['has_language_pct']}%`)",
        f"- **Latency**: Probe `{t_ms['probe_ms']} ms` · S1 `{t_ms['stage1_ms']} ms` · S2 `{t_ms['stage2_ms']} ms` · Block-QA `{t_ms['block_qa_ms']} ms` · Insights `{t_ms['insights_ms']} ms`",
        f"- **Quality Score**: Mean `{p['scores']['mean']}` (min `{p['scores']['min']}`, p50 `{p['scores']['p50']}`)", "",
        "## 2. Visual & Block-QA Anomalies", "", "| Signal | Episodes Hit | Notes |", "| --- | ---: | --- |",
        f"| `camera_blackout_or_freeze` | {vis['blackout_or_freeze_episodes']} | Stage-2 blackout/freeze gate |",
        f"| `visual_blur` | {vis['blur_episodes']} | Laplacian & Block-QA focus retention |",
        f"| `visual_exposure` | {vis['exposure_episodes']} | Over/under-exposure & luma shift |",
        f"| `visual_occlusion_or_flash` | {vis['occlusion_episodes']} | Near-lens occlusion or flash |",
        f"| Block-QA flagged (`>=1.0`) | {vis['block_qa']['flagged_episodes_count']} / {vis['block_qa']['audited_episodes']} | Dominant: `{vis['block_qa']['dominant_defect_counts']}` |", "",
        "## 3. Kinematics, Short-Aborted, Idle & Mid-Hesitation", "",
        f"- **Rule Hits**: `{kin['rule_hits']}`",
        f"- **Short-Aborted**: `{kin['short_aborted_count']}` (triage `{kin['outcome_triage'].get('suspected_failure_count', 0)}`, reasons `{kin['outcome_triage'].get('reason_counts', {})}`)",
        f"- **Head/Tail Idle**: `{kin['idle']['flagged_episodes']}` eps, mean `{kin['idle']['mean_idle_ratio_pct']}%`, trim `{kin['idle']['trim_save_frames']:,}` f (`{kin['idle']['trim_save_pct']}%`)",
        f"- **Mid-Hesitation**: mean `{kin['mid_hesitation']['mean_pct']}%`, p90 `{kin['mid_hesitation']['p90_pct']}%`, severe (`>=25%`) `{kin['mid_hesitation']['severe_ge_25pct_count']}` eps", "",
        "## 4. Dataset Toxicity & CPCC Curation", "",
        f"- **Action Conflicts**: `{tox['action_conflicts'].get('conflict_pair_count', 0)}` pairs / `{tox['action_conflicts'].get('conflict_episode_count', 0)}` eps (`{tox['action_conflicts'].get('conflict_rate_pct', 0.0)}%`)",
        f"- **Duplicates**: `{tox['duplicate_clusters'].get('exact_cluster_count', 0)}` exact + `{tox['duplicate_clusters'].get('near_cluster_count', 0)}` near (`{tox['duplicate_clusters'].get('duplicate_episode_count', 0)}` redundant)",
        f"- **8×8 Coverage**: `{tox['workspace_coverage'].get('occupied_cells', 0)}/64` cells (`{tox['workspace_coverage'].get('grid_coverage_pct', 0.0)}%`), entropy `{tox['workspace_coverage'].get('spatial_entropy_score', 0)}/100`",
        f"- **CPCC (`{cpcc['source']}`)**: keep `{cpcc['recommended_keep_count']}`, drop `{cpcc['recommended_drop_count']}`, cov retention `{cpcc.get('coverage_retention_pct')}%` (drops: `{cpcc['recommended_drop_indices'][:12]}`)", "",
    ])


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = generate_synthetic_bridge_rlds(args.data_dir) if args.synthetic_smoke else (download_sample_bridge_shard(args.sample_url, args.data_dir, max_episodes=args.max_episodes) if args.sample_url else args.data_dir)
    t_probe = time.perf_counter()
    shards, _ = discover_rlds_files(data_dir)
    probe, probe_ms = probe_rlds(data_dir), round((time.perf_counter() - t_probe) * 1000.0, 1)
    cam_avail = _inspect_bridge_metadata(shards, args.max_episodes)
    sug = dict(probe["suggested_mapping"])
    cam_keys = list(sug.get("camera_keys") or [])
    if not args.all_cameras:
        prim = [k for k in cam_keys if k.endswith("/image_0") or k.endswith("/image")]
        cam_keys = prim[:1] if prim else cam_keys[:1]
    mapping = {"state_key": sug.get("state_key") or "steps/observation/state", "action_key": sug.get("action_key") or "steps/action", "camera_keys": cam_keys, "timestamp_key": sug.get("timestamp_key"), "fps": float(args.fps)}
    cache_root = args.out_json.parent / "_audit_cache"
    shutil.rmtree(cache_root, ignore_errors=True)
    mgr = StudioManager(recipe_cache_root=cache_root / "r", demo_cache_root=cache_root / "d", mapping_cache_root=cache_root / "m")
    sess = mgr.open_dataset(kind="local", path=str(data_dir), max_episodes=args.max_episodes, mapping=mapping, start_deep_scan=True)
    deadline = time.perf_counter() + 300.0
    while sess.deep_scan_status == "running" and time.perf_counter() < deadline:
        time.sleep(0.03)
    snap, insights = sess.snapshot(), sess.insights()
    bqa_summary, bqa_by_ep, bqa_ms = _summarize_block_qa(sess, sample_fps=args.block_qa_fps, max_episodes=args.block_qa_max_episodes)
    st = _collect_episode_stats(sess, snap["episodes"], bqa_by_ep, insights.get("cohort_curation"))
    hes_vals = np.asarray(list(st["hesitation_map"].values()), dtype=np.float64) if st["hesitation_map"] else np.zeros(1)
    triage, rc = insights.get("outcome_triage") or {}, st["rule_counts"]
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "robodata_version": APP_VERSION, "rule_version": RULE_VERSION,
        "python": platform.python_version(), "tensorflow_imported": "tensorflow" in sys.modules,
        "source_dir": str(Path(data_dir).resolve()), "shard_count": len(shards), "shards": [p.name for p in shards],
        "episodes_audited": len(snap["episodes"]), "total_frames": st["total_frames"], "fps": snap["fps"],
        "cameras_audited": snap["cameras"], "camera_availability": cam_avail,
        "timing_ms": {"probe_ms": probe_ms, "stage1_ms": snap["stage1_ms"], "stage2_ms": round(float(snap["deep_scan"]["elapsed_ms"] or 0.0), 1), "block_qa_ms": bqa_ms, "insights_ms": insights.get("elapsed_ms", 0.0)},
        "scores": {"mean": round(float(np.mean(st["scores"])), 1) if st["scores"] else 0.0, "min": min(st["scores"]) if st["scores"] else 0, "p50": round(float(np.median(st["scores"])), 1) if st["scores"] else 0.0},
        "visual_and_block_qa": {"blackout_or_freeze_episodes": rc.get("camera_blackout_or_freeze", 0), "blur_episodes": rc.get("visual_blur", 0), "exposure_episodes": rc.get("visual_exposure", 0), "occlusion_episodes": rc.get("visual_occlusion_or_flash", 0), "block_qa": bqa_summary},
        "kinematics_and_triage": {
            "rule_hits": dict(rc), "short_aborted_count": int((triage.get("reason_counts") or {}).get("aborted_short", 0)), "outcome_triage": triage,
            "idle": {"flagged_episodes": st["idle_flagged"], "mean_idle_ratio_pct": round(100.0 * float(np.mean(st["idle_ratios"])), 1) if st["idle_ratios"] else 0.0, "trim_save_frames": st["trim_save_frames"], "trim_save_pct": round(100.0 * st["trim_save_frames"] / max(1, st["total_frames"]), 1)},
            "mid_hesitation": {"mean_pct": round(100.0 * float(np.mean(hes_vals)), 1), "p90_pct": round(100.0 * float(np.percentile(hes_vals, 90)), 1), "severe_ge_25pct_count": int(np.sum(hes_vals >= 0.25))},
        },
        "dataset_toxicity": {"action_conflicts": insights.get("action_conflicts") or {}, "duplicate_clusters": insights.get("duplicate_clusters") or {}, "workspace_coverage": insights.get("workspace_coverage") or {}, "diversity_score": insights.get("diversity_score", 0)},
        "cpcc_curation": _extract_cpcc_summary(insights, snap["episodes"], st["hesitation_map"], args.keep_ratio),
        "worst_examples": st["worst"],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(_build_markdown_report(payload), encoding="utf-8")
    shutil.rmtree(cache_root, ignore_errors=True)
    return payload


def main() -> int:
    p = argparse.ArgumentParser(description="Zero-TensorFlow BridgeData V2 RLDS audit via RoboData.")
    p.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "work" / "bridge_audit_smoke" / "data")
    p.add_argument("--sample-url", type=str, default=None, help="Berkeley RAIL shard URL or 'default'")
    p.add_argument("--synthetic-smoke", action="store_true", help="Generate offline RLDS smoke shard")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--fps", type=float, default=DEFAULT_BRIDGE_FPS)
    p.add_argument("--all-cameras", action="store_true", help="Audit all image_0..3 instead of image_0")
    p.add_argument("--block-qa-fps", type=float, default=5.0)
    p.add_argument("--block-qa-max-episodes", type=int, default=60)
    p.add_argument("--keep-ratio", type=float, default=None)
    p.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "work" / "bridge_audit_smoke" / "bridgedata_rlds_audit.json")
    p.add_argument("--out-md", type=Path, default=PROJECT_ROOT / "work" / "bridge_audit_smoke" / "bridgedata_rlds_audit.md")
    args = p.parse_args()
    res = run_audit(args)
    cp = res["cpcc_curation"]
    print(f"[OK] Audited {res['episodes_audited']} eps ({res['total_frames']:,} frames) | tf_imported={res['tensorflow_imported']} | mean_score={res['scores']['mean']} | bqa_flagged={res['visual_and_block_qa']['block_qa']['flagged_episodes_count']} | conflicts={res['dataset_toxicity']['action_conflicts'].get('conflict_pair_count', 0)} | dups={res['dataset_toxicity']['duplicate_clusters'].get('duplicate_episode_count', 0)} | cpcc={cp['source']} (keep={cp['recommended_keep_count']}, drop={cp['recommended_drop_count']}, cov_ret={cp.get('coverage_retention_pct')}%)", flush=True)
    print(f"Saved JSON -> {args.out_json}\nSaved MD   -> {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
