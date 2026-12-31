"""Zero-GPU, zero-network VLA export compatibility verifier (LeRobot v3.0 SmolVLA + v2.1 OpenPI pi0.5).

Builds a realistic synthetic multi-file LIBERO HDF5 directory (2 task files x 3 demos = 6 eps,
20 Hz, 128x128 180-deg-inverted quadrant RGB, 6D ee_states + 2D gripper_states + 7D joint_states,
7D delta actions with injected mid-episode no-op runs + preserved gripper-toggle frame, and
near-duplicate `problem_info.language_instruction` phrasing across files), then runs RoboData
end-to-end and validates both LeRobot v3.0 (SmolVLA) and LeRobot v2.1 (OpenPI pi0.5) contracts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import av
import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robodata.studio.engine import StudioManager
from robodata.studio.exporters_extra import export_dataset_multiformat
from robodata.studio.hdf5_loader import load_hdf5_dataset, probe_hdf5
from robodata.studio.language_qc import analyze_dataset_language_quality
from robodata.studio.noop_filter import detect_mid_noop_mask

LIBERO_8D_STATE_NAMES = [
    "eef.x",
    "eef.y",
    "eef.z",
    "eef.axis_angle.x",
    "eef.axis_angle.y",
    "eef.axis_angle.z",
    "gripper.left.pos",
    "gripper.right.pos",
]

CANONICAL_TASK = "pick up the black bowl on the stove"
VARIANT_TASK = "Pick up black bowl on stove."
SUBTASK_A = "approach and grasp the black bowl"
SUBTASK_B = "place the black bowl on the plate"
NOOP_SPAN_1 = (8, 12)   # 5 frames -> dropped
GRIPPER_TOGGLE_FRAME = 20  # zero move delta, gripper flips -1 -> +1 -> preserved
NOOP_SPAN_2 = (28, 31)  # 4 frames -> dropped
EXPECTED_DROPPED_PER_EP = (NOOP_SPAN_1[1] - NOOP_SPAN_1[0] + 1) + (NOOP_SPAN_2[1] - NOOP_SPAN_2[0] + 1)


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _make_inverted_quadrant_rgb(n_frames: int, size: int = 128) -> np.ndarray:
    """Create 180-deg-inverted 4-quadrant moving RGB so rotate_180 yields TL=R, TR=G, BL=B, BR=Y."""
    upright = np.zeros((n_frames, size, size, 3), dtype=np.uint8)
    half = size // 2
    upright[:, :half, :half] = (240, 20, 20)    # TL Red
    upright[:, :half, half:] = (20, 240, 20)    # TR Green
    upright[:, half:, :half] = (20, 20, 240)    # BL Blue
    upright[:, half:, half:] = (240, 240, 20)   # BR Yellow
    # Subtle moving textured center cursor keeps video non-frozen for Block-QA without disturbing outer quadrants
    for t in range(n_frames):
        cx = half - 10 + (t % 20)
        cy = half - 4 + ((t // 4) % 8)
        upright[t, cy : cy + 6, cx : cx + 6] = (180, 180, 180)
        upright[t, cy + 1 : cy + 5, cx + 1 : cx + 5] = (40, 40, 40)
    return np.ascontiguousarray(upright[:, ::-1, ::-1, :])


def _make_libero_demo_arrays(n_frames: int, demo_seed: int) -> dict[str, np.ndarray]:
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    phase = 0.15 * float(demo_seed)
    ee_states = np.zeros((n_frames, 6), dtype=np.float64)
    ee_states[:, 0] = -0.15 + 0.25 * np.sin(np.pi * t + phase)
    ee_states[:, 1] = 0.05 + 0.20 * np.cos(np.pi * t)
    ee_states[:, 2] = 0.90 - 0.15 * np.sin(np.pi * t)
    ee_states[:, 3] = 2.80 + 0.25 * t
    ee_states[:, 4] = -0.20 + 0.30 * np.sin(2.0 * np.pi * t)
    ee_states[:, 5] = 0.10 * np.cos(np.pi * t)

    gripper = np.zeros((n_frames, 2), dtype=np.float64)
    gripper[:GRIPPER_TOGGLE_FRAME] = (0.038, -0.038)
    gripper[GRIPPER_TOGGLE_FRAME:] = (0.004, -0.004)

    joint = np.zeros((n_frames, 7), dtype=np.float64)
    for j in range(7):
        joint[:, j] = 0.35 * np.sin((j + 1) * 0.5 * np.pi * t + phase)

    actions = np.zeros((n_frames, 7), dtype=np.float64)
    actions[:, 0] = 0.45 * np.cos(np.pi * t + phase)
    actions[:, 1] = -0.35 * np.sin(np.pi * t)
    actions[:, 2] = 0.30 * np.cos(1.5 * np.pi * t)
    actions[:, 3] = 0.06 * np.sin(2.0 * np.pi * t)
    actions[:, 4] = -0.05 * np.cos(2.0 * np.pi * t)
    actions[:, 5] = 0.04 * np.sin(np.pi * t)
    actions[:GRIPPER_TOGGLE_FRAME, 6] = -1.0
    actions[GRIPPER_TOGGLE_FRAME:, 6] = 1.0

    # Inject mid-episode no-op runs (zero EE delta, unchanged gripper)
    actions[NOOP_SPAN_1[0] : NOOP_SPAN_1[1] + 1, :6] = 0.0
    actions[NOOP_SPAN_2[0] : NOOP_SPAN_2[1] + 1, :6] = 0.0
    # Inject zero-delta gripper-toggle frame (must be preserved!)
    actions[GRIPPER_TOGGLE_FRAME, :6] = 0.0

    dones = np.zeros(n_frames, dtype=np.uint8)
    dones[-1] = 1
    rewards = np.zeros(n_frames, dtype=np.uint8)
    rewards[-1] = 1
    quat = np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64), (n_frames, 1))
    robot_states = np.concatenate([gripper, ee_states[:, :3], quat], axis=-1)
    sim_states = np.zeros((n_frames, 16), dtype=np.float64)
    return {
        "ee_states": ee_states,
        "gripper_states": gripper,
        "joint_states": joint,
        "actions": actions,
        "rewards": rewards,
        "dones": dones,
        "robot_states": robot_states,
        "states": sim_states,
    }


def _write_synthetic_libero_file(
    path: Path,
    *,
    language_instruction: str,
    bddl_name: str,
    num_demos: int = 3,
    n_frames: int = 40,
    seed_offset: int = 0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hf:
        data_grp = hf.create_group("data")
        data_grp.attrs["problem_info"] = json.dumps({
            "problem_name": "libero_kitchen_tabletop_manipulation",
            "domain_name": "robosuite",
            "language_instruction": language_instruction,
        })
        data_grp.attrs["bddl_file_name"] = bddl_name
        data_grp.attrs["macros_image_convention"] = "opengl"
        for d in range(num_demos):
            demo = data_grp.create_group(f"demo_{d}")
            arrs = _make_libero_demo_arrays(n_frames, seed_offset + d)
            obs = demo.create_group("obs")
            obs.create_dataset("agentview_rgb", data=_make_inverted_quadrant_rgb(n_frames, 128))
            obs.create_dataset("eye_in_hand_rgb", data=_make_inverted_quadrant_rgb(n_frames, 128))
            obs.create_dataset("ee_states", data=arrs["ee_states"])
            obs.create_dataset("ee_pos", data=arrs["ee_states"][:, :3])
            obs.create_dataset("ee_ori", data=arrs["ee_states"][:, 3:])
            obs.create_dataset("gripper_states", data=arrs["gripper_states"])
            obs.create_dataset("joint_states", data=arrs["joint_states"])
            demo.create_dataset("actions", data=arrs["actions"])
            demo.create_dataset("states", data=arrs["states"])
            demo.create_dataset("robot_states", data=arrs["robot_states"])
            demo.create_dataset("rewards", data=arrs["rewards"])
            demo.create_dataset("dones", data=arrs["dones"])
            demo.attrs["num_samples"] = n_frames
    return path


def _build_synthetic_libero_dir(root: Path, n_frames: int = 40) -> tuple[Path, list[np.ndarray]]:
    """Build 2-file x 3-demo raw LIBERO HDF5 dir and return (root, canonical_8d_states_per_ep)."""
    f1 = _write_synthetic_libero_file(
        root / "KITCHEN_SCENE3_pick_up_the_black_bowl_on_the_stove_demo.hdf5",
        language_instruction=CANONICAL_TASK,
        bddl_name="libero/bddl_files/libero_spatial/KITCHEN_SCENE3_pick_up_the_black_bowl_on_the_stove.bddl",
        num_demos=3,
        n_frames=n_frames,
        seed_offset=0,
    )
    f2 = _write_synthetic_libero_file(
        root / "LIVING_ROOM_SCENE1_pick_up_black_bowl_on_stove_demo.hdf5",
        language_instruction=VARIANT_TASK,
        bddl_name="libero/bddl_files/libero_spatial/LIVING_ROOM_SCENE1_pick_up_black_bowl_on_stove.bddl",
        num_demos=3,
        n_frames=n_frames,
        seed_offset=3,
    )
    states_8d: list[np.ndarray] = []
    for fp in (f1, f2):
        with h5py.File(fp, "r") as hf:
            for d in range(3):
                obs = hf[f"data/demo_{d}/obs"]
                s8 = np.concatenate([obs["ee_states"][:], obs["gripper_states"][:]], axis=-1).astype(np.float32)
                states_8d.append(s8)
    return root, states_8d


def _assert_upright_quadrants(rgb: np.ndarray, *, label: str) -> None:
    if rgb.shape != (256, 256, 3):
        raise AssertionError(f"{label}: expected (256, 256, 3), got {rgb.shape}")
    half, m = 128, 16
    quads = {
        "tl": (rgb[m : half - m, m : half - m].mean(axis=(0, 1)), (240, 20, 20)),
        "tr": (rgb[m : half - m, half + m : 256 - m].mean(axis=(0, 1)), (20, 240, 20)),
        "bl": (rgb[half + m : 256 - m, m : half - m].mean(axis=(0, 1)), (20, 20, 240)),
        "br": (rgb[half + m : 256 - m, half + m : 256 - m].mean(axis=(0, 1)), (240, 240, 20)),
    }
    for name, (actual, expected) in quads.items():
        if not np.allclose(actual, expected, atol=28.0):
            raise AssertionError(f"{label} quadrant {name}: got {actual.tolist()}, expected ~{expected}")


def _assert_quantiles_match(stats_obj: dict[str, Any], mat: np.ndarray, *, label: str, atol: float = 1e-4) -> None:
    for key in ("min", "max", "mean", "std", "q01", "q99", "count"):
        if key not in stats_obj:
            raise AssertionError(f"{label}: missing stats key '{key}'")
    q01_exp = np.percentile(mat.astype(np.float64), 1, axis=0)
    q99_exp = np.percentile(mat.astype(np.float64), 99, axis=0)
    q01_got = np.asarray(stats_obj["q01"], dtype=np.float64)
    q99_got = np.asarray(stats_obj["q99"], dtype=np.float64)
    if q01_got.shape != q01_exp.shape or not np.all(np.isfinite(q01_got)):
        raise AssertionError(f"{label}: invalid q01 shape/finite {q01_got}")
    if q99_got.shape != q99_exp.shape or not np.all(np.isfinite(q99_got)):
        raise AssertionError(f"{label}: invalid q99 shape/finite {q99_got}")
    err01 = float(np.max(np.abs(q01_got - q01_exp)))
    err99 = float(np.max(np.abs(q99_got - q99_exp)))
    if err01 > atol or err99 > atol:
        raise AssertionError(f"{label}: quantile mismatch q01_err={err01:.6f}, q99_err={err99:.6f} > {atol}")


def _optional_lerobot_readback(v3_root: Path) -> str:
    try:
        mod = importlib.import_module("lerobot.datasets.lerobot_dataset")
        ds_cls = getattr(mod, "LeRobotDataset", None)
    except ImportError:
        return "skipped_not_installed"
    if ds_cls is None:
        return "skipped_api_unavailable"
    ds = ds_cls(repo_id="local/libero_vla_verify", root=str(v3_root))
    return f"passed_len_{len(ds)}"


def _verify_v3_export(out_v3: Path, res: dict[str, Any], expected_frames: int) -> dict[str, Any]:
    info = json.loads((out_v3 / "meta" / "info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0":
        raise AssertionError(f"v3 info.json codebase_version={info.get('codebase_version')}")
    if int(info["total_episodes"]) != 6 or int(info["total_frames"]) != expected_frames:
        raise AssertionError(f"v3 totals mismatch: eps={info['total_episodes']}, frames={info['total_frames']} vs {expected_frames}")
    feats = info["features"]
    if list(feats["observation.state"]["shape"]) != [8] or list(feats["action"]["shape"]) != [7]:
        raise AssertionError(f"v3 state/action shapes mismatch: {feats['observation.state']['shape']}, {feats['action']['shape']}")

    tasks_df = pd.read_parquet(out_v3 / "meta" / "tasks.parquet")
    task_strs = [str(x) for x in tasks_df.index.tolist()]
    if SUBTASK_A not in task_strs or SUBTASK_B not in task_strs:
        raise AssertionError(f"v3 tasks.parquet missing dense subtasks: {task_strs}")

    ep_tbl = pq.read_table(out_v3 / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pylist()
    if len(ep_tbl) != 6 or sum(int(r["length"]) for r in ep_tbl) != expected_frames:
        raise AssertionError(f"v3 episodes parquet mismatch: n={len(ep_tbl)}")

    data_tbl = pq.read_table(out_v3 / "data" / "chunk-000" / "file-000.parquet")
    if data_tbl.num_rows != expected_frames:
        raise AssertionError(f"v3 data parquet rows={data_tbl.num_rows} != {expected_frames}")
    st_mat = np.asarray(data_tbl["observation.state"].to_pylist(), dtype=np.float32)
    ac_mat = np.asarray(data_tbl["action"].to_pylist(), dtype=np.float32)
    if st_mat.shape != (expected_frames, 8) or ac_mat.shape != (expected_frames, 7):
        raise AssertionError(f"v3 parquet array shapes: state={st_mat.shape}, action={ac_mat.shape}")
    unique_tidx = sorted({int(x) for x in data_tbl["task_index"].to_pylist()})
    if len(unique_tidx) < 2:
        raise AssertionError(f"v3 dense_task_index collapsed: unique task_index={unique_tidx}")
    ep_col = data_tbl["episode_index"].to_pylist()
    fr_col = data_tbl["frame_index"].to_pylist()
    ts_col = data_tbl["timestamp"].to_pylist()
    for row in ep_tbl:
        lo, hi = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        ep_len = hi - lo
        if fr_col[lo:hi] != list(range(ep_len)) or any(int(e) != int(row["episode_index"]) for e in ep_col[lo:hi]):
            raise AssertionError(f"v3 ep {row['episode_index']} non-contiguous frame_index/episode_index")
        if any(ts_col[k] <= ts_col[k - 1] for k in range(lo + 1, hi)):
            raise AssertionError(f"v3 ep {row['episode_index']} non-monotonic timestamps")

    stats = json.loads((out_v3 / "meta" / "stats.json").read_text(encoding="utf-8"))
    _assert_quantiles_match(stats["observation.state"], st_mat, label="v3.observation.state")
    _assert_quantiles_match(stats["action"], ac_mat, label="v3.action")

    ts_v = res.get("timestamp_verification") or {}
    if not ts_v.get("ok") or float(ts_v.get("max_duration_drift_s", 1.0)) != 0.0:
        raise AssertionError(f"v3 PTS verification failed: {ts_v}")

    for cam in ("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb"):
        if list(feats[cam]["shape"]) != [256, 256, 3]:
            raise AssertionError(f"v3 camera {cam} shape={feats[cam]['shape']}")
        mp4_path = out_v3 / "videos" / cam / "chunk-000" / "file-000.mp4"
        with av.open(str(mp4_path)) as container:
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        if len(frames) != expected_frames:
            raise AssertionError(f"v3 {cam} video frames={len(frames)} != {expected_frames}")
        _assert_upright_quadrants(frames[0], label=f"v3.{cam}[0]")

    return {
        "codebase_version": info["codebase_version"],
        "episodes": int(info["total_episodes"]),
        "frames": int(info["total_frames"]),
        "state_shape": list(feats["observation.state"]["shape"]),
        "action_shape": list(feats["action"]["shape"]),
        "dense_task_indices": unique_tidx,
        "max_pts_drift_s": float(ts_v["max_duration_drift_s"]),
        "smolvla_rename_map": {
            "observation.images.agentview_rgb": "observation.images.camera1",
            "observation.images.eye_in_hand_rgb": "observation.images.camera2",
        },
        "lerobot_readback": _optional_lerobot_readback(out_v3),
    }


def _verify_v21_export(out_v21: Path, expected_frames: int) -> dict[str, Any]:
    info = json.loads((out_v21 / "meta" / "info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v2.1":
        raise AssertionError(f"v2.1 info.json codebase_version={info.get('codebase_version')}")
    if int(info["total_episodes"]) != 6 or int(info["total_frames"]) != expected_frames:
        raise AssertionError(f"v2.1 totals mismatch: eps={info['total_episodes']}, frames={info['total_frames']}")
    feats = info["features"]
    if list(feats["observation.state"]["shape"]) != [8] or list(feats["action"]["shape"]) != [7]:
        raise AssertionError(f"v2.1 state/action shapes mismatch: {feats['observation.state']['shape']}, {feats['action']['shape']}")

    tasks_rows = [json.loads(ln) for ln in (out_v21 / "meta" / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    task_map = {int(r["task_index"]): str(r["task"]) for r in tasks_rows}
    if SUBTASK_A not in task_map.values() or SUBTASK_B not in task_map.values():
        raise AssertionError(f"v2.1 tasks.jsonl missing dense subtasks: {task_map}")

    ep_rows = [json.loads(ln) for ln in (out_v21 / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    stats_rows = [json.loads(ln) for ln in (out_v21 / "meta" / "episodes_stats.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(ep_rows) != 6 or len(stats_rows) != 6:
        raise AssertionError(f"v2.1 jsonl row count mismatch: eps={len(ep_rows)}, stats={len(stats_rows)}")

    total_parquet_rows = 0
    for ep_idx in range(6):
        ep_pq = pq.read_table(out_v21 / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")
        ep_len = int(ep_rows[ep_idx]["length"])
        if ep_pq.num_rows != ep_len:
            raise AssertionError(f"v2.1 ep {ep_idx} parquet rows={ep_pq.num_rows} != {ep_len}")
        if ep_pq["frame_index"].to_pylist() != list(range(ep_len)):
            raise AssertionError(f"v2.1 ep {ep_idx} non-contiguous frame_index")
        ep_ts = ep_pq["timestamp"].to_pylist()
        if any(ep_ts[k] <= ep_ts[k - 1] for k in range(1, len(ep_ts))):
            raise AssertionError(f"v2.1 ep {ep_idx} non-monotonic timestamps")
        total_parquet_rows += ep_pq.num_rows
        st_ep = np.asarray(ep_pq["observation.state"].to_pylist(), dtype=np.float32)
        ac_ep = np.asarray(ep_pq["action"].to_pylist(), dtype=np.float32)
        if st_ep.shape[1] != 8 or ac_ep.shape[1] != 7:
            raise AssertionError(f"v2.1 ep {ep_idx} dims mismatch: {st_ep.shape}, {ac_ep.shape}")
        ep_stat = stats_rows[ep_idx]["stats"]
        _assert_quantiles_match(ep_stat["observation.state"], st_ep, label=f"v21.ep{ep_idx}.state")
        _assert_quantiles_match(ep_stat["action"], ac_ep, label=f"v21.ep{ep_idx}.action")
        if ep_idx == 0:
            t0 = int(ep_pq["task_index"].to_pylist()[0])
            if t0 not in task_map:
                raise AssertionError(f"v2.1 PromptFromLeRobotTask lookup failed for task_index={t0}")

    if total_parquet_rows != expected_frames:
        raise AssertionError(f"v2.1 total parquet rows={total_parquet_rows} != {expected_frames}")

    for cam in ("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb"):
        ep0_mp4 = out_v21 / "videos" / "chunk-000" / cam / "episode_000000.mp4"
        with av.open(str(ep0_mp4)) as container:
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        if len(frames) != int(ep_rows[0]["length"]):
            raise AssertionError(f"v2.1 ep0 {cam} video frames={len(frames)} != {ep_rows[0]['length']}")
        _assert_upright_quadrants(frames[0], label=f"v21.{cam}[0]")

    return {
        "codebase_version": info["codebase_version"],
        "episodes": int(info["total_episodes"]),
        "frames": total_parquet_rows,
        "state_shape": list(feats["observation.state"]["shape"]),
        "action_shape": list(feats["action"]["shape"]),
        "episodes_stats_entries": len(stats_rows),
        "openpi_repack_contract": {
            "observation/image": "observation.images.agentview_rgb",
            "observation/wrist_image": "observation.images.eye_in_hand_rgb",
            "observation/state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
            "action_sequence_keys": ["action"],
            "prompt_from_task": True,
        },
    }


def run_verification(work_dir: Path) -> dict[str, Any]:
    """Execute end-to-end synthetic LIBERO -> RoboData -> LeRobot v3.0 & v2.1 contract verification."""
    os.environ.setdefault("ROBODATA_DISABLE_HW_ENCODER", "1")
    os.environ["ROBODATA_HOME"] = str(work_dir / "robodata_home")

    libero_dir, states_8d = _build_synthetic_libero_dir(work_dir / "libero_raw", n_frames=40)
    src_hashes_before = _tree_hashes(libero_dir)

    # (a) Multi-file LIBERO HDF5 probe + load
    probe = probe_hdf5(libero_dir)
    if probe["layout"] != "hdf5_robomimic_dir" or probe["episode_count"] != 6 or float(probe["suggested_mapping"]["fps"]) != 20.0:
        raise AssertionError(f"probe_hdf5 mismatch: {probe}")
    loaded = load_hdf5_dataset(libero_dir, probe["suggested_mapping"])
    if len(loaded["episodes"]) != 6:
        raise AssertionError(f"load_hdf5_dataset count={len(loaded['episodes'])}")
    parsed_tasks = [ep["task"] for ep in loaded["episodes"]]
    if parsed_tasks[:3] != [CANONICAL_TASK] * 3 or parsed_tasks[3:] != [VARIANT_TASK] * 3:
        raise AssertionError(f"language_instruction extraction mismatch: {parsed_tasks}")

    # (b) Language QC + Mid-episode no-op detection (on canonical 8D state + 7D delta action)
    lang = analyze_dataset_language_quality(loaded["episodes"])
    if len(lang["phrasing_clusters"]) != 1 or lang["phrasing_clusters"][0]["canonical_task"] != CANONICAL_TASK:
        raise AssertionError(f"language_qc phrasing cluster mismatch: {lang}")
    if len(lang["suggested_overrides"]) != 3:
        raise AssertionError(f"language_qc suggested_overrides mismatch: {lang['suggested_overrides']}")

    total_dropped = 0
    for ep_idx, ep in enumerate(loaded["episodes"]):
        res_noop = detect_mid_noop_mask(
            states_8d[ep_idx], ep["action"], feature_names=LIBERO_8D_STATE_NAMES, fps=20.0,
        )
        km = res_noop["keep_mask"]
        if res_noop["space"] != "delta" or int(res_noop["dropped_count"]) != EXPECTED_DROPPED_PER_EP:
            raise AssertionError(f"ep {ep_idx} noop mismatch: space={res_noop['space']}, dropped={res_noop['dropped_count']}")
        if not bool(km[GRIPPER_TOGGLE_FRAME]):
            raise AssertionError(f"ep {ep_idx} gripper-toggle frame {GRIPPER_TOGGLE_FRAME} was wrongly dropped")
        if bool(km[NOOP_SPAN_1[0] : NOOP_SPAN_1[1] + 1].any()) or bool(km[NOOP_SPAN_2[0] : NOOP_SPAN_2[1] + 1].any()):
            raise AssertionError(f"ep {ep_idx} injected noop frames were not masked out")
        total_dropped += int(res_noop["dropped_count"])

    # Open via StudioManager and attach canonical 8D LIBERO state for VLA export verification
    manager = StudioManager(
        recipe_cache_root=work_dir / "recipes",
        mapping_cache_root=work_dir / "mappings",
    )
    session = manager.open_dataset(kind="local", path=str(libero_dir), start_deep_scan=False, ignore_sidecar=True)
    session_meta, ep_cache, ep_list, recipe_copy = session.export_inputs()
    for ep_idx in range(6):
        ep_cache[ep_idx]["state"] = states_8d[ep_idx]
    session_meta = {**session_meta, "feature_names": list(LIBERO_8D_STATE_NAMES)}

    recipe = {
        **recipe_copy,
        "task_overrides": dict(lang["suggested_overrides"]),
        "prune_noops": {str(i): True for i in range(6)},
        "segments": {
            str(i): [
                {"start": 0, "end": GRIPPER_TOGGLE_FRAME - 1, "task": SUBTASK_A},
                {"start": GRIPPER_TOGGLE_FRAME, "end": 39, "task": SUBTASK_B},
            ]
            for i in range(6)
        },
    }
    transforms = {"image_orientation": "rotate_180", "resize_width": 256, "resize_height": 256}

    # (c) LeRobot v3.0 export (SmolVLA contract)
    out_v3 = work_dir / "export_lerobot_v3"
    res_v3 = export_dataset_multiformat(
        source_root=session.root_path, output_dir=out_v3, session_meta=session_meta,
        episodes_summary=ep_list, episodes_data=ep_cache, recipe=recipe,
        export_format="lerobot_v3", mode="physical", subtask_mode="dense_task_index",
        min_frames=8, transforms=transforms, auto_save_html=False,
    )
    expected_kept = 6 * 40 - total_dropped
    prune_applied = int(res_v3["frames_exported"]) == expected_kept
    v3_expected_frames = expected_kept if prune_applied else (6 * 40)
    if int(res_v3["frames_exported"]) not in {expected_kept, 6 * 40}:
        raise AssertionError(f"Unexpected v3 frames_exported={res_v3['frames_exported']} (expected {expected_kept})")
    v3_summary = _verify_v3_export(out_v3, res_v3, v3_expected_frames)

    # (d) LeRobot v2.1 export (Official OpenPI pi0.5 contract)
    out_v21 = work_dir / "export_lerobot_v21"
    res_v21 = export_dataset_multiformat(
        source_root=session.root_path, output_dir=out_v21, session_meta=session_meta,
        episodes_summary=ep_list, episodes_data=ep_cache, recipe=recipe,
        export_format="lerobot_v21", mode="physical", subtask_mode="dense_task_index",
        min_frames=8, transforms=transforms, auto_save_html=False,
    )
    v21_expected_frames = expected_kept if int(res_v21["frames_exported"]) == expected_kept else (6 * 40)
    v21_summary = _verify_v21_export(out_v21, v21_expected_frames)

    if _tree_hashes(libero_dir) != src_hashes_before:
        raise AssertionError("Source HDF5 directory was modified during verification!")

    return {
        "ok": True,
        "source_readonly_verified": True,
        "hdf5_probe": {
            "layout": probe["layout"],
            "episodes_expanded": len(loaded["episodes"]),
            "fps": loaded["fps"],
        },
        "language_qc": {
            "phrasing_clusters": len(lang["phrasing_clusters"]),
            "canonical_task": lang["phrasing_clusters"][0]["canonical_task"],
            "suggested_overrides": len(lang["suggested_overrides"]),
        },
        "noop_filter": {
            "detected_dropped_total": total_dropped,
            "gripper_toggle_preserved": True,
            "export_prune_noops_active": prune_applied,
        },
        "lerobot_v3_smolvla": v3_summary,
        "lerobot_v21_openpi": v21_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify RoboData VLA export compatibility (LeRobot v3.0 + v2.1).")
    parser.add_argument("--keep-dir", type=str, default=None, help="Optional directory to keep generated artifacts.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to write JSON verification report.")
    parser.add_argument(
        "--require-export-prune-noops",
        action="store_true",
        help="Fail if recipe['prune_noops'] was not applied during export_dataset_multiformat.",
    )
    args = parser.parse_args(argv)

    try:
        if args.keep_dir:
            work_path = Path(args.keep_dir).expanduser().resolve()
            work_path.mkdir(parents=True, exist_ok=True)
            report = run_verification(work_path)
        else:
            with tempfile.TemporaryDirectory(prefix="robodata_vla_compat_") as tmp:
                report = run_verification(Path(tmp))

        if args.require_export_prune_noops and not report["noop_filter"]["export_prune_noops_active"]:
            raise AssertionError("Expected recipe['prune_noops'] to drop mid-episode no-op frames during export")

        payload = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output_json:
            out_p = Path(args.output_json).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return 0
    except Exception as exc:
        err = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
        print(json.dumps(err, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
