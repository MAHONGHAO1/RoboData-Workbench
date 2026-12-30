"""End-to-end integration tests for RoboData v2.8 VLA wiring (PR-3 prune_noops + PR-4 language_qc + VLM task-conflict)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import av
from fastapi.testclient import TestClient
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from robodata.studio.batch_queue import default_batch_template
from robodata.studio.curation import compute_before_after_summary, sanitize_recipe_dict
from robodata.studio.engine import StudioManager
from robodata.studio.exporter import export_clean_lerobot_v3
from robodata.studio.exporters_extra import export_dataset_multiformat
from robodata.studio.lerobot_stats import write_lerobot_v3_tasks_parquet
from robodata.studio.mutations import apply_curation_mutation
from robodata.studio.noop_filter import detect_mid_noop_mask
from robodata.web import create_app


def _write_mp4_from_frames(path: Path, frames: list[np.ndarray], fps: int = 20) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "18"}
        for idx, rgb in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            vf.pts = idx
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _make_so101_traj(n: int, pause: tuple[int, int] | None, *, mild_drift: float = 0.0, jitter: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(17)
    steps = np.full(n - 1, 0.015, dtype=np.float64)
    if pause is not None:
        p0, p1 = pause
        steps[p0:p1] = mild_drift
    prog = np.concatenate(([0.0], np.cumsum(steps)))
    prog = prog / max(float(prog[-1]), 1e-6)
    state = np.zeros((n, 6), dtype=np.float64)
    for j, sc in enumerate((1.0, 0.85, 0.7, 0.55, 0.45)):
        state[:, j] = sc * prog
    if jitter > 0.0:
        state[:, :5] += rng.normal(0.0, jitter, size=(n, 5))
    state[:, 5] = 0.0
    state[int(n * 0.82) :, 5] = 1.0
    action = np.vstack([state[1:], state[-1:]])
    return state.astype(np.float32), action.astype(np.float32)


def _build_synthetic_v3_dataset(root: Path) -> Path:
    """Create a 3-episode LeRobot v3.0 dataset (20 Hz) with color-coded pause frames & phrasing variants."""
    fps = 20
    specs = [
        (0, 90, (25, 45), "pick up the red cube"),
        (1, 90, (28, 46), "Pick up red cube!"),
        (2, 60, None, "pick up the red cube"),
    ]
    tasks_list: list[str] = []
    task_to_idx: dict[str, int] = {}
    ep_rows: list[dict[str, Any]] = []
    all_ep, all_fr, all_idx, all_ts, all_tk, all_st, all_ac = [], [], [], [], [], [], []
    all_frames: list[np.ndarray] = []
    g_frame = 0

    for ep_i, n, pause, task_str in specs:
        if task_str not in task_to_idx:
            task_to_idx[task_str] = len(tasks_list)
            tasks_list.append(task_str)
        ti = task_to_idx[task_str]
        st, ac = _make_so101_traj(n, pause)
        for f in range(n):
            rgb = np.zeros((64, 64, 3), dtype=np.uint8)
            # Tag interior pause frames pure RED, active frames pure BLUE
            if pause is not None and (pause[0] + 1) <= f <= (pause[1] - 1):
                rgb[:, :] = (235, 20, 20)
            else:
                rgb[:, :] = (20, 40, 230)
            all_frames.append(rgb)

        all_ep.append(np.full(n, ep_i, dtype=np.int64))
        all_fr.append(np.arange(n, dtype=np.int64))
        all_idx.append(np.arange(g_frame, g_frame + n, dtype=np.int64))
        all_ts.append(np.round(np.arange(n, dtype=np.float64) / fps, 6).astype(np.float32))
        all_tk.append(np.full(n, ti, dtype=np.int64))
        all_st.append(st)
        all_ac.append(ac)
        ep_rows.append({
            "episode_index": ep_i,
            "tasks": [task_str],
            "length": n,
            "dataset_from_index": g_frame,
            "dataset_to_index": g_frame + n,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "videos/observation.images.top/chunk_index": 0,
            "videos/observation.images.top/file_index": 0,
            "videos/observation.images.top/from_timestamp": round(g_frame / fps, 6),
            "videos/observation.images.top/to_timestamp": round((g_frame + n) / fps, 6),
        })
        g_frame += n

    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    _write_mp4_from_frames(root / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4", all_frames, fps=fps)

    st_all = np.concatenate(all_st, axis=0)
    ac_all = np.concatenate(all_ac, axis=0)
    tbl = pa.table({
        "episode_index": pa.array(np.concatenate(all_ep), type=pa.int64()),
        "frame_index": pa.array(np.concatenate(all_fr), type=pa.int64()),
        "index": pa.array(np.concatenate(all_idx), type=pa.int64()),
        "timestamp": pa.array(np.concatenate(all_ts), type=pa.float32()),
        "task_index": pa.array(np.concatenate(all_tk), type=pa.int64()),
        "observation.state": pa.array([row.tolist() for row in st_all], type=pa.list_(pa.float32())),
        "action": pa.array([row.tolist() for row in ac_all], type=pa.list_(pa.float32())),
    })
    pq.write_table(tbl, root / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.Table.from_pylist(ep_rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    write_lerobot_v3_tasks_parquet(root / "meta" / "tasks.parquet", tasks_list)

    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    info = {
        "codebase_version": "v3.0",
        "robot_type": "so101",
        "total_episodes": len(ep_rows),
        "total_frames": g_frame,
        "total_tasks": len(tasks_list),
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{len(ep_rows)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [6], "names": names},
            "action": {"dtype": "float32", "shape": [6], "names": names},
            "observation.images.top": {"dtype": "video", "shape": [64, 64, 3], "names": ["height", "width", "channels"]},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return root


def _decode_mp4_rgb_frames(mp4: Path) -> list[np.ndarray]:
    with av.open(str(mp4)) as container:
        return [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]


def test_prune_noops_export_v3_v21_pts_stats_and_dense_subtasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ROBODATA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ROBODATA_DISABLE_HW_ENCODER", "1")
    ds_root = _build_synthetic_v3_dataset(tmp_path / "src_v3")

    mgr = StudioManager(recipe_cache_root=tmp_path / "recipes", demo_cache_root=tmp_path / "demos")
    sess = mgr.open_dataset(kind="local", path=str(ds_root), start_deep_scan=False)
    sid = sess.session_id

    # Stage-1 metrics detected mid-episode no-op runs on ep 0 & ep 1, none on ep 2
    assert sess.episodes[0]["metrics"]["mid_noop_count"] >= 15
    assert sess.episodes[1]["metrics"]["mid_noop_count"] >= 13
    assert sess.episodes[2]["metrics"]["mid_noop_count"] == 0
    assert any(it["rule"] == "mid_noop_frames" for it in sess.episodes[0]["issues"])

    # Opt-in adopt_noop_pruning enables prune_noops only for episodes with mid_noop_count > 0
    res_adopt = mgr.batch_action(sid, action="adopt_noop_pruning")
    assert res_adopt["affected"] == 2
    assert res_adopt["recipe"]["prune_noops"] == {"0": True, "1": True}
    assert res_adopt["summary"]["noop_pruned_episodes"] == 2
    assert res_adopt["summary"]["noop_pruned_frames"] == (
        sess.episodes[0]["metrics"]["mid_noop_count"] + sess.episodes[1]["metrics"]["mid_noop_count"]
    )
    expected_frames_after = res_adopt["summary"]["frames_after"]

    # Add dense subtask segments on ep 0 spanning across the pruned pause [25..45]
    apply_curation_mutation(
        sess,
        recipe_cache_root=tmp_path / "recipes",
        segments={"0": [{"start": 0, "end": 39, "task": "reach cube"}, {"start": 40, "end": 89, "task": "grasp cube"}]},
    )

    # 1) export_clean_lerobot_v3 with mode="logical" MUST auto-switch to physical and prune Parquet + MP4
    out_v3 = tmp_path / "out_pruned_v3"
    session_meta, ep_cache, ep_list, recipe_copy = sess.export_inputs()
    exp_v3 = export_clean_lerobot_v3(
        session_meta, ep_cache, ep_list, recipe_copy,
        output_dir=out_v3, mode="logical", subtask_mode="dense_task_index", min_frames=4,
    )
    assert exp_v3["mode"] == "physical"
    assert exp_v3["frames_exported"] == expected_frames_after
    assert exp_v3["timestamp_verification"]["ok"] is True
    assert float(exp_v3["timestamp_verification"]["max_duration_drift_s"]) <= 0.001

    tbl_v3 = pq.read_table(out_v3 / "data" / "chunk-000" / "file-000.parquet")
    assert tbl_v3.num_rows == expected_frames_after
    # Verify dense_task_index remapped cleanly on ep 0 (both "reach cube" & "grasp cube" present)
    ep0_tasks = set(tbl_v3.filter(pa.compute.equal(tbl_v3["episode_index"], 0))["task_index"].to_pylist())
    assert len(ep0_tasks) == 2

    # Verify exported MP4 frames match Parquet count and ZERO red-tagged pause frames remain!
    vid_frames = _decode_mp4_rgb_frames(out_v3 / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4")
    assert len(vid_frames) == expected_frames_after
    red_frames = [i for i, f in enumerate(vid_frames) if float(f[:, :, 0].mean()) > 150.0 and float(f[:, :, 2].mean()) < 100.0]
    assert red_frames == []

    # Verify meta/stats.json q01/q99 match exported Parquet quantiles within 1e-4
    stats_v3 = json.loads((out_v3 / "meta" / "stats.json").read_text(encoding="utf-8"))
    exported_ac = np.asarray(tbl_v3["action"].to_pylist(), dtype=np.float64)
    assert np.allclose(stats_v3["action"]["q01"], np.percentile(exported_ac, 1, axis=0), atol=1e-4)
    assert np.allclose(stats_v3["action"]["q99"], np.percentile(exported_ac, 99, axis=0), atol=1e-4)

    # 2) export_dataset_multiformat to LeRobot v2.1 also prunes & recomputes per-episode q01/q99 stats
    out_v21 = tmp_path / "out_pruned_v21"
    exp_v21 = export_dataset_multiformat(
        source_root=ds_root, output_dir=out_v21, session_meta=session_meta,
        episodes_summary=ep_list, episodes_data=ep_cache, recipe=recipe_copy,
        export_format="lerobot_v21", mode="physical", subtask_mode="dense_task_index", min_frames=4,
    )
    assert exp_v21["frames_exported"] == expected_frames_after
    info_v21 = json.loads((out_v21 / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info_v21["codebase_version"] == "v2.1"
    ep0_pq = pq.read_table(out_v21 / "data" / "chunk-000" / "episode_000000.parquet")
    ep0_mp4 = _decode_mp4_rgb_frames(out_v21 / "videos" / "chunk-000" / "observation.images.top" / "episode_000000.mp4")
    assert ep0_pq.num_rows == len(ep0_mp4) == 90 - sess.episodes[0]["metrics"]["mid_noop_count"]
    ep_stats_rows = [json.loads(line) for line in (out_v21 / "meta" / "episodes_stats.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ep0_ac = np.asarray(ep0_pq["action"].to_pylist(), dtype=np.float64)
    assert np.allclose(ep_stats_rows[0]["stats"]["action"]["q01"], np.percentile(ep0_ac, 1, axis=0), atol=1e-4)
    assert np.allclose(ep_stats_rows[0]["stats"]["action"]["q99"], np.percentile(ep0_ac, 99, axis=0), atol=1e-4)

    # Clear noop pruning resets recipe and preview summary cleanly
    res_clear = mgr.batch_action(sid, action="clear_noop_pruning")
    assert res_clear["affected"] == 2
    assert res_clear["recipe"]["prune_noops"] == {}
    assert res_clear["summary"]["noop_pruned_frames"] == 0
    assert res_clear["summary"]["frames_after"] == 240


def test_prune_noops_with_smooth_configs_and_abs_to_delta_zero_splice_spike(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ROBODATA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ROBODATA_DISABLE_HW_ENCODER", "1")
    ds_root = _build_synthetic_v3_dataset(tmp_path / "src_smooth")
    mgr = StudioManager(recipe_cache_root=tmp_path / "recipes", demo_cache_root=tmp_path / "demos")
    sess = mgr.open_dataset(kind="local", path=str(ds_root), start_deep_scan=False)

    # Inject mild bounded drift (~0.0008/step over 20 frames -> total ~0.016 <= 0.02 splice guard) into ep 0
    s0, a0 = _make_so101_traj(90, (25, 45), mild_drift=0.0008, jitter=0.0004)
    sess.episodes_cache[0]["state"] = s0
    sess.episodes_cache[0]["action"] = a0

    apply_curation_mutation(
        sess,
        recipe_cache_root=tmp_path / "recipes",
        decisions={"1": "drop", "2": "drop"},
        smooth_configs={"0": {"method": "savgol", "window": 5, "polyorder": 2, "columns": ["action"]}},
        prune_noops={"0": True},
    )
    out_dir = tmp_path / "out_smooth_delta"
    session_meta, ep_cache, ep_list, recipe_copy = sess.export_inputs()
    res = export_dataset_multiformat(
        source_root=ds_root, output_dir=out_dir, session_meta=session_meta,
        episodes_summary=ep_list, episodes_data=ep_cache, recipe=recipe_copy,
        export_format="lerobot_v3", mode="physical", min_frames=4,
        transforms={"action_mode": "abs_to_delta"},
    )
    assert res["frames_exported"] < 90
    tbl = pq.read_table(out_dir / "data" / "chunk-000" / "file-000.parquet")
    ac_delta = np.asarray(tbl["action"].to_pylist(), dtype=np.float64)[:, :5]
    # Continuous single-step velocity is ~0.014; if delta were taken AFTER pruning across the 20f drift,
    # splice jump would spike to ~0.030+. Computing continuous delta BEFORE pick keeps every step smooth!
    assert float(np.max(np.abs(ac_delta))) < 0.022


def test_language_qc_insights_unify_phrasings_opt_in_safety_and_vlm_conflict_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("ROBODATA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ROBODATA_DISABLE_HW_ENCODER", "1")
    ds_root = _build_synthetic_v3_dataset(tmp_path / "src_lang")

    app = create_app()
    client = TestClient(app)
    r_open = client.post("/api/studio/open", json={"kind": "local", "path": str(ds_root)})
    assert r_open.status_code == 200, r_open.text
    sid = r_open.json()["session_id"]

    # Default auto_clean template & non-noop batch actions MUST NOT enable prune_noops
    assert "prune_noops" not in default_batch_template()["auto_clean"]
    for action_name in ("adopt_all_trims", "repair_all_spikes", "adopt_lag_alignments", "smooth_high_jerk"):
        r_ba = client.post(f"/api/studio/sessions/{sid}/batch-action", json={"action": action_name})
        assert r_ba.status_code == 200
        assert r_ba.json()["recipe"].get("prune_noops", {}) == {}

    # Insights exposes language_qc with phrasing cluster ("pick up the red cube" vs "Pick up red cube!")
    r_ins = client.get(f"/api/studio/sessions/{sid}/insights")
    assert r_ins.status_code == 200
    lqc = r_ins.json()["language_qc"]
    assert len(lqc["phrasing_clusters"]) == 1
    assert lqc["phrasing_clusters"][0]["canonical_task"] == "pick up the red cube"
    assert lqc["suggested_overrides"] == {"1": "pick up the red cube"}

    # Batch action unify_task_phrasings canonicalizes ep 1 via HTTP API
    r_unify = client.post(f"/api/studio/sessions/{sid}/batch-action", json={"action": "unify_task_phrasings"})
    assert r_unify.status_code == 200
    assert r_unify.json()["affected"] == 1
    assert r_unify.json()["recipe"]["task_overrides"]["1"] == "pick up the red cube"
    r_ins2 = client.get(f"/api/studio/sessions/{sid}/insights")
    assert r_ins2.json()["language_qc"]["phrasing_clusters"] == []

    # PATCH /curation roundtrip for prune_noops: set, verify recipe + preview summary, then undo/clear via None & False
    r_patch_set = client.patch(f"/api/studio/sessions/{sid}/curation", json={"prune_noops": {"0": True, "1": True}})
    assert r_patch_set.status_code == 200, r_patch_set.text
    b_set = r_patch_set.json()
    assert b_set["recipe"]["prune_noops"] == {"0": True, "1": True}
    assert b_set["summary"]["noop_pruned_episodes"] == 2
    assert b_set["summary"]["noop_pruned_frames"] > 0

    r_patch_undo = client.patch(f"/api/studio/sessions/{sid}/curation", json={"prune_noops": {"0": None, "1": False}})
    assert r_patch_undo.status_code == 200, r_patch_undo.text
    b_undo = r_patch_undo.json()
    assert b_undo["recipe"]["prune_noops"] == {}
    assert b_undo["summary"]["noop_pruned_episodes"] == 0
    assert b_undo["summary"]["noop_pruned_frames"] == 0

    # Recipe sanitize round-trip preserves valid prune_noops and strips False/unknown keys
    san = sanitize_recipe_dict(
        {"prune_noops": {"0": True, "1": False, "999": True}},
        session_id=sid, source_root=ds_root, episode_rows={0: 90, 1: 90, 2: 60},
    )
    assert san["prune_noops"] == {"0": True}

    # Optional VLM task-conflict endpoint skips gracefully offline when VLM is disabled
    r_vlm = client.post(f"/api/studio/sessions/{sid}/vlm/task-conflict", json={"episode_index": 0})
    assert r_vlm.status_code == 200, r_vlm.text
    body = r_vlm.json()
    assert body["episode_index"] == 0
    assert body["available"] is False
    assert body["conflict"] is False
    assert body["mode"] == "offline_skipped"

    # Unknown episode returns 404
    r_404 = client.post(f"/api/studio/sessions/{sid}/vlm/task-conflict", json={"episode_index": 999})
    assert r_404.status_code == 404


def test_libero_7d_joint_states_and_7d_delta_actions_noop_regression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Regression for #18: 7D Panda obs/joint_states (no gripper) + 7D delta actions must detect all delta no-ops."""
    monkeypatch.setenv("ROBODATA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ROBODATA_DISABLE_HW_ENCODER", "1")
    libero_dir = tmp_path / "libero_raw"
    libero_dir.mkdir(parents=True, exist_ok=True)

    n = 80
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # 7D Panda arm joint_states where dim_6 (wrist joint 7) oscillates across outer quartiles
    joints = np.zeros((n, 7), dtype=np.float32)
    for j in range(6):
        joints[:, j] = (0.5 + 0.1 * j) * np.sin(np.pi * t)
    joints[:, 6] = np.where(np.sin(6.0 * np.pi * t) >= 0.0, 0.9, -0.9)

    # 7D delta EE actions with 2 mid-episode zero-delta pauses (10..19 & 55..64) + gripper close at 38
    actions = np.zeros((n, 7), dtype=np.float32)
    actions[:, 0] = 0.06 * np.sin(np.pi * t)
    actions[:, 1] = 0.04 * np.cos(2.0 * np.pi * t)
    actions[:, 2] = 0.03
    actions[0, :6] = 0.0
    actions[-1, :6] = 0.0
    actions[:, 6] = -1.0
    actions[38:, 6] = 1.0
    actions[10:20, :6] = 0.0
    actions[36:41, :6] = 0.0  # zero XYZ around gripper close -> MUST stay preserved
    actions[55:65, :6] = 0.0

    frames = np.full((n, 64, 64, 3), 80, dtype=np.uint8)
    with h5py.File(libero_dir / "task_0_demo.hdf5", "w") as hf:
        data_grp = hf.create_group("data")
        data_grp.attrs["problem_info"] = json.dumps({"language_instruction": "pick up the bowl"})
        demo = data_grp.create_group("demo_0")
        demo.create_dataset("actions", data=actions)
        obs = demo.create_group("obs")
        obs.create_dataset("joint_states", data=joints)
        obs.create_dataset("agentview_rgb", data=frames)

    # Direct engine call with dim_0..dim_6 feature names
    res_direct = detect_mid_noop_mask(joints, actions, feature_names=[f"dim_{i}" for i in range(7)], fps=20.0)
    assert res_direct["space"] == "delta"
    assert res_direct["spans"] == [[10, 19], [55, 64]]
    assert res_direct["dropped_count"] == 20
    assert res_direct["keep_mask"][36:41].all()

    # End-to-end StudioManager open + adopt_noop_pruning + export
    mgr = StudioManager(recipe_cache_root=tmp_path / "recipes", demo_cache_root=tmp_path / "demos")
    sess = mgr.open_dataset(kind="local", path=str(libero_dir), start_deep_scan=False)
    assert sess.episodes[0]["metrics"]["mid_noop_count"] == 20
    mgr.batch_action(sess.session_id, action="adopt_noop_pruning")
    out_dir = tmp_path / "out_libero_pruned"
    sm, ec, el, rc = sess.export_inputs()
    exp = export_dataset_multiformat(
        source_root=libero_dir, output_dir=out_dir, session_meta=sm,
        episodes_summary=el, episodes_data=ec, recipe=rc,
        export_format="lerobot_v3", mode="physical", min_frames=4,
    )
    assert exp["frames_exported"] == 60
    summary = compute_before_after_summary(el, rc, repo_or_path=str(libero_dir))
    assert summary["frames_after"] == 60
