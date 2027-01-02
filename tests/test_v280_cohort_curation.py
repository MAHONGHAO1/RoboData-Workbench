"""Unit & integration tests for RoboData v2.8 Layer-3 Coverage-Preserving Cohort Curation (CPCC)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import h5py
import numpy as np
import pytest

from robodata.mcp_server import create_mcp_server
from robodata.studio.cohort_curation import (
    apply_keep_ratio_to_curation,
    compute_cohort_curation,
)
from robodata.studio.dataset_toxicity import compute_action_conflicts, compute_workspace_coverage
from robodata.studio.engine import StudioManager
from robodata.studio.insights import compute_dataset_insights
from robodata.web import create_app


def _make_traj(
    n: int = 90,
    *,
    target_xy: tuple[float, float] = (1.0, 0.0),
    pause_slice: tuple[int, int] | None = None,
    gripper_actuate_at: int | None = None,
    wiggle_amp: float = 0.0,
    jitter_amp: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic 7-DoF (xyz + rot + gripper) trajectory with controllable defects."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    u = t.copy()
    if pause_slice is not None:
        p0, p1 = pause_slice
        u[p0:p1] = u[p0]
        if p1 < n:
            u[p1:] = np.linspace(u[p0], 1.0, n - p1)
    s = 3.0 * u * u - 2.0 * u * u * u  # smooth minimum-jerk progress
    x = target_xy[0] * s + wiggle_amp * np.sin(6.0 * np.pi * u) * np.sin(np.pi * u)
    y = target_xy[1] * s + wiggle_amp * np.cos(5.0 * np.pi * u) * np.sin(np.pi * u)
    z = 0.35 * np.sin(np.pi * s) + 0.1 * s
    rx = 0.25 * s
    ry = -0.20 * s
    rz = 0.15 * np.sin(np.pi * s)
    if jitter_amp > 0.0:
        x += jitter_amp * rng.normal(size=n)
        y += jitter_amp * rng.normal(size=n)
        z += jitter_amp * rng.normal(size=n)
    grip = np.full(n, -1.0, dtype=np.float64)
    if gripper_actuate_at is not None:
        grip[gripper_actuate_at:] = 1.0
    else:
        grip[n // 2 :] = 1.0
    state = np.column_stack([x, y, z, rx, ry, rz, grip]).astype(np.float32)
    action = np.vstack([state[1:], state[-1:]]).astype(np.float32)
    return state, action


def _to_delta_eef(state: np.ndarray) -> np.ndarray:
    """Convert a 7-DoF pose+gripper trajectory into Delta-EEF action commands."""
    delta = np.zeros_like(state, dtype=np.float32)
    delta[:-1, :6] = (state[1:, :6] - state[:-1, :6]) * 4.0
    delta[:, 6] = state[:, 6]
    return delta


def test_cpcc_signals_position_delta_scale_invariance_and_gripper_window():
    names = ["eef_x", "eef_y", "eef_z", "rx", "ry", "rz", "gripper"]
    eps: list[dict[str, Any]] = []
    eff_pos: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    eff_delta_only: dict[int, tuple[np.ndarray | None, np.ndarray]] = {}

    # 6 crisp experts (0..5), including ep 5 with a brief fine-grasp pause right at gripper close
    for i in range(6):
        pause = (40, 48) if i == 5 else None
        s, a = _make_traj(90, target_xy=(1.0 + 0.04 * i, 0.05 * i), pause_slice=pause, gripper_actuate_at=44, seed=i)
        eps.append({"episode_index": i, "task": "pick_can", "row_count": len(s), "score": 100, "grade": "good"})
        eff_pos[i] = (s, a)
        eff_delta_only[i] = (None, _to_delta_eef(s))

    # 3 novices: ep 6 sustained mid-hesitation (away from gripper), ep 7 wandering/backtracking, ep 8 choppy tremor
    s6, a6 = _make_traj(140, target_xy=(1.0, 0.0), pause_slice=(20, 72), gripper_actuate_at=105, seed=6)
    s7, a7 = _make_traj(150, target_xy=(1.0, 0.0), wiggle_amp=0.55, gripper_actuate_at=75, seed=7)
    s8, a8 = _make_traj(120, target_xy=(1.0, 0.0), jitter_amp=0.05, gripper_actuate_at=60, seed=8)
    for idx, (s, a) in ((6, (s6, a6)), (7, (s7, a7)), (8, (s8, a8))):
        eps.append({"episode_index": idx, "task": "pick_can", "row_count": len(s), "score": 100, "grade": "good"})
        eff_pos[idx] = (s, a)
        eff_delta_only[idx] = (None, _to_delta_eef(s))

    res_pos = compute_cohort_curation(eps, eff_pos, {}, {}, {}, {}, names, fps=30.0, keep_ratio=6 / 9)
    by_id = {e["episode_index"]: e for e in res_pos["episodes"]}
    # Gripper actuation pause in ep 5 is excluded from mid_hesitation_ratio vs ep 6 real mid-hesitation
    assert by_id[5]["mid_hesitation_ratio"] < 0.08
    assert by_id[6]["mid_hesitation_ratio"] > 0.28
    assert by_id[7]["path_excess_ratio"] > 1.40
    assert by_id[8]["smoothness_z"] < by_id[0]["smoothness_z"] - 0.8
    assert set(res_pos["recommended_drop_indices"]) == {6, 7, 8}
    assert all(e["reason_zh"] and e["reason_en"] for e in res_pos["dropped_reasons"])

    # Scale invariance: 100x scaled coordinates must produce identical ranking and drop set
    eff_scaled = {i: (s * 100.0, a * 100.0) for i, (s, a) in eff_pos.items()}
    res_scaled = compute_cohort_curation(eps, eff_scaled, {}, {}, {}, {}, names, fps=30.0, keep_ratio=6 / 9)
    assert res_scaled["ranked_episode_indices"] == res_pos["ranked_episode_indices"]
    assert res_scaled["recommended_drop_indices"] == res_pos["recommended_drop_indices"]

    # Pure Delta-EEF action space (state=None) must also identify delta space and drop the 3 novices
    res_delta = compute_cohort_curation(eps, eff_delta_only, {}, {}, {}, {}, names, fps=30.0, keep_ratio=6 / 9)
    assert all(e["action_space"] == "delta" for e in res_delta["episodes"])
    assert set(res_delta["recommended_drop_indices"]) == {6, 7, 8}


def test_cpcc_preserves_rare_corner_coverage_vs_nocov_ablation():
    names = ["eef_x", "eef_y", "eef_z", "rx", "ry", "rz", "gripper"]
    eps: list[dict[str, Any]] = []
    eff: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # 8 redundant center experts (fast & short, picking from center -> common goal (0, 0))
    for i in range(8):
        s, a = _make_traj(70, target_xy=(0.8 + 0.02 * i, 0.25 + 0.02 * i), seed=10 + i)
        eps.append({"episode_index": i, "task": "reach", "row_count": len(s), "score": 100, "grade": "good"})
        eff[i] = (s, a)

    # Ep 8 & 9: valid rare-corner episodes (reaching distinct workspace corners, slightly longer but smooth & direct)
    s_corner, a_corner = _make_traj(98, target_xy=(-1.1, 1.1), seed=99)
    eps.append({"episode_index": 8, "task": "reach", "row_count": len(s_corner), "score": 100, "grade": "good"})
    eff[8] = (s_corner, a_corner)

    s_corner2, a_corner2 = _make_traj(100, target_xy=(1.1, -1.1), seed=100)
    eps.append({"episode_index": 9, "task": "reach", "row_count": len(s_corner2), "score": 100, "grade": "good"})
    eff[9] = (s_corner2, a_corner2)

    # Ep 10: hard-error crash trajectory in a unique corner (must NOT be rescued by coverage!)
    s_bad, a_bad = _make_traj(130, target_xy=(-1.2, -1.2), wiggle_amp=0.7, seed=101)
    eps.append({
        "episode_index": 10, "task": "reach", "row_count": len(s_bad), "score": 45, "grade": "error",
        "issues": [{"rule": "signal_step_spike", "severity": "error"}],
    })
    eff[10] = (s_bad, a_bad)

    res_cpcc = compute_cohort_curation(eps, eff, {}, {}, {}, {}, names, fps=30.0, keep_ratio=0.72, coverage_weight=0.35)
    res_nocov = compute_cohort_curation(eps, eff, {}, {}, {}, {}, names, fps=30.0, keep_ratio=0.72, coverage_weight=0.0)

    # CPCC keeps BOTH valid rare corners while still dropping hard-error ep 10
    assert 8 in res_cpcc["recommended_keep_indices"]
    assert 9 in res_cpcc["recommended_keep_indices"]
    assert 10 in res_cpcc["recommended_drop_indices"]
    # Ablation without coverage drops both longer corner episodes and collapses 8x8 coverage
    assert 8 in res_nocov["recommended_drop_indices"] or 9 in res_nocov["recommended_drop_indices"]
    assert res_cpcc["coverage_retention_pct"] > res_nocov["coverage_retention_pct"]

    # Occupied cells before matches compute_workspace_coverage exactly
    ws_cov = compute_workspace_coverage(eps, eff, {}, names)
    assert res_cpcc["occupied_cells_before"] == ws_cov["occupied_cells"]


def test_cpcc_asymmetric_conflict_culpability_avoids_double_drop():
    names = ["eef_x", "eef_y", "eef_z", "rx", "ry", "rz", "gripper"]
    # 4 clean majority demos crossing (0,0) in +X direction, 1 minority rogue demo crossing (0,0) in -X
    eps: list[dict[str, Any]] = []
    eff: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    t_lin = np.linspace(-1.0, 1.0, 80, dtype=np.float32)
    grip = np.where(t_lin > 0.0, 1.0, -1.0).astype(np.float32)
    for i in range(4):
        s = np.column_stack([t_lin, (0.15 + 0.01 * i) * t_lin, 0.2 * np.ones_like(t_lin), 0.1 * t_lin, -0.1 * t_lin, np.zeros_like(t_lin), grip])
        a = np.vstack([s[1:], s[-1:]])
        eps.append({"episode_index": i, "task": "push", "row_count": len(s), "score": 100, "grade": "good"})
        eff[i] = (s, a)
    s_rogue = np.column_stack([-t_lin, -0.15 * t_lin, 0.2 * np.ones_like(t_lin), -0.1 * t_lin, 0.1 * t_lin, np.zeros_like(t_lin), grip])
    a_rogue = np.vstack([s_rogue[1:], s_rogue[-1:]])
    eps.append({"episode_index": 4, "task": "push", "row_count": len(s_rogue), "score": 100, "grade": "good"})
    eff[4] = (s_rogue, a_rogue)

    conflicts = compute_action_conflicts(eps, eff, {}, {}, names, has_cameras=False)
    assert conflicts["conflict_pair_count"] >= 4

    res = compute_cohort_curation(
        eps, eff, {}, {}, conflicts, {}, names, fps=30.0, keep_ratio=0.80, coverage_weight=0.0, conflict_weight=0.45,
    )
    by_id = {e["episode_index"]: e for e in res["episodes"]}
    # Minority rogue ep 4 takes far greater culpability than majority episodes 0..3
    assert by_id[4]["conflict_culpability"] > max(by_id[i]["conflict_culpability"] for i in range(4)) * 2.0
    assert res["recommended_drop_indices"] == [4]
    assert res["recommended_keep_indices"] == [0, 1, 2, 3]

    # Pairwise quality asymmetry: good ep 0 vs hesitant ep 1 -> lower-quality ep 1 takes primary blame
    s_good, a_good = _make_traj(80, target_xy=(1.0, 0.0), seed=301)
    s_hes, a_hes = _make_traj(130, target_xy=(-1.0, 0.0), pause_slice=(20, 70), gripper_actuate_at=100, seed=302)
    pair_eps = [
        {"episode_index": 0, "task": "pair", "row_count": len(s_good), "score": 100, "grade": "good"},
        {"episode_index": 1, "task": "pair", "row_count": len(s_hes), "score": 100, "grade": "good"},
    ]
    pair_eff = {0: (s_good, a_good), 1: (s_hes, a_hes)}
    pair_conf = {"top_conflicts": [{"episode_a": 0, "episode_b": 1, "cosine_sim": -0.96, "state_dist": 0.05}]}
    res_pair = compute_cohort_curation(pair_eps, pair_eff, {}, {}, pair_conf, {}, names, fps=30.0, keep_ratio=0.50, coverage_weight=0.0)
    p_by_id = {e["episode_index"]: e for e in res_pair["episodes"]}
    assert p_by_id[1]["conflict_culpability"] > p_by_id[0]["conflict_culpability"] * 2.0
    assert res_pair["recommended_keep_indices"] == [0]
    assert res_pair["recommended_drop_indices"] == [1]


def test_cpcc_edge_cases_multitask_clean_cohort_and_triage_guard():
    # Empty cohort
    empty = compute_cohort_curation([], {}, {}, {}, {}, {})
    assert empty["evaluated_episodes"] == 0
    assert empty["recommended_keep_indices"] == []
    assert empty["coverage_retention_pct"] == 100.0

    # Invalid keep_ratio validation
    with pytest.raises(ValueError):
        compute_cohort_curation([], {}, {}, {}, {}, {}, keep_ratio=1.2)
    with pytest.raises(ValueError):
        apply_keep_ratio_to_curation(empty, 0.1)

    # Clean homogeneous cohort -> adaptive elbow drops 0 episodes (zero false drops!)
    names = ["eef_x", "eef_y", "eef_z", "rx", "ry", "rz", "gripper"]
    clean_eps, clean_eff = [], {}
    for i in range(6):
        s, a = _make_traj(80 + (i % 3), target_xy=(1.0, 0.05 * i), seed=400 + i)
        clean_eps.append({"episode_index": i, "task": "clean_task", "row_count": len(s), "score": 100, "grade": "good"})
        clean_eff[i] = (s, a)
    res_clean = compute_cohort_curation(clean_eps, clean_eff, {}, {}, {}, {}, names, fps=30.0)
    assert res_clean["recommended_drop_count"] == 0

    # Aborted short episode flagged in outcome_triage must NOT outrank complete experts
    s_short, a_short = _make_traj(22, target_xy=(0.3, 0.0), seed=499)
    clean_eps.append({"episode_index": 6, "task": "clean_task", "row_count": len(s_short), "score": 100, "grade": "good"})
    clean_eff[6] = (s_short, a_short)
    triage = {"flagged_episodes": [{"episode_index": 6, "confidence": 0.88, "summary_zh": "时长异常短促", "summary_en": "Aborted early"}]}
    res_triage = compute_cohort_curation(clean_eps, clean_eff, {}, {}, {}, triage, names, fps=30.0)
    assert 6 in res_triage["recommended_drop_indices"]
    assert res_triage["ranked_episode_indices"][-1] == 6

    # Multi-task cohort preserves every task's top episodes + deterministic repeated runs
    mt_eps = list(clean_eps[:6])
    mt_eff = dict(list(clean_eff.items())[:6])
    for j in range(4):
        s, a = _make_traj(90 + 15 * j, target_xy=(0.8, 0.8), seed=500 + j)
        mt_eps.append({"episode_index": 10 + j, "task": "second_task", "row_count": len(s), "score": 100, "grade": "good"})
        mt_eff[10 + j] = (s, a)
    r1 = compute_cohort_curation(mt_eps, mt_eff, {}, {}, {}, {}, names, fps=30.0, keep_ratio=0.75)
    r2 = compute_cohort_curation(mt_eps, mt_eff, {}, {}, {}, {}, names, fps=30.0, keep_ratio=0.75)
    assert r1 == r2
    assert r1["task_cohorts"] == 2
    assert any(i >= 10 for i in r1["recommended_keep_indices"])
    assert apply_keep_ratio_to_curation(r1, 0.75) == r1["recommended_drop_indices"]


def _write_synthetic_robomimic_hdf5(path: Path) -> Path:
    """Create a realistic hdf5_robomimic dataset (obs/robot0_joint_pos + 7D Delta-EEF actions)."""
    with h5py.File(path, "w") as hf:
        hf.attrs["task"] = "robomimic_can_synth"
        data_grp = hf.create_group("data")
        for idx in range(10):
            demo = data_grp.create_group(f"demo_{idx}")
            obs = demo.create_group("obs")
            if idx < 7:
                # 7 smooth expert demos (ep 6 detours cleanly via a unique corner waypoint to the same goal)
                s, _ = _make_traj(80 if idx < 6 else 95, target_xy=(0.8 + 0.05 * idx, 0.1 * idx), seed=600 + idx)
                if idx == 6:
                    arch = np.sin(np.linspace(0.0, np.pi, len(s)))
                    s[:, 0] -= 0.7 * arch
                    s[:, 1] += 0.9 * arch
            else:
                # 3 novice demos with sustained mid-hesitation and wandering
                s, _ = _make_traj(145, target_xy=(0.85, 0.1), pause_slice=(20, 68), wiggle_amp=0.45, gripper_actuate_at=110, seed=600 + idx)
            # Joint positions: 7 continuous joints (no binary gripper in state, just like Panda joint_pos)
            joint_pos = s.copy()
            joint_pos[:, 6] = 0.4 * np.sin(np.linspace(0.0, np.pi, len(s)))
            eef_pos = s[:, :3].copy()
            delta_act = _to_delta_eef(s)
            obs.create_dataset("robot0_joint_pos", data=joint_pos.astype(np.float32))
            obs.create_dataset("robot0_eef_pos", data=eef_pos.astype(np.float32))
            demo.create_dataset("actions", data=delta_act.astype(np.float32))
    return path


def test_robomimic_hdf5_end_to_end_studio_api_and_mcp(tmp_path: Path):
    h5_path = _write_synthetic_robomimic_hdf5(tmp_path / "can_mh_synth.hdf5")
    mgr = StudioManager(
        recipe_cache_root=tmp_path / "recipes",
        demo_cache_root=tmp_path / "demo_cache",
        mapping_cache_root=tmp_path / "mappings",
    )
    sess = mgr.open_dataset(kind="local", path=str(h5_path), start_deep_scan=False)
    assert "hdf5_robomimic" in sess.robot
    assert len(sess.episodes) == 10

    ins = sess.insights()
    cc = ins["cohort_curation"]
    assert cc["evaluated_episodes"] == 10
    assert all(e["action_space"] == "delta" for e in cc["episodes"])
    # Bottom 3 ranked episodes must be the 3 novice demos (7, 8, 9), while corner expert 6 is kept
    assert set(cc["ranked_episode_indices"][-3:]) == {7, 8, 9}
    assert 6 in cc["recommended_keep_indices"]
    assert cc["coverage_retention_pct"] >= 85.0

    # Non-destructive batch_action("apply_cohort_curation") writes recipe.json & reset_all restores
    batch_res = mgr.batch_action(sess.session_id, action="apply_cohort_curation", keep_ratio=0.70)
    assert batch_res["affected"] == 3
    assert set(batch_res["recipe"]["decisions"].keys()) == {"7", "8", "9"}
    assert all(v == "drop" for v in batch_res["recipe"]["decisions"].values())
    assert batch_res["summary"]["episodes_after"] == 7

    reset_res = mgr.batch_action(sess.session_id, action="reset_all")
    assert reset_res["recipe"]["decisions"] == {}
    assert reset_res["summary"]["episodes_after"] == 10

    # MCP integration: run_quality_check exposes cohort_curation; edit_recipe applies it with keep_ratio
    mcp = create_mcp_server(manager=mgr, settings_dir=tmp_path / "settings")

    async def _check_mcp() -> None:
        qc_raw = await mcp.call_tool("run_quality_check", {"session_id": sess.session_id, "include_insights": True})
        qc = json.loads(qc_raw[0][0].text if isinstance(qc_raw, tuple) else qc_raw[0].text)
        assert qc["insights"]["cohort_curation"]["evaluated_episodes"] == 10

        ed_raw = await mcp.call_tool(
            "edit_recipe",
            {"session_id": sess.session_id, "batch_action": "apply_cohort_curation", "keep_ratio": 0.70},
        )
        ed = json.loads(ed_raw[0][0].text if isinstance(ed_raw, tuple) else ed_raw[0].text)
        assert ed["batch"]["affected"] == 3
        assert ed["summary"]["episodes_after"] == 7

    asyncio.run(_check_mcp())
    mgr.batch_action(sess.session_id, action="reset_all")

    # FastAPI HTTP endpoint parity (zero new routes, batch-action supports apply_cohort_curation + keep_ratio)
    app = create_app()
    client = TestClient(app)
    open_resp = client.post("/api/studio/open", json={"kind": "demo"})
    assert open_resp.status_code == 200
    sid = open_resp.json()["session_id"]
    client.post(f"/api/studio/sessions/{sid}/batch-action", json={"action": "reset_all"})
    try:
        ins_http = client.get(f"/api/studio/sessions/{sid}/insights")
        assert ins_http.status_code == 200
        assert "cohort_curation" in ins_http.json()

        bad_ratio = client.post(
            f"/api/studio/sessions/{sid}/batch-action",
            json={"action": "apply_cohort_curation", "keep_ratio": 0.1},
        )
        assert bad_ratio.status_code == 422

        ok_batch = client.post(
            f"/api/studio/sessions/{sid}/batch-action",
            json={"action": "apply_cohort_curation", "keep_ratio": 0.75},
        )
        assert ok_batch.status_code == 200
        assert ok_batch.json()["affected"] >= 1
    finally:
        client.post(f"/api/studio/sessions/{sid}/batch-action", json={"action": "reset_all"})


def test_cpcc_penalizes_terminal_drift_and_short_abort_without_singleton_rescue():
    """In a tight-goal cohort, failed terminal-drift and short-abort demos must drop, not get rescued by singleton cells."""
    names = ["ee_x", "ee_y", "ee_z", "ee_ori_x", "ee_ori_y", "ee_ori_z", "gripper"]
    eps: list[dict[str, Any]] = []
    eff: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(18):
        s, a = _make_traj(100 + (i % 5), target_xy=(1.0 + 0.02 * (i % 4), 0.1 + 0.01 * (i % 3)), seed=600 + i)
        eps.append({"episode_index": i, "task": "tight_goal", "row_count": len(s), "score": 100, "grade": "good"})
        eff[i] = (s, a)
    # Ep 18: failed terminal drift into an outlier corner cell (wandering + wrong endpoint!)
    s_drift, a_drift = _make_traj(135, target_xy=(-0.6, -0.8), wiggle_amp=0.35, seed=618)
    eps.append({"episode_index": 18, "task": "tight_goal", "row_count": len(s_drift), "score": 100, "grade": "good"})
    eff[18] = (s_drift, a_drift)
    # Ep 19: prematurely aborted short demo (55% of median duration, ends halfway!)
    s_short, a_short = _make_traj(55, target_xy=(0.45, 0.05), seed=619)
    eps.append({"episode_index": 19, "task": "tight_goal", "row_count": len(s_short), "score": 100, "grade": "good"})
    eff[19] = (s_short, a_short)

    res = compute_cohort_curation(eps, eff, {}, {}, {}, {}, names, fps=20.0, keep_ratio=0.90)
    by_id = {e["episode_index"]: e for e in res["episodes"]}
    assert set(res["recommended_drop_indices"]) == {18, 19}
    assert "terminal_pose_drift" in by_id[18]["reasons"]
    assert "premature_short" in by_id[19]["reasons"] or "terminal_pose_drift" in by_id[19]["reasons"]


def test_hdf5_semantic_names_gripper_safety_and_cpcc_edge_guards():
    """Guard against ee_ori_z/joint_6 gripper FPs, axis_angle leaks, column shifts, jitter, bimodal modes, and n>512 self-mask."""
    from robodata.studio.cohort_curation import _select_translation_subdims
    from robodata.studio.hdf5_loader import _infer_hdf5_feature_names
    from robodata.studio.outcome_triage import (
        _select_terminal_pose_dims,
        compute_task_outcome_triage,
        detect_gripper_channel_indices,
    )

    ee_names = _infer_hdf5_feature_names("obs/ee_states", 6)
    j_names = _infer_hdf5_feature_names("obs/joint_states", 7)
    assert ee_names == ["ee_x", "ee_y", "ee_z", "ee_ori_x", "ee_ori_y", "ee_ori_z"]
    assert j_names == [f"joint_{i}" for i in range(7)]
    assert detect_gripper_channel_indices(ee_names, 6) == []
    assert detect_gripper_channel_indices(j_names, 7) == []

    rng = np.random.default_rng(7)
    s8 = rng.normal(size=(30, 8)).astype(np.float64)
    dims8, iso8 = _select_terminal_pose_dims(
        ["eef.x", "eef.y", "eef.z", "eef.axis_angle.x", "eef.axis_angle.y", "eef.axis_angle.z", "gripper.left.pos", "gripper.right.pos"],
        8,
        s8,
    )
    assert (dims8, iso8) == ([0, 1, 2], True)
    _, iso_joint = _select_terminal_pose_dims(
        ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"],
        6,
        s8[:, :6],
    )
    assert iso_joint is False
    assert _select_translation_subdims([0, 1, 2], ["primary_x", "carry_y", "origin_z"], 3) == ([0, 1, 2], True)

    # Constant ee_z + 0.5% endpoint jitter + valid 3-ep minor mode + steady-yaw 6D ee_states
    eps: list[dict[str, Any]] = []
    cache: dict[int, dict[str, np.ndarray]] = {}
    eff: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(50):
        goal = np.array([0.5 + (0.005 if i in (1, 2) else 0.0), 0.2, 0.7]) if i < 47 else np.array([-0.4, -0.3, 0.7])
        pos = np.linspace([0.0, 0.0, 0.7 if i == 14 else 0.3], goal, 60)
        yaw = np.linspace(0.0, 0.02 if i in (3, 4) else 0.8, 60)
        ori = np.column_stack([np.full(60, 3.1), np.zeros(60), yaw])
        s = np.hstack([pos, ori]).astype(np.float32)
        a = s.copy()
        if i < 5:
            a[0, 0] = np.inf  # non-finite action must not poison outcome_triage
        eps.append({"episode_index": i, "task": "bimodal", "row_count": 60, "score": 100, "grade": "good", "issues": []})
        cache[i] = {"state": s, "action": a}
        eff[i] = (s, s)
    tri = compute_task_outcome_triage(eps, cache, {}, {}, {}, ee_names, 20.0)
    assert tri["suspected_episode_indices"] == []
    cpcc = compute_cohort_curation(eps, eff, {}, {}, {}, tri, ee_names, fps=20.0)
    dropped = set(cpcc["recommended_drop_indices"])
    assert not ({1, 2, 3, 4, 14, 47, 48, 49} & dropped)

    # n=600 (>512 ref pool cap): exact self-masking catches a 2-outlier failed pair
    eps600, cache600 = [], {}
    for i in range(600):
        goal = np.array([0.5, 0.2, 0.5]) if i < 598 else np.array([-0.5, -0.5, 0.9])
        s = np.hstack([np.linspace([0.0, 0.0, 0.2], goal, 40), np.zeros((40, 3))]).astype(np.float32)
        eps600.append({"episode_index": i, "task": "large", "row_count": 40})
        cache600[i] = {"state": s, "action": s}
    tri600 = compute_task_outcome_triage(eps600, cache600, {}, {}, {}, ee_names, 20.0)
    assert set(tri600["suspected_episode_indices"]) == {598, 599}
