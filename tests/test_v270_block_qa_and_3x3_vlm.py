"""Unit and integration tests for pure-NumPy Block-QA and quality-aware 3x3 VLM sampling."""

from __future__ import annotations

import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from robodata.studio import settings as studio_settings, vlm_engine
from robodata.studio.visual_qc import evaluate_block_qa_gate, evaluate_visual_sequence
from robodata.web import create_app


def _make_jpeg(color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_checker_frame(seed: int, h: int = 180, w: int = 320, shift: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 115.0 + 48.0 * ((((xx + shift) // 16 + yy // 16) % 2) * 2 - 1)
    return np.clip(base + rng.normal(0.0, 3.0, (h, w)), 0.0, 255.0).astype(np.float32)


def test_block_qa_clean_and_intermittent_defects():
    clean = [_make_checker_frame(i, shift=i % 4) for i in range(45)]
    res_clean = evaluate_block_qa_gate(clean, fps=30.0)
    assert res_clean["has_defect"] is False
    assert res_clean["dominant_defect"] == "clean"
    assert len(res_clean["clean_indices"]) == 45

    # Intermittent partial near-lens defocus occlusion (bottom-right half softened/brightened)
    occ = [_make_checker_frame(100 + i, shift=i % 4) for i in range(45)]
    for t in range(18, 25):
        occ[t] = occ[t].copy()
        occ[t][90:, 140:] = 210.0
    res_occ = evaluate_block_qa_gate(occ, fps=30.0)
    assert res_occ["has_defect"] is True
    assert "near_lens_occlusion" in res_occ["defect_types"]
    assert all(t in res_occ["flagged_frames"] for t in range(18, 25))

    # Intermittent exposure drift (global brightness jump)
    exp = [_make_checker_frame(200 + i, shift=i % 4) for i in range(45)]
    for t in range(15, 22):
        exp[t] = np.clip(exp[t] + 95.0, 0.0, 255.0)
    res_exp = evaluate_block_qa_gate(exp, fps=30.0)
    assert res_exp["has_defect"] is True
    assert "exposure_drift" in res_exp["defect_types"]

    # Blackout frames
    blk = [_make_checker_frame(300 + i, shift=i % 4) for i in range(45)]
    for t in range(10, 15):
        blk[t] = np.zeros((180, 320), dtype=np.float32)
    res_blk = evaluate_block_qa_gate(blk, fps=30.0)
    assert res_blk["has_defect"] is True
    assert "blackout_freeze" in res_blk["defect_types"]

    # Active-motion buffer freeze (identical frame repeated after motion onset)
    frz = [_make_checker_frame(400 + i, shift=(i * 3) % 16) for i in range(45)]
    frozen_frame = frz[25].copy()
    for t in range(26, 36):
        frz[t] = frozen_frame
    res_frz = evaluate_block_qa_gate(frz, fps=30.0)
    assert res_frz["has_defect"] is True
    assert "blackout_freeze" in res_frz["defect_types"]
    assert 30 in res_frz["flagged_frames"]

    # Intermittent motion blur (low-frequency washout over active textured background)
    blr = [_make_checker_frame(500 + i, shift=(i * 2) % 8) for i in range(45)]
    for t in range(20, 26):
        # 5x5 repeated box blur in pure NumPy
        arr = blr[t]
        for _ in range(3):
            p = np.pad(arr, 2, mode="edge")
            arr = (
                p[:-4, :-4] + p[:-4, 2:-2] + p[:-4, 4:]
                + p[2:-2, :-4] + p[2:-2, 2:-2] + p[2:-2, 4:]
                + p[4:, :-4] + p[4:, 2:-2] + p[4:, 4:]
            ) / 9.0
        blr[t] = arr.astype(np.float32)
    res_blr = evaluate_block_qa_gate(blr, fps=30.0)
    assert res_blr["has_defect"] is True
    assert "motion_blur" in res_blr["defect_types"]


def test_evaluate_visual_sequence_preserves_contract_and_merges_block_qa():
    # Uniform blur / uniform overexposure still detected by absolute checks
    yy, xx = np.mgrid[0:180, 0:320]
    blur_img = (90.0 + 0.15 * xx + 0.1 * yy).astype(np.float32)
    r_blur = evaluate_visual_sequence([(i * 10, blur_img) for i in range(10)], camera_name="cam", fps=30.0)
    assert any(it["rule"] == "visual_blur" for it in r_blur["issues"])
    assert "block_qa_score" in r_blur
    assert "freeze_frames" in r_blur

    over_img = _make_checker_frame(7)
    over_img[:120, :] = 252.0
    r_over = evaluate_visual_sequence([(i * 10, over_img) for i in range(10)], camera_name="cam", fps=30.0)
    assert any(it["rule"] == "visual_exposure" for it in r_over["issues"])

    # Clean sequence keeps zero warnings
    clean = [(i * 10, _make_checker_frame(20 + i, shift=i % 4)) for i in range(12)]
    r_clean = evaluate_visual_sequence(clean, camera_name="cam", fps=30.0)
    assert r_clean["issues"] == []


def test_montage_grid_shapes_and_motion_inflection_sampler():
    # 4 frames -> backward-compatible 2x2 (640x480)
    m4 = vlm_engine.build_episode_montage_jpeg([_make_jpeg((i * 50, 80, 120)) for i in range(4)], [0, 30, 60, 90])
    with Image.open(io.BytesIO(m4)) as im:
        assert im.size == (640, 480)

    # 9 frames -> 3x3 (960x720)
    m9 = vlm_engine.build_episode_montage_jpeg(
        [_make_jpeg((i * 25, 100, 180)) for i in range(9)],
        [0, 10, 25, 40, 60, 85, 105, 120, 149],
    )
    with Image.open(io.BytesIO(m9)) as im:
        assert im.size == (960, 720)

    # Explicit 1x2 decoupled grid
    m2 = vlm_engine.build_episode_montage_jpeg([_make_jpeg((10, 20, 30)), _make_jpeg((200, 100, 50))], [45, 149], grid_shape=(1, 2))
    with Image.open(io.BytesIO(m2)) as im:
        assert im.size == (640, 240)

    # Synthetic dual-valley trajectory (grasp pause near 60, release pause near 135)
    n = 180
    vel = np.ones(n, dtype=np.float64)
    vel[:10] = 0.0
    vel[170:] = 0.0
    vel[55:65] = 0.05
    vel[130:140] = 0.05
    state = np.cumsum(vel)[:, None].repeat(4, axis=1)
    res_clean = vlm_engine.select_motion_inflection_indices(n, k=9, fps=30.0, state=state)
    idxs = res_clean["indices"]
    assert len(idxs) == 9
    assert idxs == sorted(set(idxs))
    assert 48 <= res_clean["heuristic_cuts"][0] <= 72
    assert 122 <= res_clean["heuristic_cuts"][2] <= 150

    # Local substitution replaces flagged anchor while keeping clean anchors pinned
    target_to_flag = idxs[3]
    clean_only = [i for i in range(n) if i != target_to_flag]
    res_qa = vlm_engine.select_motion_inflection_indices(
        n, k=9, fps=30.0, state=state, clean_indices=clean_only, sharpness=np.ones(n) * 100.0
    )
    assert target_to_flag not in res_qa["indices"]
    assert idxs[0] in res_qa["indices"] and idxs[-1] in res_qa["indices"]

    # Curve-preserving QA swap-only regression: a flagged mid-motion span in visual embeddings
    # must NOT distort raw motion valleys (unlike legacy chord interpolation), yet still swaps out bad tiles
    angles = np.cumsum(np.where((np.arange(n) >= 54) & (np.arange(n) <= 64), 0.005,
                                np.where((np.arange(n) >= 130) & (np.arange(n) <= 138), 0.005, 0.08)))
    vis_emb = np.stack([np.cos(angles), np.sin(angles), np.zeros(n), np.zeros(n)], axis=1).astype(np.float32)
    flagged_mid = set(range(82, 108))
    clean_mid = [i for i in range(n) if i not in flagged_mid]
    res_vis_raw = vlm_engine.select_motion_inflection_indices(n, k=9, fps=30.0, visual_embeds=vis_emb)
    res_vis_qa = vlm_engine.select_motion_inflection_indices(
        n, k=9, fps=30.0, visual_embeds=vis_emb, clean_indices=clean_mid, sharpness=np.ones(n) * 80.0
    )
    assert res_vis_qa["heuristic_cuts"] == res_vis_raw["heuristic_cuts"]
    assert all(i not in flagged_mid for i in res_vis_qa["indices"])

    # Decoupled 1x3 mode (k=3 -> [0, t_grasp, n-1]) with clean terminal substitution & 960x240 auto-grid
    clean_no_tail = list(range(0, n - 8))
    res_3f = vlm_engine.select_motion_inflection_indices(
        n, k=3, fps=30.0, state=state, clean_indices=clean_no_tail, sharpness=np.ones(n) * 90.0
    )
    assert len(res_3f["indices"]) == 3
    assert res_3f["indices"][0] == 0
    assert 48 <= res_3f["indices"][1] <= 72
    assert res_3f["indices"][2] < n - 8
    m3 = vlm_engine.build_episode_montage_jpeg(
        [_make_jpeg((10, 20, 30)), _make_jpeg((80, 150, 60)), _make_jpeg((200, 100, 50))],
        res_3f["indices"],
    )
    with Image.open(io.BytesIO(m3)) as im:
        assert im.size == (960, 240)

    # Lightweight pure-NumPy visual embeddings return finite L2-normalized vectors
    emb = vlm_engine.compute_lightweight_visual_embeddings([_make_jpeg((40, 90, 140)), _make_jpeg((180, 60, 30))])
    assert emb.shape == (2, 768)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)


def test_router_vlm_samples_9_keyframes_for_online_3x3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ROBODATA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ROBODATA_DISABLE_HW_ENCODER", "1")
    monkeypatch.setenv("ROBODATA_WEB_HOST", "127.0.0.1")

    app = create_app()
    client = TestClient(app)
    open_res = client.post("/api/studio/open", json={"kind": "demo"})
    assert open_res.status_code == 200
    snap = open_res.json()
    sid = snap["session_id"]
    ep0 = snap["episodes"][0]["episode_index"]

    studio_settings.update_settings({
        "vlm_enabled": True,
        "vlm_base_url": "http://127.0.0.1:11434/v1",
        "vlm_model": "mock-vl-3x3",
        "vlm_api_key": "sk-test-3x3-key",
    })
    seen_prompts: list[str] = []

    def _fake_post(url: str, *, headers=None, json=None, timeout=None, allow_redirects=True, stream=False):
        content = json["messages"][-1]["content"]
        txt = content[0]["text"] if isinstance(content, list) else str(content)
        seen_prompts.append(txt)
        if "total frame range" in txt:
            reply = '{"segments": [{"start": 0, "end": 40, "task": "approach"}, {"start": 41, "end": 120, "task": "place"}]}'
        else:
            reply = '{"verdict": "success", "confidence": 0.91, "reason_zh": "完成抓放", "reason_en": "Completed pick-place"}'
        raw_body = __import__("json").dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")

        class _FakeResp:
            status_code = 200
            headers = {"Content-Length": str(len(raw_body))}
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def raise_for_status(self): return None
            def iter_content(self, chunk_size=16384): yield raw_body
        return _FakeResp()

    monkeypatch.setattr(vlm_engine.requests, "post", _fake_post)

    r_tri = client.post(f"/api/studio/sessions/{sid}/vlm/triage", json={"episode_index": ep0})
    assert r_tri.status_code == 200
    tri = r_tri.json()
    assert tri["mode"] == "vlm"
    assert len(tri["sampled_frames"]) == 9
    assert tri["sampled_frames"] == sorted(set(tri["sampled_frames"]))

    r_seg = client.post(f"/api/studio/sessions/{sid}/vlm/auto-segment", json={"episode_index": ep0})
    assert r_seg.status_code == 200
    assert r_seg.json()["mode"] == "vlm"
    assert len(r_seg.json()["sampled_frames"]) == 9
    assert any("3x3 chronological keyframes" in p for p in seen_prompts)


def test_short_clips_duplicate_clean_indices_and_1x3_triage(monkeypatch: pytest.MonkeyPatch):
    from robodata.studio.router_vlm import _replace_flagged_slots_qa

    # Short-clip edge cases (n=1..9 with k=3, 4, 9) must never crash
    for k in (3, 4, 9):
        for n in range(1, 10):
            st = np.linspace(0.0, 1.0, n)[:, None].repeat(3, axis=1)
            res = vlm_engine.select_motion_inflection_indices(n, k=k, fps=30.0, state=st)
            assert len(res["indices"]) == min(k, n)
            assert res["indices"] == sorted(set(res["indices"]))
            assert all(0 <= i < n for i in res["indices"])

    # Short clip with QA substitution (n=5, k=3, tail frame flagged)
    res_short_qa = vlm_engine.select_motion_inflection_indices(
        5, k=3, fps=30.0, clean_indices=[0, 1, 2, 3], sharpness=np.ones(5) * 50.0
    )
    assert len(res_short_qa["indices"]) == 3
    assert 4 not in res_short_qa["indices"]

    # Duplicate clean_indices with len >= n must still trigger QA swap after deduplication
    n = 60
    st = np.linspace(0.0, 1.0, n)[:, None].repeat(4, axis=1)
    dup_clean = [i for i in range(n - 3)] * 2  # len=114 >= n, but tail 57..59 are flagged
    res_dup = vlm_engine.select_motion_inflection_indices(
        n, k=3, fps=30.0, state=st, clean_indices=dup_clean, sharpness=np.ones(n) * 80.0
    )
    assert len(res_dup["indices"]) == 3
    assert all(i < n - 3 for i in res_dup["indices"])

    # Online _replace_flagged_slots_qa now covers 3-frame (1x3) batches too
    def _gray_jpeg(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGB").save(buf, format="JPEG")
        return buf.getvalue()

    clean_arr = _make_checker_frame(77)
    over_arr = np.full((180, 320), 252.0, dtype=np.float32)
    clean_jpg, over_jpg = _gray_jpeg(clean_arr), _gray_jpeg(over_arr)
    out_frames, out_idx = _replace_flagged_slots_qa(
        lambda _s, _e, _c, _fi: clean_jpg,
        "sid", 0, "cam", [clean_jpg, clean_jpg, over_jpg], [0, 30, 59], 0, 59,
    )
    assert len(out_frames) == 3
    assert 59 not in out_idx

    # End-to-end 1x3 vlm_triage_episode prompt and montage size
    monkeypatch.setenv("ROBODATA_WEB_HOST", "127.0.0.1")
    captured: list[str] = []

    def _fake_post_1x3(url: str, *, headers=None, json=None, timeout=None, allow_redirects=True, stream=False):
        captured.append(json["messages"][-1]["content"][0]["text"])
        body = __import__("json").dumps({
            "choices": [{"message": {"content": '{"verdict": "success", "confidence": 0.9, "reason_zh": "ok", "reason_en": "ok"}'}}]
        }).encode("utf-8")

        class _R:
            status_code = 200
            headers = {"Content-Length": str(len(body))}
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def raise_for_status(self): return None
            def iter_content(self, chunk_size=16384): yield body
        return _R()

    monkeypatch.setattr(vlm_engine.requests, "post", _fake_post_1x3)
    res_tri = vlm_engine.vlm_triage_episode(
        ep_summary={"score": 95, "grade": "good", "issues": []},
        task="pick cup",
        frame_jpegs=[clean_jpg, clean_jpg, clean_jpg],
        frame_indices=[0, 25, 59],
        cfg={"vlm_enabled": True, "vlm_base_url": "http://127.0.0.1:11434/v1", "vlm_model": "mock-vl", "vlm_api_key": "sk-test"},
    )
    assert res_tri["mode"] == "vlm"
    assert any("1x3 chronological keyframes" in txt for txt in captured)

    # Bimanual L->R spatial/arm handoff DP regression
    from robodata.studio.keyframe_sampler import find_bimanual_handoff_dp

    e_l = np.concatenate([np.ones(70), np.zeros(50)])
    e_r = np.concatenate([np.zeros(70), np.ones(50)])
    ho = find_bimanual_handoff_dp(e_l, e_r, fps=30.0)
    assert abs(ho - 70) <= 3
    assert find_bimanual_handoff_dp(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 1


def test_block_qa_moving_viewpoint_white_table_no_fp_and_real_defects_preserved():
    """Moving wrist/ego camera panning from a crisp white table into textured scenes must not FP, yet still catch real blur/occlusion/exposure."""
    h, w = 180, 320
    yy, xx = np.mgrid[0:h, 0:w]
    frames: list[np.ndarray] = []
    for t in range(12):
        rng = np.random.default_rng(700 + t)
        if t == 0:
            # Frame 0: clean bright tabletop on 60% of frame + crisp dark hand/object edge on bottom-right (TAPTIC wrist f=0 pattern)
            img = np.full((h, w), 148.0, dtype=np.float32)
            img[105:, 170:] = (75.0 + 38.0 * (((xx[105:, 170:] // 10 + yy[105:, 170:] // 10) % 2) * 2 - 1)).astype(np.float32)
        else:
            # Moving wrist pans across shifting bright/dark bands + dense texture -> high per-tile temporal MAD
            phase_x = int(t * 26)
            phase_y = int(t * 17)
            macro = 55.0 * np.sin((xx + phase_x) / 48.0) * np.cos((yy + phase_y) / 36.0)
            tex = 36.0 * ((((xx + phase_x) // 10 + (yy + phase_y) // 10) % 2) * 2 - 1)
            img = np.clip(108.0 + macro + tex + rng.normal(0.0, 2.0, (h, w)), 0.0, 255.0).astype(np.float32)
        frames.append(img)

    # 1. Clean moving wrist sequence -> ZERO false positives in Block-QA and evaluate_visual_sequence
    bqa_clean = evaluate_block_qa_gate(frames, fps=30.0, check_freeze=False)
    assert bqa_clean["has_defect"] is False
    assert bqa_clean["dominant_defect"] == "clean"
    vis_clean = evaluate_visual_sequence([(i * 15, g) for i, g in enumerate(frames)], camera_name="wrist", fps=30.0)
    assert vis_clean["issues"] == []

    # 2. Real severe motion blur on 3 frames of the moving wrist camera -> MUST still catch visual_blur
    blurred = [g.copy() for g in frames]
    for t in (4, 5, 6):
        arr = blurred[t]
        for _ in range(8):
            p = np.pad(arr, 2, mode="edge")
            arr = (
                p[:-4, :-4] + p[:-4, 2:-2] + p[:-4, 4:]
                + p[2:-2, :-4] + p[2:-2, 2:-2] + p[2:-2, 4:]
                + p[4:, :-4] + p[4:, 2:-2] + p[4:, 4:]
            ) / 9.0
        blurred[t] = arr.astype(np.float32)
    bqa_blur = evaluate_block_qa_gate(blurred, fps=30.0, check_freeze=False)
    assert bqa_blur["has_defect"] is True
    assert "motion_blur" in bqa_blur["defect_types"]
    vis_blur = evaluate_visual_sequence([(i * 15, g) for i, g in enumerate(blurred)], camera_name="wrist", fps=30.0)
    assert any(it["rule"] == "visual_blur" for it in vis_blur["issues"])

    # 3. Real near-lens occlusion (flat defocused hand covering lens) on moving wrist camera -> MUST still catch
    occluded = [g.copy() for g in frames]
    for t in (5, 6):
        occluded[t] = (145.0 + 0.01 * xx + 0.01 * yy).astype(np.float32)
    bqa_occ = evaluate_block_qa_gate(occluded, fps=30.0, check_freeze=False)
    assert bqa_occ["has_defect"] is True
    assert "near_lens_occlusion" in bqa_occ["defect_types"]
    vis_occ = evaluate_visual_sequence([(i * 15, g) for i, g in enumerate(occluded)], camera_name="wrist", fps=30.0)
    assert any(it["rule"] == "visual_occlusion_or_flash" for it in vis_occ["issues"])

    # 4. Real exposure drift on moving wrist camera -> MUST still catch
    exposed = [g.copy() for g in frames]
    for t in (7, 8, 9):
        exposed[t] = np.clip(exposed[t] + 100.0, 0.0, 255.0).astype(np.float32)
    bqa_exp = evaluate_block_qa_gate(exposed, fps=30.0, check_freeze=False)
    assert bqa_exp["has_defect"] is True
    assert "exposure_drift" in bqa_exp["defect_types"]

    # 5. Moderate close-up energy dip over smooth ceramic/table (~38% energy retention, crisp edges) -> ZERO FP!
    closeup = [g.copy() for g in frames]
    for t in (3, 4):
        # Smooth bright object covering ~62% of wrist view while keeping real edges in bottom strip
        c_img = np.full((h, w), 115.0, dtype=np.float32)
        c_img[112:, :] = frames[t][112:, :]
        closeup[t] = c_img
    bqa_cu = evaluate_block_qa_gate(closeup, fps=30.0, check_freeze=False)
    assert "motion_blur" not in bqa_cu["defect_types"]


def test_block_qa_ae_ramp_occlusion_and_moving_1d_motion_blur():
    """Stationary AE ramps must not spoof moving_view; moving cameras must still catch 1D directional motion blur."""
    rng = np.random.default_rng(42)
    h, w = 160, 200
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # 1. Stationary camera with +-18 luma AE ramp + 44% partial near-lens occlusion -> MUST catch occlusion
    base = np.clip(
        120.0 + 40.0 * np.sin(xx * 0.18) * np.cos(yy * 0.15) + 35.0 * np.sin((xx - yy) * 0.25),
        20.0,
        235.0,
    ).astype(np.float32)
    ae_frames = [np.clip(base + (-18.0 + 36.0 * t / 15.0), 0.0, 255.0).astype(np.float32) for t in range(16)]
    for t in (7, 8, 9):
        ae_frames[t][: int(h * 0.66), : int(w * 0.66)] = 45.0
    r_ae = evaluate_block_qa_gate(ae_frames, fps=30.0, check_freeze=False)
    assert r_ae["has_defect"] is True
    assert "near_lens_occlusion" in r_ae["defect_types"]

    # 2. Moving camera with 13px horizontal 1D motion blur -> MUST catch motion_blur
    mov_frames = [
        np.clip(
            120.0
            + 40.0 * np.sin((xx + t * 9.0) * 0.18) * np.cos((yy + t * 5.0) * 0.15)
            + 35.0 * np.sin((xx - yy + t * 9.0) * 0.25)
            + rng.normal(0.0, 2.0, (h, w)),
            0.0,
            255.0,
        ).astype(np.float32)
        for t in range(16)
    ]
    k13 = np.ones(13, dtype=np.float32) / 13.0
    for t in (5, 6, 7):
        mov_frames[t] = np.apply_along_axis(
            lambda row: np.convolve(np.pad(row, 6, mode="edge"), k13, mode="valid"), 1, mov_frames[t]
        )
    r_1d = evaluate_block_qa_gate(mov_frames, fps=30.0, check_freeze=False)
    assert r_1d["has_defect"] is True
    assert "motion_blur" in r_1d["defect_types"]
