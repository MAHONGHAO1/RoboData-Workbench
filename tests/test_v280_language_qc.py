"""Unit tests for PR-4 language instruction QC and optional VLM task-video semantic conflict check."""

from __future__ import annotations

import io
import json
import time
from typing import Any

import numpy as np
from PIL import Image
import pytest

from robodata.studio import vlm_engine
from robodata.studio.language_qc import (
    analyze_dataset_language_quality,
    build_vlm_semantic_conflict_prompt,
    check_episode_task_quality,
    normalize_task_key,
    vlm_check_task_conflict,
)


def _make_jpeg(color: tuple[int, int, int], size: tuple[int, int] = (96, 72)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


class _FakeFrameProvider:
    def __init__(self, n_frames: int = 30) -> None:
        self.frame_count = n_frames
        self.requested: list[int] = []

    def get_jpeg(self, frame_index: int) -> bytes:
        self.requested.append(int(frame_index))
        shade = min(255, 40 + (int(frame_index) * 6) % 180)
        return _make_jpeg((shade, 110, 180))


def test_normalize_task_key_english_and_chinese():
    assert normalize_task_key("Pick up the red block.") == "pick up red block"
    assert normalize_task_key("pick up a red block!") == "pick up red block"
    assert normalize_task_key("pick up an apple") == "pick up apple"
    assert normalize_task_key("Pick-up_apple") == "pick up apple"
    assert normalize_task_key("  把 红方块，放到 盒子里！ ") == "把红方块放到盒子里"
    assert normalize_task_key("把红方块放到盒子里") == "把红方块放到盒子里"
    assert normalize_task_key("PushT") == "pusht"
    assert normalize_task_key("   ") == ""


@pytest.mark.parametrize(
    "bad_task",
    [
        None,
        "",
        "   ",
        "...",
        "0",
        "12345",
        42,
        "Robot Demonstration",
        "robot_demonstration",
        "default",
        "DEFAULT",
        "task",
        "untitled",
        "demo",
        "unknown",
        "none",
        "null",
        "test",
        "n/a",
        "N/A",
        "无",
        "未命名",
        "(未命名任务)",
        "默认任务",
    ],
)
def test_check_episode_task_quality_flags_missing_and_placeholders(bad_task: Any):
    issue = check_episode_task_quality(bad_task)
    assert issue is not None
    assert issue["rule"] == "task_missing_or_placeholder"
    assert issue["severity"] == "warning"
    assert issue["label"]
    assert issue["message"]
    assert issue["message_zh"] and issue["message_en"]


@pytest.mark.parametrize(
    "real_task",
    [
        "PushT",
        "Transfer cube",
        "aloha_sim_transfer_cube_human",
        "Pick up the red block",
        "SO-101 pick orange cube and place in tray",
        "TAPTIC tactile peg insertion",
        "test tube transfer",
        "把红方块放进蓝盒子里",
    ],
)
def test_check_episode_task_quality_zero_fp_on_real_tasks(real_task: str):
    assert check_episode_task_quality(real_task) is None


@pytest.mark.parametrize(
    "dataset_task",
    [
        "PushT",
        "Transfer cube",
        "Pick orange cube and place in tray",
        "TAPTIC tactile insertion",
    ],
)
def test_single_task_datasets_zero_fp_guarantee(dataset_task: str):
    episodes = [{"episode_index": i, "task": dataset_task} for i in range(40)]
    res = analyze_dataset_language_quality(episodes)
    assert res["unique_task_count"] == 1
    assert res["missing_or_placeholder_episodes"] == []
    assert res["phrasing_clusters"] == []
    assert res["suggested_overrides"] == {}
    assert res["imbalance_info"] is None
    assert res["task_counts"] == {dataset_task: 40}
    assert res["issues"] == []


def test_single_task_with_missing_episodes_still_suppresses_multitask_checks():
    episodes = [
        {"episode_index": 0, "task": "PushT"},
        {"episode_index": 1, "task": "PushT"},
        {"episode_index": 2, "task": ""},
        {"episode_index": 3, "task": "Robot Demonstration"},
    ]
    res = analyze_dataset_language_quality(episodes)
    assert res["unique_task_count"] == 1
    assert res["missing_or_placeholder_episodes"] == [2, 3]
    assert res["phrasing_clusters"] == []
    assert res["suggested_overrides"] == {}
    assert res["imbalance_info"] is None
    assert [i["rule"] for i in res["issues"]] == ["task_missing_or_placeholder"]

    # Applying task_overrides resolves the warnings cleanly
    fixed = analyze_dataset_language_quality(episodes, task_overrides={"2": "PushT", "3": "PushT"})
    assert fixed["missing_or_placeholder_episodes"] == []
    assert fixed["issues"] == []


def test_multitask_phrasing_clustering_english_and_chinese_and_suggested_overrides():
    episodes = [
        # English phrasing variants (most frequent = "Pick up the red block", count=3)
        {"episode_index": 0, "task": "Pick up the red block"},
        {"episode_index": 1, "task": "Pick up the red block"},
        {"episode_index": 2, "task": "Pick up the red block"},
        {"episode_index": 3, "task": "pick up a red block!"},
        {"episode_index": 4, "task": "pick up red block."},
        # Chinese spacing/punctuation variants (tie count=2 -> longer wins deterministically)
        {"episode_index": 5, "task": "把红方块放到盒子里"},
        {"episode_index": 6, "task": "把红方块放到盒子里"},
        {"episode_index": 7, "task": "把 红方块，放到 盒子里！"},
        {"episode_index": 8, "task": "把 红方块，放到 盒子里！"},
        # Unrelated distinct task
        {"episode_index": 9, "task": "Open the top drawer"},
    ]
    res = analyze_dataset_language_quality(episodes)
    assert res["unique_task_count"] == 6
    assert len(res["phrasing_clusters"]) == 2
    assert any(i["rule"] == "task_phrasing_inconsistent" and i["severity"] == "warning" for i in res["issues"])

    by_key = {c["normalized_key"]: c for c in res["phrasing_clusters"]}
    assert by_key["pick up red block"]["canonical_task"] == "Pick up the red block"
    assert by_key["pick up red block"]["affected_episodes"] == [3, 4]

    # Tie on frequency (2 vs 2): longer string wins deterministically
    assert by_key["把红方块放到盒子里"]["canonical_task"] == "把 红方块，放到 盒子里！"
    assert by_key["把红方块放到盒子里"]["affected_episodes"] == [5, 6]

    # Only non-canonical episodes appear in suggested_overrides
    assert res["suggested_overrides"] == {
        "3": "Pick up the red block",
        "4": "Pick up the red block",
        "5": "把 红方块，放到 盒子里！",
        "6": "把 红方块，放到 盒子里！",
    }

    # Applying suggested_overrides clears phrasing warnings completely
    after = analyze_dataset_language_quality(episodes, task_overrides=res["suggested_overrides"])
    assert after["phrasing_clusters"] == []
    assert after["suggested_overrides"] == {}
    assert not any(i["rule"] == "task_phrasing_inconsistent" for i in after["issues"])


def test_multitask_imbalance_info_vs_balanced_and_small_datasets():
    # Severe imbalance: 20 vs 1 (total 21 >= 20, min_count == 1) -> info issue
    skewed = [{"episode_index": i, "task": "Pick red cube"} for i in range(20)] + [
        {"episode_index": 20, "task": "Open top drawer"}
    ]
    res_skewed = analyze_dataset_language_quality(skewed)
    assert res_skewed["imbalance_info"] is not None
    assert res_skewed["imbalance_info"]["severity"] == "info"
    assert res_skewed["imbalance_info"]["min_count"] == 1
    assert res_skewed["imbalance_info"]["ratio"] == 20.0
    imb_issues = [i for i in res_skewed["issues"] if i["rule"] == "task_distribution_imbalance"]
    assert len(imb_issues) == 1
    assert imb_issues[0]["severity"] == "info"

    # Ratio >= 10x with min_count > 1: 30 vs 3 (ratio 10.0) -> info issue
    ratio_skewed = [{"episode_index": i, "task": "Stack green block"} for i in range(30)] + [
        {"episode_index": 30 + i, "task": "Close microwave"} for i in range(3)
    ]
    res_ratio = analyze_dataset_language_quality(ratio_skewed)
    assert res_ratio["imbalance_info"] is not None
    assert res_ratio["imbalance_info"]["ratio"] == 10.0

    # Balanced multi-task (12 vs 10, ratio 1.2) -> no imbalance alert
    balanced = [{"episode_index": i, "task": "Pick red cube"} for i in range(12)] + [
        {"episode_index": 12 + i, "task": "Open top drawer"} for i in range(10)
    ]
    res_bal = analyze_dataset_language_quality(balanced)
    assert res_bal["imbalance_info"] is None
    assert res_bal["issues"] == []

    # Small multi-task (<20 total valid episodes) -> no imbalance alert
    small = [{"episode_index": i, "task": "Pick red cube"} for i in range(18)] + [
        {"episode_index": 18, "task": "Open top drawer"}
    ]
    res_small = analyze_dataset_language_quality(small)
    assert res_small["imbalance_info"] is None

    # Empty episode list -> clean zero output
    empty = analyze_dataset_language_quality([])
    assert empty["unique_task_count"] == 0
    assert empty["phrasing_clusters"] == []
    assert empty["suggested_overrides"] == {}
    assert empty["imbalance_info"] is None
    assert empty["issues"] == []

    # Single semantic task with 1 phrasing typo (25 vs 1) -> phrasing warning only, no fake imbalance
    typo_only = [{"episode_index": i, "task": "Pick up the red block"} for i in range(25)] + [
        {"episode_index": 25, "task": "pick up red block."}
    ]
    res_typo = analyze_dataset_language_quality(typo_only)
    assert len(res_typo["phrasing_clusters"]) == 1
    assert res_typo["suggested_overrides"] == {"25": "Pick up the red block"}
    assert res_typo["imbalance_info"] is None


def test_offline_language_qc_latency_5000_episodes():
    tasks = [
        "Pick up the red block",
        "pick up a red block",
        "Open the top drawer",
        "Put the bowl on the plate",
        "Close the microwave door",
    ]
    episodes = [{"episode_index": i, "task": tasks[i % len(tasks)]} for i in range(5000)]
    t0 = time.perf_counter()
    res = analyze_dataset_language_quality(episodes)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res["unique_task_count"] == 5
    assert len(res["phrasing_clusters"]) == 1
    assert len(res["suggested_overrides"]) == 1000
    assert elapsed_ms < 200.0  # comfortably sub-20ms in practice; generous CI headroom


def test_vlm_check_task_conflict_offline_graceful_skip():
    res = vlm_check_task_conflict(
        {"fps": 20.0, "cameras": ["cam_high"]},
        {"episode_index": 0, "row_count": 30},
        {},
        task="Pick up the red block",
        vlm_cfg={"vlm_enabled": False, "vlm_base_url": "", "vlm_model": ""},
    )
    assert res == {
        "available": False,
        "conflict": False,
        "confidence": 0.0,
        "observed_action": "",
        "reason": "VLM 未配置，已跳过图文语义冲突检查",
        "mode": "offline_skipped",
    }

    # Enabled VLM with zero cameras / frames degrades gracefully without raising
    no_cam = vlm_check_task_conflict(
        {"fps": 20.0, "cameras": []},
        {"episode_index": 0, "row_count": 30},
        {},
        task="Pick up the red block",
        vlm_cfg={"vlm_enabled": True, "vlm_base_url": "http://127.0.0.1:11434/v1", "vlm_model": "mock-vl"},
    )
    assert no_cam["available"] is False
    assert no_cam["conflict"] is False
    assert no_cam["mode"] == "no_frames_skipped"


def test_vlm_check_task_conflict_mocked_openai_response(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ROBODATA_WEB_HOST", "127.0.0.1")
    provider = _FakeFrameProvider(n_frames=36)
    state = np.linspace(0.0, 1.0, 36, dtype=np.float32)[:, None].repeat(6, axis=1)
    seen_payloads: list[dict[str, Any]] = []

    def _fake_post(url: str, *, headers=None, json=None, timeout=None, allow_redirects=True, stream=False):
        seen_payloads.append(json)
        reply = (
            "<think>Checking 1x3 frames...</think>\n```json\n"
            '{"conflict": true, "confidence": 0.93, '
            '"observed_action": "robot opens the bottom drawer instead of picking a red block", '
            '"reason": "画面中机械臂在拉抽屉，与抓取红方块指令冲突"}\n```'
        )
        raw_body = __import__("json").dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")

        class _FakeResp:
            status_code = 200
            headers = {"Content-Length": str(len(raw_body))}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def raise_for_status(self):
                return None

            def iter_content(self, chunk_size=16384):
                yield raw_body

        return _FakeResp()

    monkeypatch.setattr(vlm_engine.requests, "post", _fake_post)

    prompt = build_vlm_semantic_conflict_prompt("Pick up the red block")
    assert "Pick up the red block" in prompt
    assert '"conflict"' in prompt

    res = vlm_check_task_conflict(
        {"fps": 20.0, "cameras": ["observation.images.cam_high"], "media_kind": "frames"},
        {"episode_index": 2, "row_count": 36, "metrics": {"visual_blur_frames": [18]}},
        {"state": state, "action": state, "frame_providers": {"observation.images.cam_high": provider}},
        task="Pick up the red block",
        vlm_cfg={
            "vlm_enabled": True,
            "vlm_base_url": "http://127.0.0.1:11434/v1",
            "vlm_model": "mock-vl-conflict",
            "vlm_api_key": "sk-test-conflict-key",
        },
    )
    assert res["available"] is True
    assert res["conflict"] is True
    assert res["confidence"] == 0.93
    assert "drawer" in res["observed_action"]
    assert "冲突" in res["reason"]
    assert res["mode"] == "vlm"
    assert len(res["sampled_frames"]) == 3
    assert 18 not in res["sampled_frames"]
    assert len(provider.requested) == 3
    assert len(seen_payloads) == 1

    # Verify the sent image is a valid 1x3 JPEG montage (960x240)
    user_parts = seen_payloads[0]["messages"][-1]["content"]
    img_url = user_parts[1]["image_url"]["url"]
    assert img_url.startswith("data:image/jpeg;base64,")
    raw_img = __import__("base64").b64decode(img_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw_img)) as im:
        assert im.size == (960, 240)
