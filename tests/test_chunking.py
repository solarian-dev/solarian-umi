"""How a new chunk meets the schedule already sent: cross-fade, prefix for RTC, the raw round trip."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from solarian.core.clock_sync import LatencyEma
from solarian_umi import chunking
from solarian_umi.skill import UMISkill
from solarian_umi.umi.real_world.real_inference_util import get_real_umi_action, get_real_umi_raw_action

DT = 0.1


def _env(pose=(0.3, -0.05, 0.12, 3.0, 0.1, 0.2), t=10.0) -> dict:
    return {
        "robot0_eef_pos": np.array([pose[:3]]),
        "robot0_eef_rot_axis_angle": np.array([pose[3:]]),
        "timestamp": np.array([t]),
    }


def _chunk(n: int, x0: float = 0.3, width: float = 0.05) -> np.ndarray:
    """``n`` waypoints moving +x 1 cm a step, turning slowly about z, gripper at *width*."""
    k = np.arange(n)
    rot = (Rotation.from_rotvec(np.c_[np.zeros(n), np.zeros(n), 0.02 * k]) * Rotation.from_rotvec([3.0, 0.1, 0.2]))
    return np.c_[x0 + 0.01 * k, np.full(n, -0.05), np.full(n, 0.12), rot.as_rotvec(), np.full(n, width)]


@pytest.mark.parametrize("repr_", ["relative", "abs"])
def test_raw_actions_round_trip_through_world_poses(repr_):
    env = _env()
    world = _chunk(16)
    raw = get_real_umi_raw_action(world, env, repr_)
    assert raw.shape == (16, 10)
    np.testing.assert_allclose(get_real_umi_action(raw, env, repr_), world, atol=1e-9)


def test_resample_hits_the_waypoints_and_holds_past_the_ends():
    ts = 10.0 + DT * np.arange(5)
    chunk = _chunk(5)
    np.testing.assert_allclose(chunking.resample(ts, chunk, ts), chunk, atol=1e-12)
    mid = chunking.resample(ts, chunk, [10.05])[0]
    assert mid[0] == pytest.approx(0.305)
    np.testing.assert_allclose(chunking.resample(ts, chunk, [9.0, 11.0]), chunk[[0, -1]], atol=1e-12)


def test_hand_over_leaves_t0_on_the_old_schedule_and_ends_on_the_new_chunk():
    sent_ts = 10.0 + DT * np.arange(16)
    sent = _chunk(16)
    ts = 10.6 + DT * np.arange(16)
    new = _chunk(16, x0=0.4)
    new[:, 0] = 0.4 + 0.005 * np.arange(16)
    new[:, 1] += 0.02
    t0 = float(ts[1])
    shifted, n = chunking.hand_over(sent_ts, sent, ts, new, t0=t0, span=0.5)

    assert n == 5
    np.testing.assert_array_equal(shifted[0], new[0], err_msg="before t0 the arm never takes it")
    np.testing.assert_allclose(shifted[1], chunking.resample(sent_ts, sent, [t0])[0][:6].tolist() + [new[1, 6]],
                               atol=1e-12, err_msg="the old pose at t0, the new width")
    np.testing.assert_array_equal(shifted[6:], new[6:])


def test_hand_over_leaves_t0_at_the_old_schedules_speed():
    sent_ts = 10.0 + DT * np.arange(16)
    sent = _chunk(16)
    ts = 10.6 + DT * np.arange(16)
    t0 = float(ts[1])
    new = _chunk(16)
    new[:, 0] = chunking.resample(sent_ts, sent, [t0])[0, 0] + 0.05 * (ts - t0)
    shifted, _ = chunking.hand_over(sent_ts, sent, ts, new, t0=t0, span=0.5)
    speed = (shifted[2, 0] - shifted[1, 0]) / DT
    assert speed == pytest.approx(0.1, rel=0.05), "the old schedule's 0.1 m/s, not the new chunk's 0.05"


def test_hand_over_needs_no_overlap_with_the_old_schedule():
    sent_ts = 10.0 + DT * np.arange(4)
    ts = 10.5 + DT * np.arange(8)
    new = _chunk(8, x0=0.5)
    shifted, n = chunking.hand_over(sent_ts, _chunk(4), ts, new, t0=10.5, span=0.3)
    assert n == 3
    assert shifted[0, 0] == pytest.approx(0.33), "starts where the old schedule left the arm"
    np.testing.assert_allclose(shifted[3:], new[3:], atol=1e-12)


def test_prefix_is_the_sent_schedule_at_the_new_chunks_indices():
    sent_ts = 10.0 + DT * np.arange(16)
    sent = _chunk(16)
    env = _env(pose=sent[4, :6], t=10.4)
    prev = chunking.prefix(sent_ts, sent, env, horizon=16, dt_exec=DT, arrival=10.75,
                           action_latency=0.05, action_pose_repr="relative")

    assert prev.overlap == 12, "10.4 .. 11.5 lie inside the schedule"
    assert prev.delay == 5, "10.4 .. 10.8 are due, less the latency, before the chunk is back"
    world = get_real_umi_action(prev.raw.astype(np.float64), env, "relative")
    np.testing.assert_allclose(world[:12], sent[4:16], atol=1e-6)


def test_no_prefix_before_anything_was_sent():
    empty = (np.empty(0), np.empty((0, 7)))
    assert chunking.prefix(*empty, _env(), 16, DT, 10.0, 0.0, "relative") is None


def test_remember_replaces_the_schedule_from_the_new_chunks_first_waypoint():
    sent_ts, sent = 10.0 + DT * np.arange(16), _chunk(16)
    ts, chunk = 10.95 + DT * np.arange(5), _chunk(5, x0=1.0)
    kept_ts, kept = chunking.remember(sent_ts, sent, ts, chunk, keep_s=0.5)
    np.testing.assert_allclose(kept_ts, np.r_[10.5, 10.6, 10.7, 10.8, 10.9, ts])
    np.testing.assert_array_equal(kept[-5:], chunk)


def _skill(rtc="off", candidates=1, noise="fresh") -> UMISkill:
    skill = UMISkill.__new__(UMISkill)
    skill.rtc, skill.candidates, skill.noise = rtc, candidates, noise
    skill.rtc_beta = None
    skill.num_inference_steps = None
    skill.action_horizon = 16
    skill.policy_dt, skill.execution_speed_scale = DT, 1.0
    skill.arm_action_latency = 0.05
    skill.action_pose_repr = "relative"
    skill._predict_ms = LatencyEma().update(180.0)
    skill._sent_ts = 10.0 + DT * np.arange(16)
    skill._sent = _chunk(16)
    return skill


def test_the_baseline_sends_the_observation_alone():
    kwargs, prev = _skill()._predict_kwargs(_env(t=10.4))
    assert kwargs == {} and prev is None


def test_episode_noise_needs_no_prefix():
    kwargs, prev = _skill(noise="episode")._predict_kwargs(_env(t=10.4))
    assert kwargs == {"noise": "episode"} and prev is None


@pytest.mark.parametrize("rtc,candidates", [("soft", 1), ("off", 8), ("hard", 4)])
def test_rtc_and_candidates_carry_the_sent_schedule(rtc, candidates, monkeypatch):
    monkeypatch.setattr("solarian_umi.skill.synced_time", lambda: 10.5)
    kwargs, prev = _skill(rtc=rtc, candidates=candidates)._predict_kwargs(_env(t=10.4))
    assert kwargs["prev_action"].shape == (16, 10)
    assert (kwargs["masking"], kwargs["candidates"]) == (rtc, candidates)
    assert kwargs["prefix_horizon"] == prev.overlap == 12
    assert kwargs["inference_delay"] == prev.delay == 4, "due by 10.5 + 0.18 s, less 0.05 s latency"
