"""umi-replay-chunks: each setting replayed in order, chunks asked to agree with the schedule before them."""

import numpy as np
import pytest

from solarian_umi.commands.replay_chunks import Inference, parse_mode, replay, table
from solarian_umi.umi.real_world.real_inference_util import get_real_umi_raw_action

HORIZON, DT = 16, 0.1


class _Server:
    """Plans a straight line in x from where the arm is, off by a random sideways
    offset per chunk; asked for agreement, it returns exactly the chunk it was given."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.calls = []
        self.last_timing = {"server_ms": 120.0}

    def reset(self):
        self.rng = np.random.default_rng(0)

    def predict_full(self, obs, **kwargs):
        self.calls.append(kwargs)
        if "prev_action" in kwargs:
            raw = np.asarray(kwargs["prev_action"], dtype=np.float64)
            return {"raw_action": raw, "info": {"rtc_frozen_residual": 0.0}}
        env = obs["_env"]
        x = env["robot0_eef_pos"][-1][0] + 0.01 * np.arange(HORIZON)
        world = np.c_[x, np.full(HORIZON, self.rng.normal(0.0, 0.02)), np.full(HORIZON, 0.1),
                      np.tile([3.0, 0.0, 0.0], (HORIZON, 1)), np.full(HORIZON, 0.05)]
        return {"raw_action": get_real_umi_raw_action(world, env, "relative"), "info": None}


def _inferences(n: int = 8) -> list[Inference]:
    out = []
    for k in range(n):
        t_obs = 10.0 + k * 1.2
        env = {
            "timestamp": np.array([t_obs]),
            "robot0_eef_pos": np.array([[0.3 + 0.12 * k, 0.0, 0.1]]),
            "robot0_eef_rot_axis_angle": np.array([[3.0, 0.0, 0.0]]),
        }
        out.append(Inference(obs={"_env": env}, env_obs=env, t_request=t_obs + 0.4, predict_ms=180.0,
                             dt_exec=DT, action_latency=0.05, action_pose_repr="relative", arms=1))
    return out


def test_modes_parse_into_predict_options():
    assert parse_mode("baseline") == {}
    assert parse_mode("rtc=soft,candidates=4") == {"rtc": "soft", "candidates": 4}
    with pytest.raises(SystemExit):
        parse_mode("rtc")


def test_the_baseline_sends_no_prefix_and_rtc_sends_one_after_the_first_chunk():
    server = _Server()
    replay(server, _inferences(), {}, HORIZON)
    assert all("prev_action" not in call for call in server.calls)

    server.calls.clear()
    replay(server, _inferences(), {"rtc": "soft"}, HORIZON)
    assert "prev_action" not in server.calls[0]
    assert all(call["masking"] == "soft" for call in server.calls[1:])
    assert all(call["prev_action"].shape == (HORIZON, 10) for call in server.calls[1:])


def test_agreeing_with_the_sent_schedule_closes_the_seam():
    results = {
        "baseline": replay(_Server(), _inferences(), {}, HORIZON),
        "rtc=soft": replay(_Server(), _inferences(), {"rtc": "soft"}, HORIZON),
    }
    assert results["baseline"]["seam_mm_p50"] > 5.0
    assert results["rtc=soft"]["seam_mm_p50"] < 0.5
    lines = table(results)
    assert lines[2].startswith("| baseline |") and "rtc=soft" in lines[3]
