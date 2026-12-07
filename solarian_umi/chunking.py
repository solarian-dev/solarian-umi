"""How a new UMI chunk meets the one the arm is executing.

A chunk is ``(n, 7 * arms)`` world poses, ``[x y z rx ry rz width]`` per arm
in the policy's units (metres, rotation vector, gripper width in metres), at
synced timestamps ``dt_exec`` apart. These functions are shared by
:class:`~solarian_umi.skill.UMISkill`, which runs them live, and
``solarian umi-replay-chunks``, which runs them on recorded inferences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from solarian_umi.umi.real_world.real_inference_util import get_real_umi_raw_action

def _arms(chunk: np.ndarray) -> int:
    return chunk.shape[-1] // 7


def resample(ts_src: np.ndarray, chunk: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """*chunk*, timed by *ts_src*, at the times *ts*, held at its ends.

    Position and width are linear between waypoints and rotation is slerped,
    which is how the arm module interpolates them.
    """
    ts = np.asarray(ts, dtype=np.float64)
    out = np.empty((len(ts), chunk.shape[-1]))
    if len(ts_src) == 1:
        out[:] = chunk[0]
        return out
    clamped = np.clip(ts, ts_src[0], ts_src[-1])
    for arm in range(_arms(chunk)):
        base = arm * 7
        for k in (0, 1, 2, 6):
            out[:, base + k] = np.interp(clamped, ts_src, chunk[:, base + k])
        rot = Slerp(ts_src, Rotation.from_rotvec(chunk[:, base + 3 : base + 6]))
        out[:, base + 3 : base + 6] = rot(clamped).as_rotvec()
    return out


#: Half the interval a schedule's velocity is read over, in seconds: half a
#: waypoint gap at UMI's 10 Hz.
_VELOCITY_H = 0.05


def _velocity(ts: np.ndarray, chunk: np.ndarray, t: float) -> np.ndarray:
    """``(arms, 3)`` position velocity in m/s of *chunk*, timed by *ts*, around *t*; zero past its ends."""
    lo, hi = max(t - _VELOCITY_H, float(ts[0])), min(t + _VELOCITY_H, float(ts[-1]))
    if hi <= lo:
        return np.zeros((_arms(chunk), 3))
    behind, ahead = resample(ts, chunk, [lo, hi])
    return ((ahead - behind) / (hi - lo)).reshape(-1, 7)[:, :3]


def hand_over(
    sent_ts: np.ndarray, sent: np.ndarray, ts: np.ndarray, chunk: np.ndarray, t0: float, span: float
) -> tuple[np.ndarray, int]:
    """*chunk* at *ts*, shifted to leave *t0* with the pose and velocity of the schedule already sent.

    *t0* is the first waypoint the arm will take from the new chunk. Where the
    two disagree there, the arm carries on from the old schedule's pose and
    speed and eases onto the new chunk over *span* seconds, rather than
    taking the whole difference in the first gap between waypoints. The
    shift fades along a minimum-jerk curve, so it adds no velocity step
    where it ends either.

    Unlike a cross-fade it needs no overlap: the old schedule usually ends a
    waypoint or two after a new chunk takes over, and a fade squeezed into
    that is sharper than none. Rotation is matched in pose, not in turning
    rate; the gripper width is the new chunk's throughout.
    Returns the shifted chunk and how many of its waypoints the shift moved.
    """
    ts = np.asarray(ts, dtype=np.float64)
    u = np.clip((ts - t0) / span, 0.0, 1.0)
    fade = 1.0 - u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
    touched = (ts >= t0) & (fade > 0.0)
    if not touched.any():
        return chunk, 0
    old, new = resample(sent_ts, sent, [t0])[0], resample(ts, chunk, [t0])[0]
    dv = _velocity(sent_ts, sent, t0) - _velocity(ts, chunk, t0)
    w, after = fade[touched][:, None], (ts[touched] - t0)[:, None]
    out = chunk.copy()
    for arm in range(_arms(chunk)):
        p, r = slice(arm * 7, arm * 7 + 3), slice(arm * 7 + 3, arm * 7 + 6)
        out[touched, p] += w * (old[p] - new[p] + after * dv[arm])
        turn = (Rotation.from_rotvec(old[r]) * Rotation.from_rotvec(new[r]).inv()).as_rotvec()
        out[touched, r] = (Rotation.from_rotvec(w * turn) * Rotation.from_rotvec(chunk[touched, r])).as_rotvec()
    return out, int(touched.sum())


@dataclass
class Prefix:
    """The schedule already sent, as ``predict``'s ``prev_action`` for the next chunk."""

    #: ``(horizon, 10 * arms)`` in the model's raw action representation.
    raw: np.ndarray
    #: Leading indices due before the chunk can reach the arm.
    delay: int
    #: Indices the sent schedule covers; past them there is nothing to agree with.
    overlap: int


def prefix(
    sent_ts: np.ndarray,
    sent: np.ndarray,
    env_obs: dict,
    horizon: int,
    dt_exec: float,
    arrival: float,
    action_latency: float,
    action_pose_repr: str,
) -> Prefix | None:
    """The sent schedule at the times of the chunk this observation will produce.

    Index ``i`` of that chunk is due at the observation's timestamp plus
    ``i * dt_exec``. The ones whose deadline, less the arm's
    ``action_latency``, falls before *arrival* (when the chunk is expected
    back) are executed from the old schedule whatever the policy says: that is
    the delay. ``None`` before anything was sent, or once the schedule ended.
    """
    if not len(sent_ts):
        return None
    ts = float(env_obs["timestamp"][-1]) + np.arange(horizon) * dt_exec
    overlap = int(np.sum(ts <= sent_ts[-1]))
    if overlap == 0:
        return None
    delay = int(np.sum(ts - action_latency <= arrival))
    raw = get_real_umi_raw_action(resample(sent_ts, sent, ts), env_obs, action_pose_repr)
    return Prefix(raw=raw.astype(np.float32), delay=min(delay, overlap), overlap=overlap)


def remember(
    sent_ts: np.ndarray, sent: np.ndarray, ts: np.ndarray, chunk: np.ndarray, keep_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """The schedule after *chunk* replaced it from ``ts[0]`` on, without what ended *keep_s* before that."""
    if not len(ts):
        return sent_ts, sent
    keep = (sent_ts < ts[0]) & (sent_ts >= ts[0] - keep_s)
    return np.concatenate([sent_ts[keep], ts]), np.concatenate([sent[keep], chunk])
