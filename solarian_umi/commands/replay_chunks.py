"""``solarian umi-replay-chunks`` — re-run recorded inferences through a policy server, per smoothing setting."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from solarian.cli import BaseCommand, CommandRegistry

#: What a dump needs beyond the observation for the replay to time each chunk
#: as the run did; written by UMISkill since solarian-umi 0.2.
_TIMING = ("t_request", "predict_ms", "dt_exec", "action_latency", "action_pose_repr")
#: The settings compared when none are named.
DEFAULT_MODES = ("baseline", "noise=episode", "rtc=soft", "candidates=8")


@dataclass
class Inference:
    """One recorded ``predict`` call: what the server was asked, and when."""

    obs: dict
    env_obs: dict
    t_request: float
    predict_ms: float
    dt_exec: float
    action_latency: float
    action_pose_repr: str
    arms: int

    @classmethod
    def load(cls, path: Path) -> "Inference":
        with np.load(path) as z:
            missing = [key for key in _TIMING if key not in z.files]
            if missing:
                raise SystemExit(
                    f"{path} has no {', '.join(missing)}: it was dumped by an older solarian-umi. "
                    "Record the run again with dump_policy_obs set."
                )
            poses = z["eef_poses"]
            env_obs = {"timestamp": np.atleast_1d(z["timestamp"])}
            for i, pose in enumerate(poses):
                env_obs[f"robot{i}_eef_pos"] = pose[None, :3]
                env_obs[f"robot{i}_eef_rot_axis_angle"] = pose[None, 3:]
            return cls(
                obs={key[4:]: z[key] for key in z.files if key.startswith("obs.")},
                env_obs=env_obs,
                t_request=float(z["t_request"]),
                predict_ms=float(z["predict_ms"]),
                dt_exec=float(z["dt_exec"]),
                action_latency=float(z["action_latency"]),
                action_pose_repr=str(z["action_pose_repr"]),
                arms=len(poses),
            )


def parse_mode(spec: str) -> dict:
    """``rtc=soft,candidates=4`` as ``predict`` options; ``baseline`` is none."""
    if spec == "baseline":
        return {}
    options: dict = {}
    for part in spec.split(","):
        key, _, value = part.partition("=")
        if not value:
            raise SystemExit(f"Mode {spec!r}: write each option as key=value, e.g. rtc=soft,candidates=4")
        options[key.strip()] = int(value) if value.strip().isdigit() else value.strip()
    return options


def replay(client, inferences: list[Inference], options: dict, horizon: int) -> dict:
    """Run *inferences* in order through *client* with *options*, each chunk
    agreeing with the schedule the ones before it would have left, and score
    how consecutive chunks agree with :func:`solarian.analysis.motion.chunk_agreement`.

    Each chunk is expected back as late as it was in the recorded run, so
    the prefix a setting is asked to honour is the one the robot would have
    had. Table and sphere collision clamps are not applied.
    """
    from solarian.analysis.motion import Chunk, chunk_agreement

    from solarian_umi import chunking
    from solarian_umi.skill import reachable
    from solarian_umi.umi.real_world.real_inference_util import get_real_umi_action

    options = dict(options)
    uint8 = str(options.pop("uint8_images", "")).lower() in ("1", "true", "yes")
    rtc = str(options.get("rtc", "off"))
    candidates = int(options.get("candidates", 1))
    kwargs_base = {key: value for key, value in options.items() if key not in ("rtc", "candidates")}

    client.reset()
    sent_ts = np.empty(0)
    sent = np.empty((0, 7 * inferences[0].arms))
    chunks, model_ms, residuals = [], [], []
    for inf in inferences:
        arrival = inf.t_request + inf.predict_ms / 1000.0
        kwargs = dict(kwargs_base)
        if rtc != "off" or candidates > 1:
            prev = chunking.prefix(
                sent_ts, sent, inf.env_obs, horizon, inf.dt_exec, arrival, inf.action_latency, inf.action_pose_repr
            )
            if prev is not None:
                kwargs.update(prev_action=prev.raw, inference_delay=prev.delay, prefix_horizon=prev.overlap,
                              masking=rtc, candidates=candidates)
        obs = inf.obs
        if uint8:
            obs = {key: np.round(v * 255.0).astype(np.uint8) if v.ndim == 4 else v for key, v in obs.items()}
        reply = client.predict_full(obs, **kwargs)
        model_ms.append(client.last_timing["server_ms"])
        residuals.append(float((reply["info"] or {}).get("rtc_frozen_residual", np.nan)))
        world = get_real_umi_action(np.asarray(reply["raw_action"], dtype=np.float64), inf.env_obs, inf.action_pose_repr)
        ts = float(inf.env_obs["timestamp"][-1]) + np.arange(len(world)) * inf.dt_exec
        chunks.append(Chunk(t=inf.t_request, obs_ts=float(ts[0]), planned_ts=ts, planned=world, sent_ts=ts, sent=world))
        to_arm = reachable(ts, inf.action_latency, arrival)
        sent_ts, sent = chunking.remember(sent_ts, sent, ts[to_arm], world[to_arm], keep_s=horizon * inf.dt_exec)
    return {
        **chunk_agreement(chunks),
        "model_ms_p50": float(np.median(model_ms)),
        "rtc_residual_p50": float(np.nanmedian(residuals)) if np.isfinite(residuals).any() else float("nan"),
    }


def table(results: dict[str, dict]) -> list[str]:
    """The settings side by side, the seam's change against the first one."""
    lines = [
        "| setting | disagreement mm p50 | p90 | deg p50 | seam mm p50 | seam mm max | seam change | model ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    base = next(iter(results.values()))["seam_mm_p50"]
    for name, m in results.items():
        lines.append(
            f"| {name} | {m['disagreement_mm_p50']:.1f} | {m['disagreement_mm_p90']:.1f} "
            f"| {m['disagreement_deg_p50']:.2f} | {m['seam_mm_p50']:.1f} | {m['seam_mm_max']:.1f} "
            f"| {m['seam_mm_p50'] - base:+.1f} | {m['model_ms_p50']:.0f} |"
        )
    return lines


@CommandRegistry.register("umi-replay-chunks")
class UmiReplayChunksCommand(BaseCommand):
    help = "Replay a run's recorded inferences through a policy server under each smoothing setting."
    category = "Training & Data"
    uses_config = False
    description = """
    Checks a chunk-smoothing setting offline before it reaches the arm: real-time
    chunking, choosing between candidates or reusing noise only help if they
    make consecutive chunks agree where they meet, and that can be measured on
    the server alone.

    Record a policy run with dump_policy_obs: <folder> in its skill yaml. Each
    inference is then one .npz there: what the server was asked, when, and how
    long it took. This command sends them again, in order, once per setting:
    each chunk is asked to agree with the schedule the chunks before it would
    have left, expected back as late as it was in the run. It prints, per
    setting, how far consecutive chunks disagree where they overlap and at the
    seam, the first instant they share, against the first setting.

    A setting worth trying on the robot lowers the seam disagreement. One that
    does not here will not on the arm.
    """
    usage = "<dump folder> [--server URL] [--mode SETTING ...] [--limit N]"
    options = {
        "dump": "A run's dump_policy_obs folder, one .npz per inference.",
        "--server URL": "The policy server (default: http://localhost:8001).",
        "--mode SETTING": (
            "baseline, or predict options as key=value,...: rtc, candidates, noise, "
            "num_inference_steps, uint8_images. Repeatable; the first is what the rest are "
            f"compared with (default: {' '.join(DEFAULT_MODES)})."
        ),
        "--limit N": "Replay the first N inferences only.",
    }
    examples = (
        "solarian umi-replay-chunks recordings/policy_obs/20261204-101500",
        "solarian umi-replay-chunks recordings/policy_obs/20261204-101500 --server http://gpu-box:8001 "
        "--mode baseline --mode rtc=soft --mode rtc=soft,candidates=8",
    )

    def parse_args(self, argv: list[str]) -> list[str]:
        parser = argparse.ArgumentParser(prog="solarian umi-replay-chunks")
        parser.add_argument("dump")
        parser.add_argument("--server", default="http://localhost:8001")
        parser.add_argument("--mode", action="append", default=None)
        parser.add_argument("--limit", type=int, default=None)
        self.ns = parser.parse_args(argv)
        return []

    def handle(self, cfg: DictConfig) -> None:
        from solarian.services import PolicyClient

        ns = self.ns
        files = sorted(Path(ns.dump).expanduser().glob("*.npz"))[: ns.limit]
        if len(files) < 2:
            raise SystemExit(f"{ns.dump} holds {len(files)} inferences; the replay compares consecutive chunks.")
        inferences = [Inference.load(path) for path in files]
        client = PolicyClient(ns.server, timeout=120.0)
        horizon = int(client.get_shape_meta()["action"]["horizon"])
        features = set(client.get_model_info().get("features") or [])
        results = {}
        for spec in ns.mode or DEFAULT_MODES:
            options = parse_mode(spec)
            unsupported = sorted(set(options) - features)
            if unsupported:
                raise SystemExit(f"{ns.server} does not support {unsupported}; update solarian-diffusion there.")
            print(f"Replaying {len(inferences)} inferences: {spec}")
            results[spec] = replay(client, inferences, options, horizon)
        print("\n".join(table(results)))
