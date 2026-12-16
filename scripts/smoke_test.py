"""Checks that ManiSkill and the PickPlace4x4 environment work on this machine.

    python scripts/smoke_test.py              # all checks
    python scripts/smoke_test.py --no-render  # skip the Vulkan rendering check
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS: list[tuple[str, bool, str]] = []


def check(name):
    def wrap(fn):
        def run(*args, **kwargs):
            t = time.time()
            try:
                detail = fn(*args, **kwargs) or ""
                RESULTS.append((name, True, detail))
                print(f"[PASS] {name} ({time.time() - t:.1f}s) {detail}")
            except Exception as e:
                RESULTS.append((name, False, repr(e)))
                print(f"[FAIL] {name}: {e!r}")
                traceback.print_exc()

        return run

    return wrap


@check("python version")
def check_python():
    v = sys.version_info
    assert (3, 10) <= v[:2] <= (3, 14), f"need Python 3.10-3.14 (SAPIEN wheels), got {v.major}.{v.minor}"
    return f"{v.major}.{v.minor}.{v.micro}"


@check("imports")
def check_imports():
    import mani_skill
    import ruckig  # noqa: F401
    import sapien
    import torch

    import ilr_env  # noqa: F401  (registers PickPlace4x4-v1)

    return f"mani_skill {mani_skill.__version__}, sapien {sapien.__version__}, torch {torch.__version__}"


@check("built-in PickCube-v1 runs")
def check_pickcube():
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401

    env = gym.make("PickCube-v1", obs_mode="state", control_mode="pd_joint_delta_pos")
    obs, _ = env.reset(seed=0)
    for _ in range(10):
        obs, *_ = env.step(env.action_space.sample())
    env.close()
    return f"obs shape {tuple(obs.shape)}"


def make_env(**kwargs):
    import gymnasium as gym

    import ilr_env

    kwargs.setdefault("obs_mode", "state")
    kwargs.setdefault("control_mode", "pd_joint_pos")
    return gym.make(ilr_env.ENV_ID, **kwargs)


@check("PickPlace4x4 resets and steps")
def check_env_basic():
    import torch

    from ilr_env import check_layout

    env = make_env()
    base = env.unwrapped
    obs, info = env.reset(seed=0)
    assert obs.shape == (1, 61), f"unexpected state dim {tuple(obs.shape)}"
    assert not info["success"].any(), "task should not start solved"
    keys = set(base.get_obs(info=base.get_info(), unflattened=True)["extra"].keys())
    assert keys == {"tcp_pose", "cube_pose", "zone_pos"}, f"extra obs keys {keys} (intent must not leak)"
    for seed in range(25):
        env.reset(seed=seed)
        problems = check_layout(base.layouts[0], base.layout_config)
        assert not problems, f"seed {seed}: {problems}"
        assert not base.intents[0].held_out, "train split sampled a held-out intent"
    hold = torch.cat([base.agent.robot.get_qpos()[:, :7], torch.ones(1, 1)], dim=1)
    for _ in range(25):
        obs, *_ = env.step(hold)
    assert torch.isfinite(obs).all()
    env.close()
    return f"state dim {obs.shape[1]}, sim {base.sim_freq} Hz / control {base.control_freq} Hz"


@check("reset is reproducible and accepts layout/intent options")
def check_reproducible():
    from ilr_env import Intent

    env = make_env()
    base = env.unwrapped
    env.reset(seed=7)
    a, ia = base.layouts[0].to_array(), base.intents[0]
    env.reset(seed=8)
    env.reset(seed=7)
    assert np.allclose(a, base.layouts[0].to_array()) and ia == base.intents[0], "same seed gave a different episode"

    layout = base.layouts[0]
    obs, _ = env.reset(seed=123, options={"layout": layout, "intent": "white->cyan"})
    assert np.allclose(base.layouts[0].to_array(), layout.to_array())
    assert base.intents[0] == Intent.parse("white->cyan") and base.intents[0].held_out
    cube_xy = obs[0, 25:53].reshape(4, 7)[:, :2].numpy()
    assert np.allclose(cube_xy, layout.cube_xy, atol=1e-4), "cube poses do not match the requested layout"
    env.close()
    return "seed 7 replayed; explicit layout + held-out intent applied"


@check("success / coherence logic")
def check_success_logic():
    import torch

    from mani_skill.utils.structs.pose import Pose

    env = make_env()
    base = env.unwrapped
    env.reset(seed=3, options={"intent": "yellow->black"})
    zone_xy = base.layouts[0].zone_xy

    def put(cube, zone):
        p = torch.tensor([[*zone_xy[zone], base.cube_half_size]], dtype=torch.float32)
        base.cubes[cube].set_pose(Pose.create_from_pq(p))
        return base.evaluate()

    info = put(1, 3)  # yellow on cyan: valid task, wrong zone
    assert not info["success"] and info["coherent"] and info["placed_zone"][0, 1] == 3
    info = put(1, 2)  # yellow on black: the intended placement
    assert info["success"] and info["coherent"]
    info = put(0, 0)  # also move red onto blue: no longer a single clean task
    assert info["success"] and not info["coherent"]
    env.close()
    return "wrong zone -> coherent only; intended -> success; two cubes moved -> incoherent"


@check("workspace reachable with top-down grasps (IK)")
def check_reachability(grid: float):
    import sapien
    import torch

    from ilr_env.layout import _in_region
    from mani_skill.agents.robots.panda.panda import Panda
    from mani_skill.utils.structs.pose import Pose

    env = make_env(control_mode="pd_ee_pose")
    env.reset(seed=0)
    base = env.unwrapped
    cfg = base.layout_config
    robot = base.agent.robot
    kin = base.agent.controller.controllers["arm"].kinematics
    q_rest = torch.tensor(base.agent.keyframes["rest"].qpos, dtype=torch.float32)[None]
    qlim = robot.get_qlimits()[0, :7].numpy()
    base_pose = sapien.Pose(p=[*cfg.robot_base_xy, 0])

    xs = np.arange(cfg.x_range[0], cfg.x_range[1] + 1e-9, grid)
    ys = np.arange(cfg.y_range[0], cfg.y_range[1] + 1e-9, grid)
    points = [np.array([x, y]) for x in xs for y in ys if _in_region(np.array([x, y]), cfg)]
    def solve(xy, z, closing):
        grasp = Panda.build_grasp_pose(np.array([0, 0, -1.0]), closing, np.array([*xy, z]))
        rel = base_pose.inv() * grasp
        q = kin.compute_ik(Pose.create_from_pq(rel.p, rel.q), q0=q_rest)
        if q is None:
            return None
        q = q[0].numpy()
        if np.any(q < qlim[:, 0] - 1e-4) or np.any(q > qlim[:, 1] + 1e-4):
            return None
        return q

    failures, max_err = [], 0.0
    for xy in points:
        for z in (cfg.cube_half_size, 0.15):
            for yaw in (-np.pi / 4, 0.0, np.pi / 4):
                # A parallel gripper is symmetric under a half-turn, so either closing
                # direction grasps the cube; one of them usually keeps joint 7 in limits.
                closing = np.array([np.sin(yaw), np.cos(yaw), 0.0])
                q = solve(xy, z, closing)
                if q is None:
                    q = solve(xy, z, -closing)
                if q is None:
                    failures.append((*np.round(xy, 3).tolist(), z, round(np.degrees(yaw))))
                    continue
                full = q_rest.clone()
                full[0, :7] = torch.from_numpy(q)
                robot.set_qpos(full)
                err = np.linalg.norm(base.agent.tcp_pose.p[0].numpy() - np.array([*xy, z]))
                max_err = max(max_err, err)
    env.close()
    n = len(points) * 6
    assert not failures, f"{len(failures)}/{n} unreachable, e.g. {failures[:5]}"
    assert max_err < 5e-3, f"IK solutions miss the target by up to {max_err * 1000:.1f} mm"
    return f"{n} grasp poses over {len(points)} grid points, max TCP error {max_err * 1000:.2f} mm"


@check("rendering (Vulkan)")
def check_render():
    import imageio.v3 as iio

    env = make_env(render_mode="rgb_array")
    env.reset(seed=0)
    img = env.render()[0].cpu().numpy()
    env.close()
    out = REPO / "outputs" / "smoke_render.png"
    out.parent.mkdir(exist_ok=True)
    iio.imwrite(out, img)
    assert img.mean() > 5, "rendered image is black"
    return f"wrote {out.relative_to(REPO)} {img.shape}"


CAMERAS = ("overhead", "top_down", "hand_camera")  # what `collect.py --images` records


@check("camera observations: overhead, top-down and wrist (rgb+state)")
def check_camera_obs():
    import imageio.v3 as iio
    import numpy as np
    import torch

    env = make_env(obs_mode="rgb+state")
    base = env.unwrapped
    obs, _ = env.reset(seed=0)
    assert set(obs["sensor_data"]) == set(CAMERAS), f"cameras {sorted(obs['sensor_data'])}, expected {sorted(CAMERAS)}"
    for camera in CAMERAS:
        rgb = obs["sensor_data"][camera]["rgb"]
        assert tuple(rgb.shape) == (1, 128, 128, 3) and rgb.dtype == torch.uint8, f"{camera}: {tuple(rgb.shape)} {rgb.dtype}"
        assert rgb.float().mean() > 5, f"{camera} image is black"
    assert tuple(obs["state"].shape) == (1, 61), f"state {tuple(obs['state'].shape)} should match obs_mode='state'"
    hold = torch.cat([base.agent.robot.get_qpos()[:, :7], torch.ones(1, 1)], dim=1)
    t, n = time.time(), 50
    for _ in range(n):
        obs, *_ = env.step(hold)
    fps = n / (time.time() - t)
    env.close()
    out = REPO / "outputs" / "smoke_camera_obs.png"
    out.parent.mkdir(exist_ok=True)
    iio.imwrite(out, np.concatenate([obs["sensor_data"][c]["rgb"][0].cpu().numpy() for c in CAMERAS], axis=1))
    return f"{len(CAMERAS)} cameras at 128x128 + state, {fps:.0f} steps/s; wrote {out.relative_to(REPO)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-render", action="store_true", help="skip the rendering check")
    parser.add_argument("--ik-grid", type=float, default=0.04, help="grid spacing (m) for the reachability check")
    args = parser.parse_args()

    check_python()
    check_imports()
    if not RESULTS[-1][1]:
        sys.exit(1)
    check_pickcube()
    check_env_basic()
    check_reproducible()
    check_success_logic()
    check_reachability(args.ik_grid)
    if not args.no_render:
        check_render()
        check_camera_obs()

    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("failed: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
