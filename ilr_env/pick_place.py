from typing import Any, Callable, Union

import numpy as np
import sapien
import torch

from mani_skill.agents.robots import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

from .intents import CUBE_NAMES, CUBE_RGBA, NUM_CUBES, ZONE_NAMES, ZONE_RGBA, Intent, Split, sample_intent
from .layout import Layout, LayoutConfig, sample_layout

ENV_ID = "PickPlace4x4-v1"


@register_env(ENV_ID, max_episode_steps=500)
class PickPlace4x4Env(BaseEnv):
    """
    **Task Description:**
    A Franka arm picks one of four colored cubes and places it on one of four
    colored target zones. The intent (which cube, which zone) is never part of
    the observation: every layout admits all 16 intents, so the policy has to
    recover the intent from its context demonstrations.

    **Randomizations (every reset):**
    - the xy positions of all 8 items are sampled jointly in one shared region
      (cubes and zones mixed), with minimum spacing and a reachability band
    - each cube's yaw is sampled in [-45, 45] degrees; zones stay axis-aligned
    - the intent is sampled from `intent_split` unless given

    **Reset options:**
    - `options["layout"]`: a `Layout`, layout dict, or flat (20,) array applied to
      every reset env, or a list with one per reset env
    - `options["intent"]`: an `Intent`, "red->blue" string, or (cube, zone) pair,
      or a list with one per reset env

    **Observations:**
    - `obs_mode="state"`: flat 61-dim vector (robot qpos/qvel, TCP pose, 4 cube
      poses, 4 zone xy), the only observation the policy uses
    - `obs_mode="rgb+state"`: the same vector under `obs["state"]` plus three
      128x128 RGB cameras under `obs["sensor_data"][<camera>]["rgb"]` (camera
      matrices under `obs["sensor_param"]`); `collect.py --images` records them:
        - "overhead": far side of the table, about 37 degrees up, looking back at the robot
        - "top_down": straight down over the workspace (image up = away from the robot)
        - "hand_camera": on the gripper (from the `panda_wristcam` robot)

    **Success Conditions:**
    - the intended cube's center lies inside the intended zone, resting on the
      table, static, and released by the gripper
    """

    # "panda_wristcam" is the same Panda arm with a 128x128 camera on the gripper
    # ("hand_camera"); it's the default so `collect.py --images` includes the wrist view.
    SUPPORTED_ROBOTS = ["panda_wristcam", "panda"]
    SUPPORTED_REWARD_MODES = ("sparse", "none")
    agent: Panda

    def __init__(
        self,
        *args,
        robot_uids="panda_wristcam",
        robot_init_qpos_noise=0.02,
        layout_config: LayoutConfig = LayoutConfig(),
        intent_split: Split = "train",
        camera_resolution: int = 128,
        **kwargs,
    ):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.camera_resolution = camera_resolution
        self.layout_config = layout_config
        self.intent_split = intent_split
        self.cube_half_size = layout_config.cube_half_size
        self.zone_half_size = layout_config.zone_half_size
        self.layouts: list[Layout] = []
        self.intents: list[Intent] = []
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        # 50 Hz control so finite-difference jerk is usable; 4 physics substeps per action.
        return SimConfig(
            sim_freq=200,
            control_freq=50,
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25, max_rigid_patch_count=2**18
            ),
        )

    def _top_down_pose(self):
        (x0, x1), (y0, y1) = self.layout_config.x_range, self.layout_config.y_range
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        # Image "up" is +x (away from the robot), so the robot sits at the bottom edge.
        return sapien_utils.look_at([cx, cy, 1.1], [cx, cy, 0.0], up=(1, 0, 0))

    def _overhead_pose(self):
        # High on the far side of the table, about 37 degrees above the surface, looking
        # back at the robot. The arm reaches in from behind the items rather than over
        # them, so it hides much less of the workspace than a straight-down camera.
        return sapien_utils.look_at([0.62, 0.0, 0.48], [-0.02, 0.0, 0.0])

    @property
    def _default_sensor_configs(self):
        # The optional external cameras, returned when obs_mode includes "rgb"
        # (e.g. "rgb+state"). The wrist camera comes from the robot (panda_wristcam)
        # and is always 128x128.
        res = self.camera_resolution
        return [
            CameraConfig("overhead", self._overhead_pose(), res, res, 0.85, 0.01, 100),
            CameraConfig("top_down", self._top_down_pose(), res, res, 0.62, 0.01, 100),
        ]

    @property
    def _default_human_render_camera_configs(self):
        perspective = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return [
            CameraConfig("render_camera", perspective, 512, 512, 1, 0.01, 100),
            CameraConfig("top_down", self._top_down_pose(), 512, 512, 0.62, 0.01, 100),
            CameraConfig("overhead", self._overhead_pose(), 512, 512, 0.85, 0.01, 100),
        ]

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        h, zh = self.cube_half_size, self.zone_half_size
        self.cubes = [
            actors.build_cube(
                self.scene,
                half_size=h,
                color=CUBE_RGBA[i],
                name=f"cube_{name}",
                initial_pose=sapien.Pose(p=[0.1 * i, 0.6, h]),
            )
            for i, name in enumerate(CUBE_NAMES)
        ]
        # Flat, visual-only target zones: paint on the table, no collision.
        self.zones = [
            actors.build_box(
                self.scene,
                half_sizes=[zh, zh, 5e-4],
                color=ZONE_RGBA[j],
                name=f"zone_{name}",
                body_type="kinematic",
                add_collision=False,
                initial_pose=sapien.Pose(p=[0.1 * j, -0.6, 1e-3]),
            )
            for j, name in enumerate(ZONE_NAMES)
        ]

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        if len(self.layouts) != self.num_envs:
            self.layouts = [None] * self.num_envs
            self.intents = [None] * self.num_envs
            self._intent_idx = torch.zeros((self.num_envs, 2), dtype=torch.long, device=self.device)
            self._init_cube_xy = torch.zeros((self.num_envs, NUM_CUBES, 2), device=self.device)

        idx = common.to_numpy(env_idx).tolist()
        b = len(idx)
        rngs = self._batched_episode_rng[idx].rngs
        layouts = _per_env(options.get("layout"), b, _parse_layout) or [
            sample_layout(rng, self.layout_config) for rng in rngs
        ]
        intents = _per_env(options.get("intent"), b, Intent.parse) or [
            sample_intent(rng, self.intent_split) for rng in rngs
        ]
        for k, i in enumerate(idx):
            self.layouts[i] = layouts[k]
            self.intents[i] = intents[k]

        with torch.device(self.device):
            self.table_scene.initialize(env_idx)
            h = self.cube_half_size
            cube_xy = torch.tensor(np.stack([l.cube_xy for l in layouts]), dtype=torch.float32)
            cube_yaw = torch.tensor(np.stack([l.cube_yaw for l in layouts]), dtype=torch.float32)
            zone_xy = torch.tensor(np.stack([l.zone_xy for l in layouts]), dtype=torch.float32)
            zeros = torch.zeros(b)
            for i, cube in enumerate(self.cubes):
                p = torch.cat([cube_xy[:, i], torch.full((b, 1), h)], dim=1)
                half = cube_yaw[:, i] / 2
                q = torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=1)
                cube.set_pose(Pose.create_from_pq(p, q))
            for j, zone in enumerate(self.zones):
                p = torch.cat([zone_xy[:, j], torch.full((b, 1), 1e-3)], dim=1)
                zone.set_pose(Pose.create_from_pq(p))

            self._intent_idx[env_idx] = torch.tensor([[it.cube, it.zone] for it in intents], dtype=torch.long)
            self._init_cube_xy[env_idx] = cube_xy

    def evaluate(self):
        h, zh = self.cube_half_size, self.zone_half_size
        cube_p = torch.stack([c.pose.p for c in self.cubes], dim=1)
        zone_xy = torch.stack([z.pose.p[:, :2] for z in self.zones], dim=1)
        on_table = cube_p[..., 2] < h + 5e-3
        offset = (cube_p[:, :, None, :2] - zone_xy[:, None, :, :]).abs()
        in_zone = (offset <= zh).all(dim=-1) & on_table[:, :, None]
        placed_zone = torch.where(in_zone.any(dim=-1), in_zone.float().argmax(dim=-1), -1)

        grasped = torch.stack([self.agent.is_grasping(c) for c in self.cubes], dim=1)
        static = torch.stack([c.is_static(lin_thresh=1e-2, ang_thresh=0.5) for c in self.cubes], dim=1)
        moved = torch.linalg.norm(cube_p[..., :2] - self._init_cube_xy, dim=-1) > 0.02

        rows = torch.arange(cube_p.shape[0], device=self.device)
        cube_i, zone_j = self._intent_idx[:, 0], self._intent_idx[:, 1]
        intended_placed = in_zone[rows, cube_i, zone_j]
        success = intended_placed & ~grasped[rows, cube_i] & static[rows, cube_i]

        # Coherent: exactly one cube was moved and it now rests, released, in some zone,
        # whether or not it was the intended pair.
        settled = in_zone.any(dim=-1) & ~grasped & static
        coherent = (moved.sum(dim=-1) == 1) & (settled & moved).any(dim=-1)
        return {
            "success": success,
            "intended_placed": intended_placed,
            "is_grasped": grasped[rows, cube_i],
            "coherent": coherent,
            "placed_zone": placed_zone,
            "cube_moved": moved,
        }

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp_pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(
                cube_pose=torch.cat([c.pose.raw_pose for c in self.cubes], dim=-1),
                zone_pos=torch.cat([z.pose.p[:, :2] for z in self.zones], dim=-1),
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        raise NotImplementedError("this task is for imitation learning; use reward_mode='sparse' or 'none'")


def _parse_layout(value) -> Layout:
    if isinstance(value, Layout):
        return value
    if isinstance(value, dict):
        return Layout.from_dict(value)
    return Layout.from_array(value)


def _per_env(value, b: int, parse: Callable) -> Union[list, None]:
    """Broadcasts a single value to all reset envs, or parses a list of b values."""
    if value is None:
        return None
    if isinstance(value, np.ndarray) and value.ndim == 2:
        value = list(value)
    if isinstance(value, list) and len(value) == b and not all(isinstance(v, (int, np.integer)) for v in value):
        return [parse(v) for v in value]
    return [parse(value)] * b
