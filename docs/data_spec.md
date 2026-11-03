# Demonstration data spec (draft for review)

**Status:** draft, 2026-11-01. The expert, style labels, recorder and noisy
demos all work and are tested on throwaway batches. No dataset has been
generated yet. Everything marked "implemented" exists and is tested; the rest is proposed.

## 1. Task and splits

- A Franka arm picks one of 4 cubes and places it on one of 4 flat zones:
  **16 intents**. Indices used everywhere: cubes `0 red, 1 yellow, 2 magenta,
  3 white`; zones `0 blue, 1 green, 2 black, 3 cyan`.
- Every layout allows all 16 intents. The intent is never in the observation.
- **Held out** (the diagonal; never in training data, not even as a conflicting
  demo): red->blue, yellow->green, magenta->black, white->cyan. The other 12
  intents are for training.
- A **layout** is the positions of all 8 items plus each cube's yaw
  (`Layout.to_array()`: cube xy (8), cube yaw (4), zone xy (8), world frame).
  Each recorded layout comes from its own layout seed; all demos on that layout
  pass it explicitly. To reproduce a demo, make the
  env with `obs_mode="state", control_mode="pd_ee_pose",
  max_episode_steps=info["args"]["max_steps"]` (the registered default of 500
  would cut long demos short), call `env.reset(seed=meta.seed,
  options={"layout": Layout.from_array(meta.layout), "intent": meta.intent})`,
  then replay `action`. The demo seed also sets the arm's starting
  configuration (+/-0.02 rad joint noise), the demo's style and, for noisy
  demos, the noise plan. Two `collect.py` runs with the same settings are
  bit-identical, but the physics depends slightly on what ran earlier in the
  process: in a resumed run, 5 of 23 re-recorded demos differed by up to 0.2 mm
  (gripper) and 7 mm (cube), with the same length and result. Expect the same
  from a replay in a new process.

## 2. Control and actions

- Controller: ManiSkill **`pd_ee_pose`**, CPU simulation, **50 Hz** control
  (200 Hz physics). Deployment uses the same controller.
- **Action (7 numbers, robot-base frame):** `[x, y, z, roll, pitch, yaw_euler,
  gripper]`
  - `x, y, z`: absolute target position of the TCP (the point between the
    fingertips), in meters.
  - `roll, pitch, yaw_euler`: XYZ Euler angles of the target orientation. For
    a downward gripper with yaw |yaw| < pi/2 (every grasp the expert makes),
    this is `(-pi, 0, -gripper_yaw)`.
  - `gripper`: 1 = open, -1 = closed.
- **Proposed policy output:** `[x, y, z, gripper_yaw, gripper]` (5 numbers).
  Convert it to the 7-number action with `ilr_env.expert.ee_pose_action(xyz,
  gripper_yaw, gripper)`, the same helper the expert uses, so the recorder and
  the deployed policy talk to the controller identically. Regressing raw Euler
  angles is risky because roll sits on the +/-pi wrap-around. (R1.)
- Robot-base frame = world/table frame shifted by +0.615 m along x (the base
  sits at world (-0.615, 0, 0), not rotated).

## 3. The expert (implemented)

`ilr_env/expert.py`, `ScriptedExpert`. Heights are TCP heights above the table.

| Index | Phase | Motion |
|---|---|---|
| 0 | `approach` | start pose -> 12 cm above the table over the cube, turning to match the cube's yaw |
| 1 | `descend` | down to the cube's center height (2 cm) |
| 2 | `grasp` | gripper closes (15 steps), arm still |
| 3 | `lift` | back up to 12 cm |
| 4 | `carry` | straight across to 12 cm above the zone |
| 5 | `lower` | down to 3 cm (about a 1 cm drop on release) |
| 6 | `release` | gripper opens (10 steps), arm still |
| 7 | `retreat` | back up to 12 cm |
| 8 | `redirect` | redirect demos only: across to the new zone after the destination changed (section 5) |

- Each moving segment is a straight line with a jerk-limited `ruckig` profile.
  The speed limit is the real TCP speed along the line, not a per-axis limit.
- After each moving segment the target is held for up to 25 "settle" steps until
  the TCP is within 4 mm of it. Settle steps keep the segment's phase tag.
- The whole motion is planned before the first step. If it can't fit in the
  episode's step limit, the expert raises `PlanTooLongError` instead of
  recording a cut-off demo. A demo is **usable** when it succeeded, it was
  coherent (only the intended cube moved) and every waypoint ran.
- **Result at the default style (max speed 0.25 m/s, accel 1.0 m/s^2, jerk
  10 m/s^3):** 320/320 usable over all 16 intents x 20 layouts (held-out intents
  included), all coherent, with the `panda_wristcam` robot. Episode length
  259-380 steps (mean 312, about 6.2 s). 206 simulation steps/s on the lab
  workstation (state only). Reproduce with `python scripts/run_expert.py`.
- **Style (implemented, `ilr_env/style.py`):** each demo draws its own limits,
  log-uniform and independent: max speed 0.1-0.4 m/s, acceleration 0.5-2.0
  m/s^2, jerk 2-20 m/s^3. In a 200-demo check every clean demo was usable and
  the longest took 650 steps; noisy demos are longer, so recording uses
  `max_episode_steps=1500` (`collect.py --max-steps`). The env's registered
  default is 500, so any evaluation or replay must pass `max_episode_steps`
  explicitly.

## 4. What one recorded demo contains (implemented)

`ilr_env/dataset.py` defines the format, `scripts/collect.py` records,
`scripts/check_dataset.py` validates. A dataset is a directory:

```
outputs/datasets/<name>/
  info.json            how it was generated: status, settings, env, seed scheme, counts, failures, git revision
  manifest.jsonl       one JSON line of metadata per demo
  demos/<demo_id>.npz  per-step arrays for one demo
  demos/<demo_id>.<camera>.mp4  one video per camera, only with `collect.py --images`
```

`info.json` says `"status": "complete"` only when collection finished; the
validator rejects anything else. Each file is written to a temporary name and
renamed, and the manifest line is written after them, so a crash never leaves a
manifest entry without its files. An interrupted run continues with
`collect.py --name <name> --resume` and the same settings: recorded demos are
kept and only the missing ones are recorded. The result has the same demos,
seeds and styles as an uninterrupted run and passes the same checks, but demos
recorded after the restart aren't bit-identical to it (section 1). It refuses if
the settings or the git revision changed. `--workers N` records with N
simulators in parallel (one core and about 1 GB each); each writes its own
manifest, merged in plan order at the end. This is format version 3 (version 2
had no `source_pos` or `destination_pos`, version 1 no videos).

Loading in training code:

```python
from ilr_env.dataset import load_manifest, load_demo, load_video, iter_demos
metas = load_manifest(path)                # list of DemoMeta
arrays = load_demo(path, metas[0].demo_id) # dict of numpy arrays
frames = load_video(path, metas[0].demo_id, "hand_camera")  # (T+1, 128, 128, 3) uint8
for meta, arrays in iter_demos(path, split="train"): ...
```

T = number of control steps (varies per demo). `obs[t]` is observed before
`action[t]` is taken; `obs[T]` is the final state. The arm reaches each
commanded position about 4-5 steps (0.1 s) later; that is the PD controller's
tracking delay, not misalignment. Only usable demos are written (successful,
coherent, full motion). A demo that isn't usable is retried once with seed
index + 50, which gives a new start pose, style and noise plan; `seed` in the
manifest is the attempt that was kept, while `demo_id` keeps the original
index. Clean demos are numbered `00`, `01`, ...; noisy demos `n20`, `n21`, ....

**Per-demo metadata (`manifest.jsonl`, `DemoMeta`)**

| Field | Type | Meaning |
|---|---|---|
| `demo_id` | str | unique id, also the `.npz` file name, e.g. `train-0003-red-green-02` |
| `split` | str | `train` / `val`: training intents only. `test`: layouts with one held-out intent plus one training intent; that training intent's demos are the held-out target's conflicting context and are test data. **Select training data by `split`, never by `held_out`.** No layout repeats across splits (by seed or by content). |
| `layout_id` | str | demos with the same `layout_id` share one table layout (e.g. `train-0003`) |
| `seed` | int | demo seed: reproduces the demo (section 1) |
| `layout` | float[20] | `Layout.to_array()`, world frame |
| `intent` | str | e.g. `"red->green"` |
| `source` | int | cube index 0-3 (section 1) |
| `destination` | int | zone index 0-3 (section 1) |
| `held_out` | bool | intent is one of the 4 held-out pairs |
| `commanded_limits` | dict | `max_speed`, `max_accel`, `max_jerk` given to the planner |
| `speed_label` | float | measured TCP speed during `carry`, 95th percentile (m/s) |
| `jerk_label` | float | measured TCP jerk magnitude during `carry`, 95th percentile (m/s^3) |
| `speed_mean` | float | mean measured TCP speed during `carry` (m/s), for reference |
| `noisy` | bool | sloppy-operator demo (correct intent, degraded execution); section 5 |
| `noise` | dict | `skill`, `plan` (everything decided up front) and `events` (type, phase, start/end step); empty for clean demos |
| `success`, `coherent` | bool | from the env's `evaluate()` at the end (always true when written) |
| `num_steps` | int | T |
| `cameras` | list[str] | cameras recorded for this demo, one `demos/<demo_id>.<camera>.mp4` each; empty unless recorded with `--images` |
| `redirect` | dict | redirect demos only: `start_destination`, `fraction`, `switch_step` (section 5); `intent`, `source` and `destination` are what the demo ended as. Empty otherwise. |

**Per-step arrays (`.npz`)**

| Key | Shape | dtype | Frame | Policy can see it at deployment? |
|---|---|---|---|---|
| `obs` | (T+1, 61) | float32 | world | **yes**: this is the env observation |
| `action` | (T, 7) | float32 | base | output, via `ee_pose_action` |
| `tcp_pos`, `tcp_yaw` | (T+1, 3), (T+1,) | float32 | base | yes, `frames.obs_to_base(obs)` |
| `cube_pos` | (T+1, 4, 3) | float32 | base | yes, `frames.obs_to_base(obs)` |
| `zone_pos` | (1, 4, 2) | float32 | base | yes, `frames.obs_to_base(obs)` (zones never move) |
| `source_pos` | (T+1, 3) | float32 | base | **no**: chosen by the label. The cube being moved, `cube_pos[:, source]`; the policy finds it from its latent instead |
| `destination_pos` | (T, 2) | float32 | base | **no**: chosen by the label. Centre of the zone being headed for at each step; changes once in a redirect demo |
| `gripper_width` | (T+1,) | float32 | | yes, `frames.obs_to_base(obs)` (finger joints) |
| `tcp_speed`, `tcp_jerk` | (T+1,) | float32 | base | **no**: labels and diagnostics only |
| `phase` | (T,) | int8 | | **no**: index from section 3, diagnostics only |

`ilr_env/frames.py` (`split_obs`, `obs_to_base`) is the one place that converts
observations to the base frame; the recorder uses it, and deployment code
should too. The validator checks that the stored base-frame arrays match it.

**What `check_dataset.py` verifies:** collection finished; every manifest entry
has its `.npz`; shapes, dtypes and finite values; held-out intents only in
`test`; no layout in two splits (by seed or content); every layout has 2
intents with the requested clean and noisy counts; every demo succeeded and only
the intended cube moved; noisy demos log a skill and in-range events;
all demos of a layout start from the same cube and zone poses, so the scene
can't reveal the intent; `source_pos` and `destination_pos` are the source
cube and the zone being headed for; redirect demos change destination once, mid-carry,
between training intents; base-frame arrays match `obs`; labels recompute from
the stored arrays; and actions line up in time with the arm's motion (each
demo's tracking delay matches the dataset's typical 4-5 steps).

**Tested on throwaway batches** (4 layouts, 56 demos including 16 noisy): all
recorded, 0 failures, all checks pass, about 62 KB per demo compressed. A copy
corrupted in 8 different ways (unfinished, wrong label, truncated array, NaN,
another cube moved, actions shifted in time, held-out leak, layout reused
across splits) fails with each problem reported.

`obs` (61 numbers, world frame), in order: robot joint positions (9), joint
velocities (9), TCP pose (7: xyz + quaternion wxyz), 4 cube poses (4 x 7: xyz +
quaternion wxyz, cube order from section 1), 4 zone centers (4 x 2, zone order
from section 1). (R2.)

**How speed and jerk are measured (implemented, `ilr_env/style.py`):**
derivatives of the measured TCP position (base frame, 50 Hz) with a
Savitzky-Golay filter (cubic, 9 samples) applied to the whole trajectory, then
restricted to the label window. The labels use the 95th percentile during
`carry` rather than the mean, because the mean depends on how far the carry is:
short carries spend most of their time speeding up and slowing down.

Validation (`python scripts/style_check.py`, 200 demos, figure in
`outputs/style/style_check.png`), as Spearman rank correlations:

| | vs commanded speed | vs commanded jerk |
|---|---|---|
| speed label | **0.97** | 0.10 |
| jerk label | 0.36 | **0.82** |

- **Speed label = commanded speed**, except on short carries with a high speed
  limit, which can't reach it in the distance available.
- **Jerk label is compressed:** commanded 2-20 m/s^3 measures as about 2-7
  m/s^3. Raw finite differences give the same range as the filter, while the
  planner's targets do reach the commanded jerk, so this is the arm's PD
  controller smoothing sharp motion, not a measurement artifact. Commanded jerk
  above ~10 m/s^3 adds little real variety.
- The mean-speed ratio depends on carry distance (rank correlation 0.61); the
  95th-percentile ratio much less (0.46, and close to 1 for carries over 0.2 m).
- Measured labels and commanded limits are different quantities, so both are
  stored. (R3.)

**Camera images (off by default):** the dataset is state only. With
`collect.py --images`, every demo also records three 128 x 128 RGB cameras, one
frame per `obs` row (frame t is taken with `obs[t]`):

| Camera | Where | Field of view |
|---|---|---|
| `overhead` | far side of the table, about 37 degrees up, looking back at the robot | 0.85 rad |
| `top_down` | straight down over the workspace; image up = away from the robot | 0.62 rad |
| `hand_camera` | on the gripper (ManiSkill's `panda_wristcam` robot, now the env's default) | 90 degrees |

Each camera is stored as `demos/<demo_id>.<camera>.mp4`: H.264, 50 fps, full
colour resolution (yuv444p, so the small coloured cubes keep their colours),
quality CRF 18. That is visually lossless: about 0.19 MB per camera per demo,
against 14.5 MB raw or 9.4 MB as compressed npz. Read frames
with `load_video`.

## 5. Demo types and how many (proposed)

The loader builds contexts. Recording only provides the demos.

| Type | Layout vs. target | Intent | Execution | Recorded as |
|---|---|---|---|---|
| clean | same | same | smooth | normal demo |
| conflicting | same | a different training intent | smooth | normal demo of another intent |
| noisy | same | same | sloppy operator | `noisy = true` |
| irrelevant | different | any | smooth | any demo from another layout |
| redirect | same | changes mid-carry | smooth, stops at the turn | `redirect` set; separate dataset, fallback only |

**Per layout (implemented in `collect.py`):** 2 intents, each with 5 clean
demos (`--clean`), each in its own speed and jerk style; noisy demos are added in
Phase 4. A context of up to 4 demos plus 1 target then always exists in the
same layout, and each intent's demos are the other intent's conflicting demos.
Train and val layouts use 2 training intents; test layouts use 1 held-out
intent plus 1 training intent. Pairs rotate between sharing the cube, sharing
the zone and sharing neither, and the least-used intents are chosen first, so
every intent appears about equally often. (R4, R11.)

**Style within a context:** as proposed, every demo has its own style, so a
target's style generally differs from its context demos'. If the policy is
supposed to copy the context's style, demos must instead be recorded in style
groups (the target and its context sharing one setting), and the counts above
change. (R8.)

**Noisy demos ("sloppy operator", implemented in `ilr_env/noise.py`):** they
imitate what less skilled teleoperators do rather than adding artificial noise.
One skill level per demo (uniform 0.3-1.0) sets how likely each behaviour is:
each happens with probability `skill` (drift with probability
max(skill, 0.5)). Drift, overshoot and detour sizes also scale with skill;
pause, missed-grasp and fiddle sizes don't.

| Event | What happens | Size |
|---|---|---|
| `drift` | the hand wanders slowly (0.3-1 Hz) while moving; zero position and velocity at segment ends | skill x 12 mm peak |
| `overshoot` | first arrives off the cube or zone in a random horizontal direction, then corrects | skill x 4 cm |
| `pause` | stops to think above the cube or above the zone | 0.4-1.5 s |
| `missed_grasp` | first grasp is offset along the finger pads, closes on nothing, reopens, re-reads the cube's pose and retries | 3.6-4.5 cm offset |
| `fiddle` | 2-4 small hesitant moves above the zone before lowering | up to 1.5 cm each |
| `detour` | carries via a point off to the side | skill x 5-10 cm |

Everything is decided up front from the demo seed (`sample_noise_plan`), so a
noisy demo is reproducible, and each event is logged in `noise.events` with its
`type`, `phase` and `start_step`/`end_step`; `drift` covers the whole demo
(phase `all`). The full plan is in `noise.plan`. Noisy demos still complete the
correct task; collection records 2 per intent per layout (`--noisy`).

**Phase tags in noisy demos are not monotonic:** steps keep the phase of the
motion they belong to. A missed grasp is tagged `descend`, `grasp`, `lift`,
`release` (the reopen), `approach` (back above the cube), then the normal
`descend`/`grasp`/`lift`. Overshoots, detours and fiddles near the zone are
`carry`. Use `noise.events` rather than the phase sequence to find noise. (R10.)

Validation (`python scripts/noise_check.py`, 100 pairs recorded twice with the
same layout, intent and style, once clean and once noisy; figure in
`outputs/noise/noise_check.png`). AUC = probability that a random noisy demo
scores higher than a random clean one:

| Measure | Clean median | Noisy median | AUC |
|---|---|---|---|
| path length vs. the clean demo | 1.00 | 1.39 | **1.00** |
| time stopped outside grasp/release | 0.4 s | 2.1 s | **0.96** |
| separate movements | 5 | 10 | **0.93** |
| duration | 7.0 s | 13.2 s | **0.95** |
| speed label | 0.195 m/s | 0.188 m/s | 0.48 |
| jerk label | 3.8 m/s^3 | 5.0 m/s^3 | 0.69 |

- All 100 noisy demos were usable.
- The noise shows up as sloppiness: longer paths, pauses, more separate
  movements.
- **Both style labels are biased on noisy demos, per demo.** The population
  speed AUC of 0.48 hides shifts in both directions that cancel out. Per pair
  (noisy / clean with the same style): speed label median 1.00 but 0.73-1.19
  (5th-95th percentile), off by more than 10% in 32% of pairs; jerk label median
  1.27, 0.97-1.75, off by more than 10% in 73%. Drift and corrections raise
  measured jerk, and detours and fiddles break the carry into short segments.
- **Recommendation:** mask the speed and jerk losses on demos with
  `noisy = true` (the flag is in the manifest), so noise isn't learned as a
  style. (R9.)

**Redirect demos (implemented in `ilr_env/redirect.py`, fallback only):** data
for the counterfactual retraining in the README's causal test. The arm carries
the cube toward the intent's zone, comes to rest after 30-70% of the way, then
carries it to another zone and places it there. Both the starting and the final
intent are training intents, so these exist on train and val layouts only.
Steps from `switch_step` on are tagged `redirect`, and
`dataset.destination_per_step(meta)` gives the destination in force at each
step; a per-step latent must use it rather than `meta.destination`.

Record them as their own dataset (`collect.py --name <name>_redirect
--test-layouts 0 --clean 0 --noisy 0 --redirect 2`, same `--seed` for the same
layouts) and keep them out of the first model: the causal test asks whether a
policy trained on straight carries follows the edit, and training on redirects
first would answer a different question.

**Pilot dataset for the midterm:** 100 train + 10 val + 20 test layouts x 2
intents x (5 clean + 2 noisy) demos = 1,820 demos (1,300 clean, 520 noisy),
about 1.3 hours and 130 MB on the lab workstation, from 181 steps/s measured at
lowest priority beside a running training job (with `--images`, about 2.2
hours and 1.2 GB; a throwaway 56-demo batch took 246 s and 35 MB). Recording uses
`max_episode_steps=1500`, since slow styles plus noise can pass 1000 steps.
The full dataset (~500 layouts) comes later.

## Review checklist

Please reply with OK or a change for each item.

- **R1. Policy output:** `[x, y, z, gripper_yaw, gripper]` in the base frame,
  converted with `ee_pose_action`? Or the 7-number action directly, or another
  rotation encoding?
- **R2. Frames:** `obs` stays in the env's world frame, and base-frame copies
  are derived by a shared function. Do you want to train on `obs`, on the
  base-frame arrays, or both?
- **R3. Speed and jerk labels:** one number per demo (95th percentile during
  `carry`), plus the per-step series. Regression or classification into bins?
  Per-demo or per-step targets? Is `carry` the right window, or the whole demo?
  Since measured jerk tops out around 7 m/s^3, should the commanded jerk range
  shrink from 2-20 to 2-10 m/s^3?
- **R4. Counts:** up to 4 context demos + 1 target, same layout. Is "2 intents
  x (5 clean + 1-2 noisy) per layout" enough for your sampler? What's the
  longest T your loader must handle?
- **R5. Source and destination labels:** indices 0-3 as in section 1. Is that
  what your decoders use?
- **R6. Observations:** decided: state only, no cameras recorded (section 4).
- **R7. Anything else** your loader or losses need per demo or per step?
- **R8. Style in context:** must the target copy its context's style? (If yes,
  demos are recorded in style groups; see section 5.)
- **R9. Noisy demos as targets:** can a noisy demo be a target? Both measured
  style labels shift on noisy demos (section 5), so we recommend masking the
  speed and jerk losses when `noisy = true`. OK?
- **R10. Noise events:** is tagging noise events with the phase they happen in
  OK, or do you want a separate per-step noise mask?
- **R11. Intent pairs per layout:** is a mix of pairs that share the cube, share
  the zone, or share neither what you want for conflicting demos? Do you need
  more than one conflicting intent per layout?
