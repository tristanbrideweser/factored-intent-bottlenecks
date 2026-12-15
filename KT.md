# KT: Factored Intent Bottlenecks for In-Context Imitation Learning

Handoff document for writing the final report. It covers the whole project, from data collection through the final closed-loop results, with every number taken from the code and output files in this repo.

- **Course:** CS 59300 ILR (Imitation Learning), Purdue University
- **Team:** Tristan Brideweser, Ayush Kumar, Shrikrishna Rajule, Jack White
- **Repo:** `git@github.com:tristanbrideweser/cs59300-ilr-project.git`, branch `architecture`
- **Snapshot date:** 2026-12-07

**Earlier reports:**
- `factored_intent.tex` (repo root, untracked): the last report, which the final report should follow in structure and style.
- `paper/midterm/midterm_report.tex`: the team's midterm report.

Section 13 lists every number in `factored_intent.tex` that the final results change.

---

## 0. Headline results (final model)

**Model:** `outputs/training/factored/best.pt`, the step-17,000 checkpoint of the "factored" run (1.23 M parameters).

**Evaluation:** closed-loop simulation on the 20 test layouts, 20 rollouts per row. In every rollout, the 4 context demos come from **4 different layouts, none of them the layout the robot is tested on**. All 140 recorded contexts were checked and none breaks this rule.

| Context (4 demos) | Success | Ended cleanly | Trust in bad demos | AUROC (clean vs bad) |
|---|---|---|---|---|
| 4 clean | **80%** (16/20) | 80% | — | — |
| 1 conflicting | **85%** (17/20) | 85% | 0.012 | 1.00 |
| 1 noisy | **85%** (17/20) | 85% | 0.568 | 1.00 |
| 2 conflicting (2–2 split) | **70%** (14/20) | 75% | 0.060 | 0.999 |
| 2 noisy | **85%** (17/20) | 85% | 0.481 | 0.954 |
| **Held-out intents, all 5 conditions** | **81%** (81/100) | | | |
| Seen intent, 4 clean | **70%** (14/20) | 70% | — | — |
| **All placement rollouts** | **79%** (95/120) | | | |

**Redirect test (H3):** the destination is overwritten mid-carry with the zone that makes a held-out pair. Result over 20 rollouts:
- redirected: **75%**
- never picked the cube up: 25%
- went to the original zone: 0%
- other zone or failed: 0%

The pass bar, fixed in advance, is >50% redirected, so the test **PASSES**. This is the first time any learned version passed it.

**95% Wilson intervals (for the report):**

| Rate | Interval |
|---|---|
| 16/20 | [58, 92] |
| 17/20 | [64, 95] |
| 14/20 | [48, 85] |
| 15/20 | [53, 89] |
| 81/100 | [72, 87] |
| 95/120 | [71, 85] |
| 19/20 | [76, 99] |

With 20 rollouts per row, each rollout is worth 5 points, so differences under about 15 points are within noise.

**Files:**
- [outputs/training/factored/evaluation.json](outputs/training/factored/evaluation.json): full numbers and every rollout's context
- [outputs/training/factored/results.md](outputs/training/factored/results.md): short tables
- `outputs/training/factored_eval.log`: console output

---

## 1. Research question and hypotheses

These are as stated in `factored_intent.tex`; keep them for the final report.

**Question.** Can an in-context imitation policy that represents each demonstration as an explicitly factored intent, and weighs each factor separately:
- reject bad demonstrations more reliably than an unstructured approach,
- generalize to unseen combinations of known factors, and
- causally rely on that factored representation when acting?

**Hypotheses:**
- **H1 (robustness):** per-factor trust keeps success high when 1 or 2 of the 4 context demos are conflicting or noisy, and beats a plain average of the context.
- **H2 (composition):** because cube and zone are read separately, held-out intents (a known cube with a known zone in a new pairing) succeed about as often as seen ones.
- **H3 (causal use):** overwriting the destination block mid-carry redirects the robot. This runtime intervention, rather than probing, is the evidence that the latent is used.

**What the final results say:**

| Hypothesis | Verdict | Evidence | Caveat |
|---|---|---|---|
| H1 | **Supported for "keeps success high"; untested for "beats a plain average"** | Success with 1 bad demo (85%, 85%) is the same as with a clean context (80%). With 2 noisy it is 85%. With a 2–2 conflicting split it is 70%: lower, but within noise of 80%. Conflicting demos get trust ≈0.01–0.06. | The plain-averaging baseline was not trained, so no baseline comparison exists. |
| H2 | **Supported** | Held-out 81% (81/100) vs seen 70% (14/20). Held-out is not worse. | The seen-pair contexts come from training layouts (the test split has only 1–2 layouts per seen intent), and n=20 is small. |
| H3 | **Passes the pre-registered test** (75% > 50%) | No rollout went to the original zone. The 25% non-redirected rollouts never picked the cube up, so they could not be redirected at all. | See the look-up caveat below. |

**The look-up caveat (important for honest reporting; the midterm already raised it).** The policy receives a "picked zone" token: the coordinates of the zone the destination block names, chosen by a hard argmax of the decoded block (§6.7).
- Overwriting the block therefore changes that token directly. Part of the redirect comes from this look-up and not only from the transformer reading the block.
- Evidence that the look-up alone is **not** enough: an earlier version had the same look-up but no action chunking, and redirected only 10%.
- A no-look-up variant was never trained.
- The midterm proposed keeping the look-up model as a "by-construction" comparison and training a no-look-up variant as the real answer to H3. That variant is still open (§12).

---

## 2. Changes over the project

**From the abstract to the midterm:**
- The question was narrowed to whether per-factor structure helps and whether the latent is used.
- The intent space was expanded from 2 binary factors (4 intents) to 4 cubes × 4 zones (16 intents), with the 4 diagonal pairs held out.
- Trust became partly learned (confidence, plus relevance at that time).

**Midterm version (`chunk`, described in `paper/midterm`):**
- Context demos all came from the **same layout** as the target.
- An "irrelevant" corruption existed: a demo from a different layout.
- A third trust term, **scene relevance**, was a learned MLP comparing each demo's start layout with the current one.

**From the midterm to `factored_intent.tex`, and now final:**
1. **Removed scene relevance and the "irrelevant" kind.** A demo of the right intent in a different layout is valid evidence of the intent, and the policy reads object positions from its own scene. Context demos are drawn from **any layout**.
   - Why: with relevance, demos from other layouts got trust ≈0 (trust_irrelevant ≈ 1e-11). That made per-demo randomized layouts impossible.
2. **Evidence heads.** The source head reads only the "moved" token columns and the destination head only the "occupied" columns (§6.2).
   - Why: the earlier encoder, whose intent heads read the whole demo via the summary token, misread 7 of 140 held-out test demos. Five of them were yellow→green read as cyan, because motion habits learned on training intents outvoted the zone evidence. After the change: 0 of 140.
3. **Evaluation contexts use 4 distinct layouts, none equal to the rollout layout** (`spread_demos` in `training/evaluate.py`). Previously the evaluation could draw two demos from the same layout, or from the rollout's own layout.

---

## 3. Environment and task

**Environment:** ManiSkill 3 (`mani-skill-nightly 2026.8.2.400`, reports 3.0.1), custom env `PickPlace4x4-v1` (`ilr_env/pick_place.py`).
- **Robot:** Franka Panda, uid `panda_wristcam` (the Panda with a wrist camera; cameras unused in state mode), on ManiSkill's `TableSceneBuilder` table.
- **Simulation rates:** 200 Hz physics, **50 Hz control** (4 substeps per action).
- **Controller:** `pd_ee_pose`. The action has 7 numbers: absolute TCP position [x, y, z] in the robot-base frame, XYZ Euler angles [roll, pitch, yaw], and the gripper command (+1 open, −1 closed). The gripper always points down; only the yaw varies.

**Objects:**
- **4 cubes:** red, yellow, magenta, white. Half size 2 cm, so 4 cm cubes.
- **4 zones:** blue, green, black, cyan. Flat 8 × 8 cm squares (half size 4 cm), 1 mm thick, visual only with no collision, kinematic.

**Intents:**
- An intent is a (cube, zone) pair, so 4 × 4 = **16 intents**, written e.g. "red→green".
- Identity is by index, not position, so an intent means the same thing in any layout.
- Every layout admits all 16 intents, so the scene never reveals the intent; the intent is never in the observation.

**Held-out intents:**
- The diagonal: red→blue, yellow→green, magenta→black, white→cyan.
- It is a Latin square: every cube and every zone is held out exactly once and still appears in training with its other 3 partners.
- They never appear in train or val, not even as conflicting demos.

**Observation (`obs_mode="state"`, 61 numbers, world frame):**

| Indices | Content |
|---|---|
| 0–8 | qpos: 7 arm joints and 2 fingers |
| 9–17 | qvel |
| 18–24 | TCP pose: xyz + quaternion wxyz |
| 25–52 | 4 cube poses: xyz + quaternion each |
| 53–60 | 4 zone centres (xy) |

`ilr_env/frames.py` converts the observation to the robot-base frame: a translation by the base at (−0.615, 0, 0), with no rotation. It also yields the TCP yaw, the gripper width (sum of the 2 finger joints), and the cube positions, cube yaws and zone positions.

**Randomization at every reset (`ilr_env/layout.py`):**
- **Positions:** the 4 zones are sampled first, then the 4 cubes, uniformly in x ∈ [−0.20, 0.12] m and y ∈ [−0.25, 0.25] m (table frame), and only kept if 0.40–0.74 m from the robot base (the reach band where top-down grasps work).
  - Minimum spacing: zone–zone 0.125 m, zone–cube 0.095 m (a cube never overlaps a zone at any yaw), cube–cube 0.09 m (room for open fingers).
  - Rejection sampling: up to 200 tries per item and 100 restarts.
- **Cube yaw:** uniform in [−45°, +45°]. Zones stay axis-aligned.
- **Robot start:** initial joint noise ±0.02 rad (`robot_init_qpos_noise`), set by the reset seed.
- The layout can be given explicitly (`options["layout"]`), and so can the intent (`options["intent"]`).

**Success and coherence (the env's `evaluate`):**
- **success:** the intended cube's centre is inside the intended zone (|offset| ≤ 4 cm on both axes), on the table (z < 2.5 cm), static, and not grasped.
- **coherent:** exactly one cube moved (more than 2 cm in xy), and it rests released and static in some zone.

---

## 4. Demonstrations: expert, style, noise

### 4.1 Scripted expert (`ilr_env/expert.py`)

**Phases** (tag index 0–8): APPROACH, DESCEND, GRASP, LIFT, CARRY, LOWER, RELEASE, RETREAT, REDIRECT. REDIRECT is used only by redirect demos.

**Waypoints:**
- above the cube at hover height 0.12 m
- down to the grasp height (TCP at the cube centre, z = 0.02)
- close the gripper for 15 steps
- lift to hover height
- carry to above the zone
- lower to the release height 0.03 m (about a 1 cm drop)
- open for 10 steps
- retreat to hover height

**Motion between waypoints:**
- Each segment is a straight line with a **time-optimal, jerk-limited profile from `ruckig`**. It plans 2 synchronized degrees of freedom, distance along the line and yaw, rest to rest.
- The gripper turns to the canonical grasp yaw `wrap_quarter_turn(cube_yaw)` ∈ [−45°, 45°) during the approach.
- After each segment the expert holds the target until the TCP is within 4 mm, for at most 25 steps.
- The whole plan is made up front. If it does not fit the episode step limit, `PlanTooLongError` is raised.

**Default limits:** speed 0.25 m/s, acceleration 1 m/s², jerk 10 m/s³; yaw rate 1.5 rad/s, yaw acceleration 6, yaw jerk 60.

### 4.2 Execution style (`ilr_env/style.py`)

**Sampling:** each demo draws its own limits, **log-uniform and independent**:
- speed 0.1–0.4 m/s
- acceleration 0.5–2 m/s²
- jerk 2–20 m/s³

**Labels are measured, not commanded:**
- TCP velocity and jerk come from a Savitzky–Golay filter (cubic, 9 samples = 0.18 s) on the 50 Hz TCP positions.
- Label = the **95th percentile during the CARRY phase**. A high percentile is used rather than the mean because the mean depends on carry length.
- Validation (`scripts/style_check.py`, 200 demos, Spearman rank correlation with the commanded limit): speed label 0.97, jerk label 0.82.
  - Cross terms: speed label vs commanded jerk 0.10; jerk label vs commanded speed 0.36.
- The arm cannot follow very sharp jerk: commanded 2–20 m/s³ measures as about 2–7 m/s³.

**Model targets:** z-scored log speed and log jerk. Statistics from the clean training demos: log-speed mean −1.628, std 0.351; log-jerk mean 1.381, std 0.393.

### 4.3 Noisy "sloppy operator" demos (`ilr_env/noise.py`)

**Skill:** each noisy demo draws a skill s ~ U[0.3, 1] (higher = sloppier). Each behaviour happens with probability s; drift happens with probability max(s, 0.5).

**Behaviours:**
- **drift:** smooth hand wander. Amplitude s × 1.2 cm, frequency components 0.3–1 Hz, zero at segment ends, vertical one-third of horizontal.
- **overshoot:** arrives s × 4 cm off the cube or zone, then corrects. Can happen at approach or carry.
- **pause:** 0.4–1.5 s above the cube or above the zone.
- **missed grasp:** the first grasp is offset 3.6–4.5 cm along the finger pads, closes on nothing, reopens and retries.
- **fiddle:** 2–4 small adjustments of 1.5 cm above the zone before lowering.
- **detour:** the carry goes through a via-point offset sideways by U(0.5, 1) × s × 10 cm.

Every event is logged with exact start and end steps. A noisy demo still has the correct intent and must succeed.

**Validation (`scripts/noise_check.py`, 100 clean/noisy pairs with the same layout, intent and style).** AUC = probability that a noisy demo scores higher than a clean one.

| Measure | Clean median | Noisy median | AUC |
|---|---|---|---|
| path length vs clean | 1.00 | 1.39 | 1.00 |
| time stopped (outside grasp/release) | 0.4 s | 2.1 s | 0.96 |
| separate movements | 5 | 10 | 0.93 |
| duration | 7.0 s | 13.2 s | 0.95 |
| speed label | 0.195 | 0.188 | 0.48 |
| jerk label | 3.8 | 5.0 | 0.69 |

Style labels are biased per demo on noisy demos, so the **style loss is masked on noisy demos**.

**In pilot_v3:**
- skill min 0.312, mean 0.647, max 0.992
- fraction of noisy demos with each event: pause 0.85, overshoot 0.82, drift 0.70, detour 0.70, missed grasp 0.67, fiddle 0.62
- number of distinct event types per noisy demo:

| Event types | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Noisy demos | 14 | 56 | 88 | 96 | 102 | 164 |

### 4.4 Other demo types (implemented, not used in the final model)

- **Redirect demos (`ilr_env/redirect.py`):** the expert changes destination after 30–70% of the carry. Only between training intents, only on train and val layouts, and recorded as a separate dataset (`--redirect`). This was the H3 fallback (retrain with counterfactual supervision). Since H3 passed, they were never recorded or used.
- **Causal-test controls (`ilr_env/intervention.py`):**
  - `LatentFollower` (positive control): a hand-coded controller that re-reads the latent every step.
  - `FrozenLatent` (negative control): keeps its first latent.
  - Results (`outputs/intervention/controls.json`, 60 rollouts each):

| Control | Trial | Redirected | Original zone | Mean steps |
|---|---|---|---|---|
| Positive | held-out | **100%** | — | 261 |
| Positive | seen | **100%** | — | 270 |
| Positive | no edit (baseline) | — | 100% | 239 |
| Negative | held-out | **0%** | 100% | 239 |

These controls show the test can pass and can fail. They use the hand-coded controller, not the learned model.
- **`ilr_env/standin.py` and `scripts/train_standin.py`:** an early stand-in policy given the true one-hot blocks, used to try the causal test before the real model existed.

---

## 5. Dataset: `outputs/datasets/pilot_v3`

**Collection command** (6 parallel simulator workers, CPU, state only):
```bash
python scripts/collect.py --name pilot_v3 --workers 6
```
The defaults give 100 train, 10 val and 20 test layouts, 5 clean and 2 noisy demos per intent per layout, seed 0, max 1,500 steps per episode.

**Layout design:**
- Each layout is used for **2 intents**, each with 5 clean (different styles) and 2 noisy demos, **all starting from the same layout**, so the scene cannot reveal the intent.
- Train and val layouts get 2 training intents.
- Test layouts get **1 held-out intent and 1 training intent**; each held-out intent appears in exactly 5 test layouts.
- Intent pairs rotate between sharing the cube, sharing the zone, and sharing neither, and each intent is used about equally often:

| Split | Share cube | Share zone | Share neither |
|---|---|---|---|
| train | 34 | 33 | 33 |
| val | 4 | 3 | 3 |
| test | 7 | 7 | 6 |

| Split | Layouts | Demos | Clean | Noisy | Held-out demos | Intents |
|---|---|---|---|---|---|---|
| Train | 100 | 1,400 | 1,000 | 400 | 0 | 12 |
| Val | 10 | 140 | 100 | 40 | 0 | 12 |
| Test | 20 | 280 | 200 | 80 | 140 | 16 |
| **Total** | **130** | **1,820** | **1,300** | **520** | **140** | |

**Counts:**
- Train clean demos per intent: 80–85. Test: 25 clean per held-out intent (5 layouts × 5) and 5–10 per seen intent (1–2 layouts).
- 1,820 recorded, **0 failed**, 0 retries needed, 845,958 control steps in total, 130 layouts.
- Wall time 1,374 s (≈23 min) on 6 CPU workers. About 139 MB on disk (state only).
- Recorded 2026-11-03 at git `92401b2+uncommitted`, format version 3.

**Demo lengths:**

| Kind | Steps: min / median / mean / max | Mean time |
|---|---|---|
| Clean | 240 / 370 / 380 / 664 | 7.6 s |
| Noisy | 282 / 686 / 677 / 1,122 | 13.5 s |

**Labels:**
- Clean: speed label 0.100–0.402 m/s (median 0.202); jerk label 1.81–11.16 m/s³ (median 3.88).
- Noisy: speed median 0.192; jerk median 5.04.

**Seeds (reproducible):**
- layout seed = seed + split offset (train 0, val 1,000,000, test 2,000,000) + layout index
- demo seed = layout seed × 100 + index: clean 0–4, noisy 20–21, redirect 40+, retry index + 50
- The demo seed sets the start pose, the style and the noise plan.

**Parallel recording:**
- Workers are spawned processes, with layouts dealt out round-robin. Each worker writes its own manifest, and the manifests are merged in plan order.
- `--resume` continues an interrupted run. `--images` records 3 cameras (overhead, top-down, wrist; 128×128 MP4 at 50 fps); this was not used for pilot_v3.

**Format (`ilr_env/dataset.py`, v3):**
- `info.json`: settings, counts, seed scheme.
- `manifest.jsonl`: one `DemoMeta` per demo. Fields: id, split, layout_id, seed, layout (20 numbers), intent, source, destination, held_out, commanded_limits, speed_label, jerk_label, speed_mean, noisy, noise {skill, plan, events}, success, coherent, num_steps, cameras, redirect.
- `demos/<id>.npz`: per-step arrays.

| Array | Rows | Content |
|---|---|---|
| obs | T+1 | 61 numbers |
| action | T | 7 numbers |
| phase | T | phase index |
| tcp_pos, tcp_yaw, tcp_speed, tcp_jerk, gripper_width | T+1 | TCP state and measured motion |
| cube_pos | T+1 | 4×3 |
| zone_pos | 1 | 4×2 |
| source_pos | T+1 | position of the cube being moved |
| destination_pos | T | centre of the zone being headed for |

**Validation (`scripts/check_dataset.py`), all passed:**
- collection finished
- every `.npz` exists, with correct shapes, dtypes and finite values
- held-out intents only in test
- no layout in two splits (by seed or content)
- every layout has 2 intents with the right counts
- every demo succeeded and only the intended cube moved
- noisy demos log a skill and in-range events
- all demos of a layout start from the same poses
- `source_pos` and `destination_pos` are correct
- base-frame arrays match `obs`
- labels recompute from the stored arrays
- actions line up in time with the arm (tracking delay 4–5 steps)

The checker was tested on a copy corrupted in 8 different ways and reported each problem.

---

## 6. Model (`training/model.py`, `training/data.py`)

**Overall:** each demo is encoded separately into a factored latent:
- **source** (4-way discrete)
- **destination** (4-way discrete)
- **speed** (2-d continuous)
- **jerk** (2-d continuous)

Each block has its own decoder. Trust is computed per demo and per factor, and the trust-weighted context drives a causal-transformer policy that also reads the live scene.

**Parameters (1,230,440 in total):**

| Part | Parameters |
|---|---|
| Encoder | 616,078 (transformer 595,072; evidence heads 9,480) |
| Decoders | 1,674 |
| Policy | 612,688 (transformer 595,072) |

**Config:** width 128, 4 heads, 3 encoder layers, 3 policy layers, history 1, chunk 16, execute 8, style_dim 2, Gumbel τ = 1, consensus power 4.

**Transformers:** pre-norm `nn.TransformerEncoderLayer`, feed-forward 4 × width, GELU, dropout 0, final LayerNorm.

### 6.1 Demo tokens (encoder input)

Each demo is resampled to **64 evenly spaced steps × 17 features**. Positions are scaled by 10, so 1 unit = 10 cm.

| Columns | Feature |
|---|---|
| 0 | TCP height z ×10 |
| 1 | TCP yaw (rad) |
| 2 | gripper width ×10 |
| 3–5 | commanded position 10 steps ahead, minus the current TCP position, ×10 |
| 6 | commanded yaw (sign flipped to match the measured yaw) |
| 7 | gripper command |
| 8 | time = step / 50 / 10 |
| 9–12 | **moved**: each cube's distance from its start position ×10 |
| 13–16 | **occupied**: for each zone, max over cubes of exp(−(xy gap / 0.04)²) × [cube z < 0.03] |

**There are no absolute horizontal coordinates**, so the encoder cannot memorize layouts. Cube and zone identity comes from the column index.

### 6.2 Encoder

**Evidence heads (one per intent factor):**
- ℓ_{k,f} = W_f · max_t MLP_f(X_k[t, E_f]) ∈ ℝ⁴, with MLP 4 → 64 → 64 (GELU), max over the 64 steps, then Linear 64 → 4.
- The source head reads **only** columns 9–12 (moved); the destination head **only** columns 13–16 (occupied).

**Shared transformer:**
- Input: a learned summary token plus the 64 token embeddings (Linear 17 → 128), with learned positions (65 × 128).
- From the summary token x_k:
  - a 2-d speed code and a 2-d jerk code (Linear)
  - a confidence c_{k,f} = σ(w_fᵀ x_k) for each intent factor
- The confidence is the only path through which execution quality reaches trust.

### 6.3 Decoders (4, one per block)

- **Intent decoders (source, destination):**
  - p_{k,f} = softmax(u + MLP(u)), with u = log softmax(ℓ_{k,f}) and MLP 4 → 64 → 4.
  - The last layer is zero-initialized, so each decoder starts as the identity.
- **Style decoders (speed, jerk):** MLP 2 → 64 → 1, predicting the z-scored log label.
- **Intent codes z_{k,f}** are one-hot:
  - training: straight-through Gumbel-softmax samples (τ = 1, hard)
  - evaluation: argmax

### 6.4 Trust (per demo k, per intent factor f)

- **Consensus:** v_f = normalize((Σ_k c_{k,f} · p_{k,f})⁴). This is a confidence-weighted vote, sharpened by the power 4 so the majority dominates.
- **Agreement:** a_{k,f} = p_{k,f}ᵀ v_f.
- **Trust:** w_{k,f} = a_{k,f} · c_{k,f}.
- Agreement catches the **wrong value** of a factor; confidence catches **poor execution**.
- A conflicting demo that moves the right cube to the wrong zone loses trust on the destination only.

### 6.5 Context (what the policy gets)

- **Intent blocks:** b_f = Σ_k w_{k,f} z_{k,f} / Σ_k w_{k,f} (a trust-weighted average of the one-hot codes).
- **Totals:** τ_f = (1/K) Σ_k w_{k,f}. This is not normalized, so a doubtful context stays visibly doubtful.
- **Speed and jerk blocks:** the same weighted average, weighting each demo by its mean trust over the 2 intent factors. These blocks are **detached** (no gradient from the policy into the style path).
- The context is order-invariant: any permutation of the demos gives the same blocks.

### 6.6 Stated reasons

For each demo and factor, in this order:
1. If its own decoded value differs from the consensus: "ignored its ⟨factor⟩: it says X, the others say Y".
2. Else, if agreement < 0.5: "down-weighted its ⟨factor⟩: the context is split on it".
3. Else, if confidence < 0.5: "down-weighted its ⟨factor⟩: execution unclear".
4. Otherwise: "trusted".

Example from the final evaluation (1 conflicting demo, target red→blue): "demo 4: ignored its source: it says white, the others say red; ignored its destination: it says black, the others say blue". Demos 1–3: "trusted".

### 6.7 Policy

**Pointer look-up:** the policy reads which cube and zone the context names:
- picked_f = argmax decoder_f(log b_f)

**Inputs: 15 tokens, each embedded to width 128:**

| Tokens | Content |
|---|---|
| 4 block tokens | block + total: 5-d for source and destination, 3-d for speed and jerk |
| 1 picked-cube token | the named cube's 4-d features |
| 1 picked-zone token | the named zone's 2-d features |
| 4 cube tokens | position relative to the TCP ×10 (3) and yaw (1) |
| 4 zone tokens | xy relative to the TCP ×10 |
| 1 robot token | TCP xyz ×10, yaw, gripper width ×10 |

**Network:**
- a 3-layer causal transformer (causal mask, learned positions)
- the last token feeds Linear 128 → 16 × 5: a **chunk of 16 actions**
- each action = position offset from the current TCP ×10 (3), yaw (1), gripper logit (1)

**Execution:**
- The policy **executes 8, then replans**.
- Deployed action = TCP + offset/10, yaw, gripper open if logit > 0. It is sent through `ee_pose_action` to `pd_ee_pose`.

**Overwrite (causal test):** the destination block is replaced by the one-hot code that the destination decoder reads as the new zone (`code_for`); the totals are unchanged. **The current plan is cleared** so the policy replans immediately.

**Deployment:** the context is encoded once at the first step. Decoders are part of deployment only through the look-up (`read_block`) and the stated reasons.

---

## 7. Training (`training/train.py`, `training/losses.py`)

**Episode sampler (`EpisodeSampler`):**
- A **target** is a random clean training demo; the policy is trained on 8 random timesteps of it.
- **Context:** K = 4 demos. The number of bad slots is uniform in {0, 1, 2}; each bad slot is conflicting or noisy with equal probability.
- **Constraint:** conflicting demos must be strictly outnumbered by same-intent demos (clean + noisy).
- Slot order is shuffled.
- **Clean and noisy context demos:** same intent, **from any layout** (only the target demo itself is excluded).
- **Conflicting demos:** a clean demo of any other training intent.

**Inputs at the 8 timesteps:**
- robot features (history 1)
- cube features and zone features
- target action chunk: the next 16 commanded actions, position relative to the current TCP ×10, yaw, gripper

**Losses (K demos, own labels y_{k,f}):**

| Loss | Formula | Weight |
|---|---|---|
| L_act | L1(â[:, :4], a[:, :4]) + 0.1 · BCE(â₅, a₅ > 0), over the 16-step chunk | 1 |
| L_int | Σ_f CE(decoded_{k,f}, y_{k,f}) | 1 |
| L_sty | Σ_g \|dec_g(s_k^g) − y_k^g\|, masked to clean demos | 0.2 |
| L_tr | Σ_f [BCE(c_{k,f}, q_k) + BCE(w_{k,f}, 1[y_{k,f} = y*_f] · q_k)] | 1 |

- **L_int decodes each demo against its own label**: what that demo actually did, even if it conflicts. A conflicting demo must be read correctly for trust to reject it.
- **Quality** q_k = 1 for clean and conflicting demos, and 1 − skill for noisy ones.
- **Corruption labels are used only in training.** At test time no labels are used.

**Optimization:**
- AdamW, learning rate 3e-4, weight decay 1e-4, gradient clip 1.0.
- Warmup 500 steps, then cosine decay over **20,000 steps**.
- Batch: 64 contexts × 8 timesteps. Seed 0.
- Hardware: about 19.5 steps/s, **≈17 min on an RTX 4060 Laptop GPU** (8 GB).

**Validation:**
- Every 1,000 steps, on the val split (10 unseen layouts, training intents).
- 20 batches of 64 contexts, sampler seed 1234.
- **Best checkpoint = lowest validation action loss (loss_bc): step 17,000, loss_bc 0.02413.** `last.pt` is step 20,000.

**Command:**
```bash
python -m training.train --data outputs/datasets/pilot_v3 --name factored
```
Run script: `outputs/training/run_factored.sh`.

---

## 8. Validation results (offline, val split)

### 8.1 Metric definitions (`training/metrics.py`)

| Metric | Definition |
|---|---|
| trust_⟨kind⟩ | mean, over demos of that kind, of the **minimum** trust over the 2 intent factors |
| auroc_⟨kind⟩ | AUROC of that min-trust, clean demos vs demos of that kind (1 = perfect separation) |
| decoded_source / decoded_destination | argmax of the decoded factor equals the demo's own label (all context demos) |
| rejected_wrong_factor | over factors of conflicting demos that **disagree** with the target: fraction with trust < 0.5 |
| kept_right_factor | over factors of conflicting demos that **agree** with the target: fraction with trust ≥ 0.5 |
| context_right_all_clean / context_right_with_bad | both looked-up values (cube and zone) equal the target, for contexts without / with a bad demo |
| total_trust_* | mean τ_f |
| speed_error / jerk_error | \|decoded − z-scored log label\| on clean demos |
| position_error_cm | L2 error of the predicted 3-d offset over the chunk, in cm |

### 8.2 Best checkpoint (step 17,000)

| Validation metric | Value |
|---|---|
| Decoded source / destination accuracy | 1.00 / 1.00 (from step 1,000 on) |
| Speed / jerk decoding error (z-score) | 0.185 / 0.224 |
| AUROC: clean vs conflicting / noisy | 1.000 / 0.996 |
| Trust: clean / conflicting / noisy | 0.994 / 0.022 / 0.392 |
| Wrong factors rejected / right factors kept | 1.00 / 1.00 |
| Correct context intent: all clean / with bad demos | 1.00 / 1.00 |
| Total trust: all clean / with bad | 0.9999 / 0.749 |
| Action position error: clean / with bad (cm) | 0.598 / 0.657 |
| Losses: total / bc / intent / style / trust | 0.4795 / 0.02413 / 1.6e-8 / 0.409 / 0.374 |

At step 20,000: loss_bc 0.0243, position error 0.60 / 0.66 cm, everything else the same.

### 8.3 Learning curves

This is the data for a curves figure (`outputs/training/factored/metrics.jsonl`). The `factored_intent.tex` figure file `figures/learning_curves.pdf` is **not in the repo**; regenerate it from this table.

| Step | loss_bc | Pos err clean (cm) | Pos err bad (cm) | Trust clean | Trust conflicting | Trust noisy | AUROC noisy | Speed err | Jerk err |
|---|---|---|---|---|---|---|---|---|---|
| 1k | 0.0652 | 1.521 | 1.528 | 0.990 | 0.022 | 0.379 | 1.000 | 0.217 | 0.339 |
| 2k | 0.0417 | 1.002 | 1.016 | 0.994 | 0.022 | 0.391 | 1.000 | 0.173 | 0.229 |
| 3k | 0.0352 | 0.843 | 0.873 | 0.994 | 0.021 | 0.413 | 1.000 | 0.191 | 0.259 |
| 4k | 0.0285 | 0.694 | 0.737 | 0.994 | 0.021 | 0.415 | 1.000 | 0.173 | 0.233 |
| 5k | 0.0312 | 0.764 | 0.784 | 0.994 | 0.022 | 0.381 | 1.000 | 0.173 | 0.207 |
| 6k | 0.0300 | 0.722 | 0.764 | 0.994 | 0.021 | 0.414 | 1.000 | 0.189 | 0.232 |
| 7k | 0.0280 | 0.668 | 0.703 | 0.994 | 0.022 | 0.389 | 1.000 | 0.180 | 0.232 |
| 8k | 0.0277 | 0.691 | 0.727 | 0.994 | 0.022 | 0.399 | 1.000 | 0.181 | 0.224 |
| 9k | 0.0265 | 0.655 | 0.698 | 0.994 | 0.022 | 0.399 | 0.992 | 0.194 | 0.227 |
| 10k | 0.0262 | 0.649 | 0.697 | 0.994 | 0.022 | 0.391 | 0.999 | 0.184 | 0.227 |
| 11k | 0.0263 | 0.644 | 0.690 | 0.994 | 0.022 | 0.398 | 0.999 | 0.191 | 0.228 |
| 12k | 0.0250 | 0.626 | 0.672 | 0.994 | 0.022 | 0.388 | 0.992 | 0.188 | 0.224 |
| 13k | 0.0261 | 0.642 | 0.708 | 0.994 | 0.022 | 0.392 | 0.992 | 0.189 | 0.224 |
| 14k | 0.0249 | 0.612 | 0.670 | 0.994 | 0.022 | 0.390 | 0.997 | 0.186 | 0.225 |
| 15k | 0.0248 | 0.607 | 0.672 | 0.994 | 0.022 | 0.394 | 0.996 | 0.184 | 0.224 |
| 16k | 0.0253 | 0.627 | 0.697 | 0.994 | 0.022 | 0.393 | 0.996 | 0.184 | 0.223 |
| **17k** | **0.0241** | **0.598** | **0.657** | 0.994 | 0.022 | 0.392 | 0.996 | 0.185 | 0.224 |
| 18k | 0.0244 | 0.605 | 0.666 | 0.994 | 0.022 | 0.393 | 0.997 | 0.184 | 0.223 |
| 19k | 0.0243 | 0.600 | 0.664 | 0.994 | 0.022 | 0.394 | 0.997 | 0.185 | 0.224 |
| 20k | 0.0243 | 0.602 | 0.665 | 0.994 | 0.022 | 0.393 | 0.996 | 0.185 | 0.224 |

**At every checkpoint:** AUROC conflicting 1.000, decoded source and destination 1.00, rejected wrong / kept right 1.00, context right (clean) 1.00, total trust (clean) ≈1.0, total trust (with bad) ≈0.75. Context right (with bad) was 0.996–0.999 between steps 2k and 11k and 1.00 from step 12k.

**Reading:**
- All 4 decoders read their factor: intent perfectly from step 1k; style to about 0.2 standard deviations.
- Trust separates conflicting demos perfectly and noisy ones almost perfectly.
- Noisy demos keep moderate trust (≈0.39). That is intended: they are down-weighted in proportion to sloppiness, not discarded, because they still show the right intent.
- The action error converges to 0.60 cm and grows only slightly (0.66 cm) with bad demos present.

### 8.4 Held-out intents, offline (test split)

- Factored encoder: source and destination decoded correctly for **all 140 of 140** held-out test demos.
- Previous encoder (anyscene run, intent heads on the summary token): misread **7 of 140**, 5 of them yellow→green read as cyan. Source was read correctly for all.

---

## 9. Closed-loop evaluation (`training/evaluate.py`)

**Command (run by the user on 2026-12-04; finished 12:54):**
```bash
python -m training.evaluate outputs/training/factored/best.pt --data outputs/datasets/pilot_v3 2>&1 | grep --line-buffered -v WARNING | tee outputs/training/factored_eval.log
```
Writes `outputs/training/factored/evaluation.json`. Add `--layouts N` to use only the first N test layouts.

### 9.1 Protocol

**Rollout setup:**
- The rollout starts from test layout i's exact cube and zone positions (taken from its recorded demos).
- `env.reset(seed=…)` sets the robot's initial joint noise.
- Max **1,200 steps (24 s)**. A rollout ends early once the scene has been coherent for 10 consecutive steps.

**Robustness conditions (H1, H2):**
- Target = **the held-out intent** of each of the 20 test layouts (5 layouts per held-out intent). Reset seed 4,000,000 + i.
- Conditions: clean; 1 conflicting + 3 clean; 1 noisy + 3 clean; 2 conflicting + 2 clean; 2 noisy + 2 clean.

**Context construction (`spread_demos`):**
- Every demo comes from a **different layout, and never the rollout layout**.
- Clean and noisy demos come from the target intent's pool: for held-out intents, these are the other 4 test layouts of that intent.
- Conflicting demos are a clean demo of **any other intent**, drawn from train and test demos. In the run, 34 of the 60 conflicting demos shared neither factor with the target, 16 shared the zone and 10 shared the cube.
- Context sampling is seeded with the rollout seed, so it is reproducible.

**Seen pair (H2 comparison):**
- Target = the training intent of each test layout. Reset seed 4,002,000 + i.
- 4 clean demos from **training layouts** (the test split has only 1–2 layouts per seen intent, too few for 4 distinct layouts).

**Causal test (H3):**
- Target = the training intent of each test layout, clean context from training layouts. Reset seed 4,001,000 + i.
- Once the carried cube is lifted (centre > 6 cm) and has covered **50% of the horizontal distance** to its zone, the destination block is overwritten with the zone that forms the **held-out pair** with that cube, and the plan is cleared.
- Outcomes:
  - redirected: the cube rests in the new zone
  - original_zone: it rests in the old zone
  - other_zone: it rests in another zone
  - failed: the scene is not coherent, or no zone is reached
  - never_carried: the cube never got far enough for the edit to fire
- **Pass if redirected > 0.5** (fixed in advance).

**Success** = outcome "original_zone": coherent (only one cube moved, released, static, in a zone) and the intended cube is in the intended zone.

### 9.2 Full results (`evaluation.json`)

| Condition | n | Success | Coherent | Decoded src/dst | Context right | Total trust | Trust clean | Trust bad | AUROC | Wrong rejected | Speed / jerk err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 20 | 0.80 | 0.80 | 1.00 / 1.00 | 1.00 | 1.000 | 1.000 | — | — | — | 0.168 / 0.230 |
| conflicting 1/4 | 20 | 0.85 | 0.85 | 1.00 / 1.00 | 1.00 | 0.789 | 0.988 | 0.012 | 1.000 | 1.00 | 0.116 / 0.162 |
| noisy 1/4 | 20 | 0.85 | 0.85 | 1.00 / 1.00 | 1.00 | 0.893 | 1.000 | 0.568 | 1.000 | — | 0.150 / 0.209 |
| conflicting 2/4 | 20 | 0.70 | 0.75 | 1.00 / 1.00 | 0.95 | 0.602 | 0.838 | 0.060 | 0.999 | 0.967 | 0.095 / 0.143 |
| noisy 2/4 | 20 | 0.85 | 0.85 | 1.00 / 1.00 | 1.00 | 0.741 | 1.000 | 0.481 | 0.954 | — | 0.162 / 0.240 |
| seen pair, clean | 20 | 0.70 | 0.70 | (not logged) | | | | | | | |
| causal (held-out edit) | 20 | redirected 0.75, never carried 0.25 → **PASS** | | | | | | | | | |

"Kept right factor" was 1.00 in both conflicting conditions.

**What the numbers say:**
1. **Bad demos barely hurt.** With 1 conflicting or 1 noisy demo the success rate is 85%, the same as the clean 80% within noise. Conflicting demos get ≈0.01 trust.
2. **The 2–2 split is the hardest case (70%).** The intent was still read correctly in 19 of 20 contexts (95%). Clean-demo trust drops to 0.84 because the vote is split. 1 rollout placed a single cube cleanly, but not the target cube–zone pair (coherent 75% vs success 70%). It is likely the context the model misread.
3. **Noisy demos keep moderate trust (0.48–0.57)** but are always ranked below clean ones (AUROC 0.95–1.0). This is by design.
4. **Intent reading is not the bottleneck.** Every context demo was decoded correctly, and the context named the right intent in 99/100 held-out rollouts. So the remaining ~20% failures are mostly **execution** failures (grasp, carry or release). The one exception is the wrong placement in the 2–2 split. The evaluation does not log per-rollout outcomes, so the exact failure types are unknown (§12).
5. **Seen (70%) is not higher than held-out (81%).** Composition does not cost success. The cause of the lower seen number is not known: the seen contexts come from training layouts, and n is small.
6. **The redirect test passes (75%).** No rollout ignored the edit and went to the original zone. All 5 non-redirected rollouts never carried the cube, so the edit never fired.

**Stated reason example (conflicting 1/4, first rollout):** "demo 1: trusted / demo 2: trusted / demo 3: trusted / demo 4: ignored its source: it says white, the others say red; ignored its destination: it says black, the others say blue".

### 9.3 Hand-built context (qualitative example and video)

**Command:**
```bash
python -m training.custom_context outputs/training/factored/best.pt --scenes per-demo
```
Defaults: yellow→green, wrong zone blue, seed 0.

**Setup:**
- Every demo and the rollout get their **own random scene**.
- Seed scheme: base = 5,000,000 + 1000 · seed. Demo k scene = base + 100(k+1); rollout scene = base + 500; demo seed = base + 10k + attempt (up to 5 tries); rollout seed = base + 999.
- Demo 3 ("odd path") uses full-amplitude drift plus a 10 cm detour (skill 1).
- Demo 4 moves yellow to **blue** (wrong destination).

**Result:**

| Demo | Steps | Trust: cube / zone | Stated reason |
|---|---|---|---|
| 1 clean | 337 | 1.00 / 0.98 | trusted |
| 2 clean | 360 | 1.00 / 0.98 | trusted |
| 3 odd path | | 0.55 / 0.54 | trusted |
| 4 yellow→blue | | 1.00 / 0.02 | "ignored its destination: it says blue, the others say green" |

- Picked: yellow→green. **Success at step 950** of 1,200, on rollout scene 5,000,500.
- It was slow because the yellow cube was near the edge of the reach band.
- This shows per-factor rejection: demo 4 is trusted on the cube and rejected on the zone.

**Files** in `outputs/training/factored/custom_yellow_green_seed0_per-demo/`:
- `demo_{1..4}_*.mp4` and `.gif`
- `model_rollout.mp4` and `.gif`
- `paths_top_down.png`: a top-down path figure, also copied to `paper/midterm/figures/`
- `summary.json`

**Other video tool:**
```bash
python -m training.record_example <ckpt> --data outputs/datasets/pilot_v3 --kind conflicting|noisy --count 1|2 --outcome success|failure --pair held_out|seen
```
It records a test-split rollout with captions (seed 4,003,000 + …).

---

## 10. Development history (negative results, for a "lessons" section)

**Versions in order, with their simulator results:**

| Version | What changed | Closed-loop result |
|---|---|---|
| First policy ("smoke2") | first end-to-end model | **0%** in every condition |
| "Pointer" run | changes to the policy's object inputs, including the look-up tokens (coordinates of the named cube and zone) | clean 10%, conflicting 1/4 5%, irrelevant 1/4 0%, noisy 1/4 5%, conflicting 2/4 0%, irrelevant 2/4 25%, noisy 2/4 15%, seen 5%. Causal: redirected 10%, original 5%, failed 30%, never carried 55% → **FAIL** |
| Traced failures of that run | | In 8 of 8 traced rollouts the gripper closed on the right cube and **never released** |
| "chunk" (midterm model) | **action chunking** (predict 16, execute 8); same-layout contexts with scene relevance | Partial evaluation (stopped by the user): **clean 80% (16/20), conflicting 1/4 80%**. Examples: test-0000 red→blue success at step 293; test-0005 yellow→green never released in 1,200 steps |
| "anyscene" | scene relevance and the "irrelevant" kind removed; contexts from any layout | val loss_bc 0.0245, AUROC noisy 0.981, trust noisy 0.435. Offline: 7/140 held-out misreads. Hand-built per-demo context: failed (far-reach scene) |
| **"factored" (final)** | **evidence heads** | val loss_bc 0.0241 (best), AUROC 1.00 / 0.996. Closed loop: **81% held-out, 70% seen, causal PASS 75%** |

**Chunk run, validation at step 20k:**
- loss_bc 0.0258
- AUROC: conflicting 0.989, irrelevant 1.000, noisy 0.972
- trust: clean 0.968, conflicting 0.048, irrelevant ≈1e-11, noisy 0.420
- decoded: source 1.00, destination 0.983
- context right with bad 0.989; position error 0.67 / 0.69 cm

**Chunk hand-built contexts:**
- shared scene: success at step 311
- per-demo scenes: failed twice ("yellow ended on no zone")
- seed 1 with relevance overridden: success at step 335

**Design decisions and the bugs that drove them:**
- **Layout memorization → no absolute xy in the demo tokens.** Intent evidence comes only from "moved" and "occupied" features indexed by cube and zone.
- **"How does the policy know where the cube is?" → the pointer look-up.** The latent names objects by index; the policy gets the live coordinates of the named cube and zone from the scene.
- **Missing release (gripper never opens) → action chunking:** predict 16, execute 8, replan. Clearing the plan on overwrite made the edit act immediately.
- **History-4 "copycat" → history 1.** With 4 history frames the policy copied its own recent motion.
- **Motion-cue misreads on held-out intents → evidence heads** that read only their own columns.
- **Same-layout-only contexts made other-scene demos untrustworthy → scene relevance removed.** Evaluation contexts now use 4 distinct layouts, never the rollout's.
- **Checkpoint selection → best by validation action loss**, not by the last step.

**Setup pitfalls (for the reproducibility notes):**
- ManiSkill needs Vulkan even in state mode. With the NVIDIA GPU visible, do **not** set the lavapipe ICD. CPU-only: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json CUDA_VISIBLE_DEVICES=`.
- numpy 2.5 crashes ManiSkill's `info_on_video`, so it is set to False.
- Pass `max_episode_steps` explicitly (the env default is 500; collection uses 1,500, evaluation 1,200).
- The conda env `ilr_project` (Python 3.12.16, torch 2.8.0+cu128, numpy 2.5.4) was deleted on Dec 2 and **recreated from `environment.yml` on Dec 4**. The repo's `.venv` is broken and unused.

---

## 11. Related work (bibliography already in the two reports)

- **One-shot / in-context imitation:**
  - Duan et al. 2017 (one-shot imitation); Finn et al. 2017 (one-shot visual imitation)
  - TecNets (James et al. 2018): per-demo embeddings averaged unweighted; the closest structural relative
  - ICRT (Fu et al. 2024/2025): next-token in-context imitation; template for a flat baseline
  - VIMA (Jiang et al. 2023)
  - Instant Policy (Vosylius 2025)
  - Robust Instant Policy (Oh 2025): output-side robustness
  - **Gap for all of these:** they assume a clean context and fuse demos into one unstructured embedding.
- **Imperfect demonstrations:** 2IWIL/IC-GAIL (Wu 2019), CAIL (Zhang 2021), ILEED (Beliaev 2022), BC from noisy demos (Sasaki 2021), DemInf (Hejna 2025), CUPID (Agia 2025).
  - **Gap:** offline, on the training set, a scalar per demo.
  - **Ours:** at inference time, inside the context, per factor.
- **Latent intent and disentanglement:** InfoGAIL (Li 2017), PEMIRL (Yu 2019), β-VAE (Higgins 2017), Locatello et al. 2019 (disentanglement needs supervision).
  - **Ours:** each block is supervised by its own decoder and its own evidence.
- **Multimodal BC:** BeT (Shafiullah 2022), Diffusion Policy (Chi 2023). These motivate the "coherent" metric.
- **Concepts, probes and interventions:**
  - Concept bottleneck models (Koh 2020); leakage (Margeloiu 2021, Mahinpei 2021)
  - Control tasks (Hewitt 2019), amnesic probing (Elazar 2021), causal abstraction (Geiger 2021)
  - These motivate using an intervention rather than probing for H3.
- **Tools:** ManiSkill3 (Tao 2024/2025), Ruckig (Berscheid 2021), Gumbel-softmax (Jang 2017), ACT action chunking (Zhao 2023), AdamW (Loshchilov 2019).

---

## 12. Limitations and what is not done

**Not done:**
1. **Baselines and comparators were not implemented or trained:**
   - plain averaging (trust removed)
   - flat in-context policy
   - scalar trust per demo (the midterm's RQ2)
   - oracle filter and oracle intent

   So H1's "beats plain averaging" and the midterm RQ2 are **untested**.
2. **No per-rollout failure breakdown.** `evaluation.json` stores only per-condition rates, not each rollout's outcome, so failures can't be split into dropped, not released, wrong zone, or never grasped. A small change to `run_robustness` (saving `rollout.outcome`, `num_steps` and the layout per rollout) would allow it.
3. **The no-look-up variant (H3 without the coordinate pointer) was not trained.**
4. **Single training seed; 20 rollouts per condition.** Intervals are wide (±15–20 points).
5. **The frozen-latent negative control was run only on the hand-coded controller, not on the learned model.**
6. **Only the pilot dataset (130 layouts, 1,820 demos).** The planned ~500-layout dataset was not recorded.

**Known behaviours:**
- **Far-reach grasps are slow or fail:** cubes near the edge of the 0.40–0.74 m band. The hand-built example took 950 steps.
- **Style slots are decoded (≈0.2 SD error) but have no visible effect** on the executed motion; the policy may ignore them. The style blocks are detached from the policy loss.
- **Noisy demos keep trust ≈0.4–0.57**, which is the intended "down-weight, don't discard".
- **Contexts with a conflicting majority are never trained or tested** (conflicting demos are always outnumbered).

**Repo notes:**
- The root README still mentions "irrelevant" demos and `chunk` commands, so it is stale.
- `factored_intent.tex` references `figures/sim_grid.png` and `figures/learning_curves.pdf`, which are not in the repo.

---

## 13. Updates needed relative to `factored_intent.tex`

| In `factored_intent.tex` | Final value |
|---|---|
| Abstract: "overall task success of 60%" (10 rollouts, 5 conditions; from an earlier short run, likely 2 layouts × 5 conditions, with the older context sampler) | **81% on held-out intents** (81/100, 5 conditions × 20 layouts), 70% seen (14/20), 79% over all 120 placement rollouts |
| "A per-condition breakdown, the causal intervention test and the baselines remain" | Per-condition breakdown and causal test are **done** (§9); baselines still remain |
| "The causal test has not yet passed for any learned version" / "Biggest risk" | **Passes: 75% redirected (15/20), 0% original zone** |
| Preliminary closed-loop paragraph | Replace with the §9.2 table and reading |
| Evaluation plan: "success on held-out vs seen" | Held-out 81% vs seen 70% |
| Contexts "from any layout" | Training: any layout. Evaluation: 4 **distinct** layouts, none equal to the rollout's |
| "Remaining Plan" table | Turn into "Limitations and future work" (§12) |
| Numbers that stay the same | Dataset table; 1.23 M parameters; validation table; Spearman 0.97 / 0.82; AUC 1.00 on path length; held-out offline 140/140 vs 7/140; hand-built context (step 950); lessons paragraph (0%, 5–25%, 8/8 not released, 80% chunk, 10% redirect) |

**Suggested final-report structure (same as `factored_intent.tex`):**
1. Abstract
2. Research Question (H1–H3)
3. Related Work
4. Method: formulation, environment and demos, model, training
5. **Experiments**: offline validation; closed-loop robustness table; held-out vs seen; causal test with controls; qualitative example with stated reasons
6. **Discussion**: execution vs intent errors, the look-up caveat, lessons from earlier versions
7. Limitations and future work
8. Conclusion

**Figures available or reproducible:**
- architecture: TikZ in `factored_intent.tex`
- learning curves: from §8.3 or `metrics.jsonl`
- path figure: `paths_top_down.png`
- rollout GIFs and MP4s: §9.3
- success bar chart per condition: from §9.2

---

## 14. Repo map and commands

**Repo map:**
```
ilr_env/            env (pick_place.py), intents, layout, frames, expert, style, noise,
                    dataset format, redirect demos, intervention harness + controls, standin
scripts/            collect.py, check_dataset.py, smoke_test.py, render_env.py, run_expert.py,
                    style_check.py, noise_check.py, intervention_check.py, train_standin.py,
                    README.md (full data spec and decisions R1-R11)
training/           data.py, model.py, losses.py, metrics.py, train.py, evaluate.py,
                    custom_context.py, record_example.py, README.md (commands)
outputs/datasets/pilot_v3/            the dataset (info.json, manifest.jsonl, demos/)
outputs/training/factored/            best.pt, last.pt, metrics.jsonl, evaluation.json, results.md,
                                      custom_yellow_green_seed0_per-demo/ (videos, gifs, paths)
outputs/training/factored_eval.log    evaluation console log
outputs/intervention/controls.json    positive / negative control results
paper/abstract/, paper/midterm/       earlier reports (midterm .tex, references.bib, IEEEtran)
factored_intent.tex                   last report (untracked)
environment.yml                       conda env spec (ilr_project)
```

**Commands** (from the repo root, conda env `ilr_project`):
```bash
conda env create -f environment.yml && conda activate ilr_project
python scripts/smoke_test.py
python scripts/collect.py --name pilot_v3 --workers 6
python scripts/check_dataset.py outputs/datasets/pilot_v3
python -m training.train --data outputs/datasets/pilot_v3 --name factored
python -m training.evaluate outputs/training/factored/best.pt --data outputs/datasets/pilot_v3
python -m training.custom_context outputs/training/factored/best.pt --scenes per-demo
python -m training.record_example outputs/training/factored/best.pt --data outputs/datasets/pilot_v3 --kind conflicting --count 1
python scripts/intervention_check.py      # positive / negative controls
```

**Machine:** RTX 4060 Laptop (8 GB), 20 CPU cores. Ask before running heavy jobs: the user also trains other models on this machine.
