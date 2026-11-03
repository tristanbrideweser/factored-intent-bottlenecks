# Factored Intent Bottlenecks for In-Context Imitation Learning

**Telling a robot which demonstrations to ignore, and proving the reason is real.**

Course project for CS 59300 ILR (Imitation Learning), Purdue University.
**Team:** Tristan Brideweser, Ayush Kumar, Shrikrishna Rajule, Jack White.

The full proposal is in
[`paper/abstract/export/project_abstract.md`](paper/abstract/export/project_abstract.md)
([PDF](paper/abstract/export/cs593irl_project_abstract.pdf),
[LaTeX source](paper/abstract/ReadingReport_Template.tex)). This README explains
the same plan with diagrams.

> **Status: proposal stage, no code yet.** The diagrams below show the planned
> design. Every number in them is an illustrative example, not a result. Where
> the proposal leaves a detail open, the diagrams draw it with a dashed outline
> and the text says so.

## Contents

1. [The idea in one minute](#1-the-idea-in-one-minute)
2. [The big picture: train once, then only run](#2-the-big-picture-train-once-then-only-run)
3. [The problem: a messy context](#3-the-problem-a-messy-context)
4. [Architecture: flat ICIL vs. this project](#4-architecture-flat-icil-vs-this-project)
5. [Training](#5-training)
6. [Inference (deployment)](#6-inference-deployment)
7. [Trust, in detail](#7-trust-in-detail)
8. [Causal validation: is the reason real?](#8-causal-validation-is-the-reason-real)
9. [Evaluation plan](#9-evaluation-plan)
10. [Risks and fallbacks](#10-risks-and-fallbacks)
11. [Open design questions](#11-open-design-questions)
12. [Notation](#12-notation)
13. [Related work](#13-related-work)

### How to read the diagrams

The same colours mean the same thing in every figure.

| Encoding | Meaning |
|---|---|
| Violet | A component this project adds |
| Teal | Labels, supervision and losses (training only) |
| Orange | A corrupted ("bad") demonstration |
| Grey, 🔒 | Frozen weights at deployment |
| Dashed outline | An open design choice the proposal doesn't fix yet |
| Dashed arrow with ∇ | Gradient flow during training |
| Grey dashed path (tabletop figures) | The baseline's path, or the outcome that would count as failure |

---

## 1. The idea in one minute

### The kid version

A robot is learning to tidy up toys. You don't teach it for weeks. You show it a
few times, "pick up the red block and put it in the blue box," and it copies you
right away.

Sometimes the shows are wrong. Your little brother puts the block in the *green*
box. Someone shows a video from a *different room*. Someone does it right but is
so wobbly they drop the block halfway. Today's robots mix all the shows together
like paint, so with three "blue" shows and one "green" show the robot may drop
the block *between* the boxes, which is wrong for everyone.

In this project the robot watches each show **on its own** and writes a sticky
note for it: *red block → blue box*. It compares the notes, ignores the show
whose note disagrees, and can **say why**: "I ignored show 3 because it went to a
different box." If every note is confusing, it can say "I'm not sure."

To check that the robot really reads its notes, we **secretly change a note while
it's working**, from "blue box" to "green box." If the robot turns toward the
green box, the notes are real. If it ignores the change, the notes were
decoration, and we tell everyone so. That's a useful finding too.

### The same idea, technically

**In-context imitation learning (ICIL)** conditions a policy on a few
demonstrations at inference time, with no parameter updates. Existing methods
assume every demonstration in the context is correct. This project encodes **each
demonstration separately** into a **factored latent** whose discrete dimensions
are **named intent factors**. Disagreement between demonstrations on a factor
sets a **per-factor trust weight**, so bad demonstrations are rejected before the
policy uses them, with a reason stated in words. **Causal intervention** (editing
one latent dimension mid-rollout) then tests whether that reason actually drives
behaviour.

**Hypothesis.** An explicitly factored intent representation rejects bad
demonstrations more reliably than methods that infer an unstructured quality
score. Runtime intervention, not probing, is what establishes that the
representation is causally responsible.

### Kid version ↔ technical term

| Kid version | Technical term |
|---|---|
| A "show" | A **demonstration** D_k (a trajectory of observations and actions) |
| The few shows you give it | The **context**: K demonstrations, like a prompt |
| Copying right away, no extra practice | **In-context** learning: inference only, no gradient steps |
| Robot goes to school once | **Training** (meta-training over many tasks), done once, offline |
| Robot at your house | **Deployment / inference**: weights frozen |
| Wrong box / wrong room / wobbly | **Conflicting** / **irrelevant** / **noisy** demonstration |
| Mixing paint | **Pooling** the context into one representation; **averaging modes** |
| Block dropped between the boxes | An action **valid for neither** intent |
| A sticky note per show | A **per-demonstration latent** z_k |
| Words on the note | **Supervised, named intent dimensions** read by dedicated decoders |
| Comparing notes | **Factor-wise disagreement** sets **trust weights** w_k,f |
| "I'm not sure" | **Unnormalized** trust: the total can be low |
| Secretly changing a note | **Causal intervention** on one latent dimension |

---

## 2. The big picture: train once, then only run

"No learning on the new task" does **not** mean the policy is never trained.
All training happens **once, beforehand**, in simulation. The model doesn't learn
"put red in blue." It learns a general skill: *read whatever demonstrations I'm
handed, work out what they want, discount the ones that disagree, and do it.*
At deployment the weights are frozen and everything is a forward pass. A large
language model works the same way: trained once on lots of text, it can then
follow a prompt it has never seen.

```mermaid
flowchart TB
  subgraph GEN["① Generate data (sim)"]
    direction LR
    G1["ManiSkill<br/>(fallback Robosuite)<br/>Franka arm · low-dim state"]
    G2["scripted<br/>waypoint expert"]
    G3["episodes: K context demos<br/>+ target rollout<br/>+ intent labels<br/>+ corruption tags"]
    G1 --> G2 --> G3
  end

  subgraph TRN["② Train (weights change)"]
    direction LR
    T1["once, on many<br/>episodes with<br/>intent labels"]
    T2["loss<br/>L_BC + λ·L_intent"]
    T3["update weights:<br/>encoder E_φ<br/>decoders g_ψ · policy π_θ"]
    T1 --> T2 --> T3
  end

  FZ["🔒 Freeze weights<br/>(fixed from here on)"]

  subgraph DEP["③ Deploy (forward pass)"]
    direction LR
    D1["new scene + K demos<br/>no labels<br/>unknown corruption"]
    D2["forward pass only:<br/>encode → decode →<br/>trust → combine → act"]
    D3["actions + stated reason<br/>e.g. 'ignored D3<br/>on destination'"]
    D1 --> D2 --> D3
  end

  subgraph EVA["④ Evaluate (frozen model)"]
    direction LR
    V0["fresh test episodes<br/>from the same expert<br/>labels + tags: scoring only"]
    V1["robustness sweep:<br/>task success · AUROC ·<br/>trajectory coherence"]
    V2["causal test:<br/>overwrite one intent<br/>dim mid-rollout"]
    V0 --> V1
    V0 --> V2
  end

  GEN -->|"training episodes"| TRN
  TRN ==> FZ
  FZ ==> DEP
  DEP -->|"same frozen model"| EVA

  class G1,G2 data
  class G3,T1,T2,V0 sup
  class T3 ours
  class FZ,D2 frozen
  class D1,D3,V1,V2 data

  classDef ours fill:#ede9fe,stroke:#6d28d9,color:#2e1065,stroke-width:2px
  classDef sup fill:#cffafe,stroke:#0e7490,color:#083344
  classDef bad fill:#fff1e5,stroke:#bc4c00,color:#3d1300
  classDef frozen fill:#eaeef2,stroke:#6e7781,color:#1f2328
  classDef open fill:#ffffff,stroke:#6e7781,color:#424a53,stroke-dasharray:5 4
  classDef data fill:#ffffff,stroke:#57606a,color:#1f2328
```

<sub>**Figure 1. The whole project.** Labels and weight updates exist only in training. Deployment is a frozen forward pass, and evaluation scores the frozen model.</sub>

Three things follow from this split:

- **Labels exist only in training and scoring.** The scripted expert knows the
  true intent, so it can supervise the intent decoders and score evaluations. The
  deployed policy never sees a label.
- **Filtering is computed, not learned per task.** Trust weights are recomputed
  from whatever demonstrations come in, the same way attention weights are.
- **The demonstrations are input, not training data.** Their latents condition
  the policy the way a prompt conditions a language model. Different
  demonstrations give a different latent, which gives different behaviour, and no
  weights change.

---

## 3. The problem: a messy context

The scene is built to be **task-ambiguous**: the same table admits several
intents (which block, which bin), so the scene alone doesn't say what to do. The
policy has to recover the intent from the demonstrations. That is exactly when a
bad demonstration does the most damage.

![In a task-ambiguous scene, corrupted demos pull the context toward different goals, and a policy that pools them can average two goals into an action valid for neither.](docs/figures/context-corruption.svg)

<sub>**Figure 2. The problem.** In a task-ambiguous scene, corrupted demonstrations pull the context toward different goals. A policy that pools them can average two goals into an action valid for neither.</sub>

| Corruption type | What's wrong | Real-world cause | Signal that should catch it |
|---|---|---|---|
| **Conflicting** | Right scene, wrong intent | Operator shows the wrong object or destination | Its decoded intent disagrees with the others on a factor |
| **Irrelevant** | A different scene entirely | Demonstrations pulled from a shared buffer of task variants | Not specified by the proposal yet (see [open questions](#11-open-design-questions)) |
| **Noisy** | Right intent, poor execution | Tremor, hesitation, a failed grasp | High encoder uncertainty on its dimensions |

---

## 4. Architecture: flat ICIL vs. this project

The flat baseline (ICRT-style) concatenates every demonstration into one token
sequence and lets a causal transformer decide implicitly what matters. Nothing in
it can represent "demo 3 disagrees." This project inserts a structured step
between the demonstrations and the policy.

```mermaid
flowchart LR
  subgraph FLAT["Flat ICIL baseline"]
    direction TB
    subgraph FD["context (K = 4)"]
      direction LR
      F1["D1"]
      F2["D2"]
      F3["D3"]
      F4["D4"]
    end
    FS["one long<br/>token sequence<br/>[D1][D2][D3]<br/>[D4][o_≤t]"]
    FT["causal transformer<br/>(ICRT-style)"]
    FA["a_t"]
    FN["attention weighs<br/>tokens implicitly ·<br/>no place to<br/>represent<br/>'D3 disagrees'"]
    FD --> FS
    FS --> FT --> FA
    FA ~~~ FN
  end

  subgraph OURS["This project"]
    direction TB
    O1["D1"]
    O2["D2"]
    O3["D3"]
    O4["D4"]
    E1["E_φ"]
    E2["E_φ"]
    E3["E_φ"]
    E4["E_φ"]
    Z1["z_1"]
    Z2["z_2"]
    Z3["z_3"]
    Z4["z_4"]
    DEC["intent decoders g_ψ,f<br/>(each reads one dim)"]
    TR["trust w_k,f<br/>per demo, per factor<br/>unnormalized"]
    RS["stated reason, e.g.<br/>'D3 rejected<br/>on destination'"]
    ZC["z_ctx =<br/>trust-weighted<br/>z_1..z_4"]
    OO["o_≤t"]
    PI["causal policy<br/>transformer π_θ"]
    OA["a_t"]
    LG["E_φ: one encoder,<br/>shared weights<br/>z_k = [c_k | s_k]<br/>c intent · s style"]
    O1 --> E1 --> Z1
    O2 --> E2 --> Z2
    O3 --> E3 --> Z3
    O4 --> E4 --> Z4
    Z1 --> DEC
    Z2 --> DEC
    Z3 --> DEC
    Z4 --> DEC
    DEC --> TR --> ZC --> PI --> OA
    TR --> RS
    OO --> PI
    Z4 ~~~ LG
  end

  FLAT ~~~ OURS

  class F1,F2,F4,O1,O2,O4 data
  class F3,O3,Z3 bad
  class FS,FT,FA,FN,OO,PI,OA,LG data
  class E1,E2,E3,E4,Z1,Z2,Z4,DEC,TR,ZC,RS ours

  classDef ours fill:#ede9fe,stroke:#6d28d9,color:#2e1065,stroke-width:2px
  classDef sup fill:#cffafe,stroke:#0e7490,color:#083344
  classDef bad fill:#fff1e5,stroke:#bc4c00,color:#3d1300
  classDef frozen fill:#eaeef2,stroke:#6e7781,color:#1f2328
  classDef open fill:#ffffff,stroke:#6e7781,color:#424a53,stroke-dasharray:5 4
  classDef data fill:#ffffff,stroke:#57606a,color:#1f2328
```

<sub>**Figure 3. Flat ICIL vs. this project.** The project replaces one pooled token sequence with per-demonstration latents, named intent factors and trust weights before the policy. The conflicting demonstration D3 (orange) can be followed through both designs.</sub>

| Component | What it does |
|---|---|
| **Shared encoder** E_φ | Encodes each demonstration **independently** (same weights for all). A pooled encoding would average conflict away before it could be detected. |
| **Factored latent** z_k = [c_k \| s_k] | A few **discrete intent dimensions** c_k (e.g. object, destination) plus **continuous style dimensions** s_k (speed, smoothness). |
| **Intent decoders** g_ψ,f | One small decoder per intent dimension. It sees *only* that dimension and is trained to predict the true factor, which gives each dimension a name. |
| **Trust** w_k,f | Per demonstration and **per factor**: low when the demonstration's decoded intent disagrees with the rest, and lowered by encoder uncertainty. **Unnormalized.** |
| **Context latent** z_ctx | The trust-weighted combination of the per-demonstration latents. |
| **Policy** π_θ | A causal transformer that reads z_ctx and the observation history and predicts the next action. |

**Input-side vs. output-side filtering.** Robust Instant Policy (RIP) generates
several candidate trajectories and combines them with a heavy-tailed Student's-t
distribution, so it filters on the **output** side. This project filters on the
**input** side, before conditioning, and can name the factor responsible.

---

## 5. Training

Training is **meta-training**: the model sees thousands of short episodes, each
with its own intent, and learns to read intent from context.

### 5.1 Building one training episode

```mermaid
flowchart TB
  G["Intent grid<br/>object ∈ {red, yellow} ×<br/>destination ∈ {blue, green}"]
  Y["sample true intent y*<br/>not the held-out combo<br/>(e.g. yellow → green),<br/>kept for the<br/>compositional test"]
  S["random scene layout<br/>task-ambiguous:<br/>every intent is possible"]
  X["scripted waypoint expert"]
  CD["K clean demos of y*"]
  N["inject during training too?<br/>not stated; likely needed<br/>so low-trust contexts<br/>are in-distribution"]

  subgraph INJ["corruption injector: replace a fraction ρ"]
    direction TB
    T1["conflicting<br/>same scene,<br/>other intent"]
    T2["irrelevant<br/>different scene"]
    T3["noisy<br/>y* + tremor,<br/>hesitation or<br/>failed grasp"]
  end

  subgraph R["one training episode"]
    TR["target rollout<br/>of y* (clean):<br/>(o_t, a*_t), t = 1..T"]
    CTX["context<br/>D_1..D_K<br/>possibly corrupted"]
    LB["per-demo labels y_k<br/>what each demo did<br/>(conflicting demo:<br/>its own intent)"]
    TG["corruption tags b_k<br/>for scoring; for<br/>trust training only<br/>if trust is learned"]
  end

  G --> Y
  Y --> X
  S --> X
  X --> TR
  X --> CD
  CD --> INJ
  N -.- INJ
  INJ --> CTX
  INJ --> LB
  INJ --> TG

  class G,Y,S,X,CD,CTX,TR data
  class T1,T2,T3 bad
  class LB,TG sup
  class N open
  class INJ bad

  classDef ours fill:#ede9fe,stroke:#6d28d9,color:#2e1065,stroke-width:2px
  classDef sup fill:#cffafe,stroke:#0e7490,color:#083344
  classDef bad fill:#fff1e5,stroke:#bc4c00,color:#3d1300
  classDef frozen fill:#eaeef2,stroke:#6e7781,color:#1f2328
  classDef open fill:#ffffff,stroke:#6e7781,color:#424a53,stroke-dasharray:5 4
  classDef data fill:#ffffff,stroke:#57606a,color:#1f2328
```

<sub>**Figure 4. Building one training episode.** Each episode pairs a (possibly corrupted) context with a clean target rollout of the true intent, plus labels the model never sees at test time. Which combination is held out is our reading of the proposal.</sub>

Each episode holds a context of K demonstrations, a target rollout of the true
intent, and labels. Two details matter:

- **Labels describe what each demonstration actually did.** A conflicting
  demonstration is labelled with *its own* (wrong) intent. The decoders learn to
  report what each demonstration meant, not the task's true intent; finding the
  true intent is the trust step's job.
- **One factor combination is held out** (e.g. yellow → green) and saved for the
  compositional test in [section 8](#8-causal-validation-is-the-reason-real).

### 5.2 One training step

```mermaid
flowchart TB
  N1["discrete dims kept<br/>differentiable, e.g.<br/>Gumbel-softmax /<br/>straight-through"]
  D["context demos D_1..D_K"]
  E["encoder E_φ (per demo)"]
  Z["z_k = [c_k | s_k]<br/>intent | style"]
  G["intent decoders g_ψ,f<br/>each reads only c_k,f"]
  YH["ŷ_k,f + confidence"]
  W["trust w_k,f"]
  ZC["z_ctx (trust-weighted)<br/>e.g. z_ctx,f =<br/>Σ_k w_k,f · z_k,f"]
  P["policy π_θ<br/>+ target obs. o_≤t<br/>(teacher forcing)"]
  LBC["L_BC: â_t vs expert a*_t<br/>(a*_t: target rollout)"]
  L["L = L_BC + λ·L_intent"]
  LI["L_intent: Σ cross-entropy<br/>(ŷ_k,f, y_k,f)"]
  YL["labels y_k,f<br/>training only;<br/>never a policy input"]
  N2["fallback only: L_cf<br/>overwrite c_f, imitate<br/>the expert's<br/>counterfactual action"]

  D --> E --> Z
  Z -->|"z_k"| ZC
  Z --> G --> YH --> W --> ZC --> P
  P -->|"â_t"| LBC
  LBC --> L
  YH --> LI
  YL --> LI
  LI --> L

  L -.->|"∇"| P
  L -.->|"∇ via z_ctx, trust"| E
  LI -.->|"∇"| G
  LI -.->|"∇ intent dims"| E
  N1 -.- E
  N2 -.- L

  class D,Z,YH data
  class E,G,W,ZC,P ours
  class YL,LBC,LI,L sup
  class N1,N2 open

  classDef ours fill:#ede9fe,stroke:#6d28d9,color:#2e1065,stroke-width:2px
  classDef sup fill:#cffafe,stroke:#0e7490,color:#083344
  classDef bad fill:#fff1e5,stroke:#bc4c00,color:#3d1300
  classDef frozen fill:#eaeef2,stroke:#6e7781,color:#1f2328
  classDef open fill:#ffffff,stroke:#6e7781,color:#424a53,stroke-dasharray:5 4
  classDef data fill:#ffffff,stroke:#57606a,color:#1f2328
```

<sub>**Figure 5. One training step.** Two losses train everything end to end. Labels reach only the intent loss, never the policy's input.</sub>

Two losses train everything end to end:

$$
\mathcal{L} \;=\; \underbrace{\sum_t \ell\big(\hat a_t,\; a^*_t\big)}_{\mathcal{L}_{\text{BC}}:\ \text{imitate the expert's next action}}
\;+\;\lambda\,\underbrace{\sum_{k}\sum_{f} \mathrm{CE}\big(\hat y_{k,f},\; y_{k,f}\big)}_{\mathcal{L}_{\text{intent}}:\ \text{name each intent dimension}}
$$

- $\hat a_t$ is the policy's predicted action and $a^*_t$ the expert's action
  from the target rollout (teacher forcing over the observation history).
- $\hat y_{k,f}$ is decoder $f$'s prediction for demonstration $k$, and
  $y_{k,f}$ its ground-truth label.
- **Labels touch only $\mathcal{L}_{\text{intent}}$.** They never enter the
  policy's input, which is why the deployed policy can run without them.
- Supervision guarantees the decoders read the dimensions accurately. It does
  **not** guarantee the policy *uses* them; [section 8](#8-causal-validation-is-the-reason-real)
  tests that separately.

---

## 6. Inference (deployment)

```mermaid
flowchart TB
  subgraph ONCE["Once per episode"]
    direction LR
    DM["K demos<br/>no labels ·<br/>quality<br/>unknown"]
    E["🔒 E_φ<br/>z_k per demo"]
    G["🔒 g_ψ,f"]
    TR["trust w_k,f<br/>(computed)"]
    DM --> E --> G --> TR
  end

  RS["stated reason<br/>(computed)"]
  ZC["z_ctx = trust-weighted z_k<br/>(computed once, cached)"]

  subgraph STEP["Every timestep t = 1..T"]
    direction LR
    SIM["simulator"]
    PI["🔒 π_θ<br/>conditioned on z_ctx<br/>+ history o_≤t"]
    SIM -->|"o_t"| PI
    PI -->|"a_t"| SIM
  end

  CT["causal test<br/>(eval only):<br/>overwrites one dim<br/>here, mid-rollout"]
  NB["nothing is updated:<br/>no labels · no loss ·<br/>no gradient"]

  ONCE --> RS
  ONCE --> ZC
  ZC -->|"read at every step"| STEP
  ZC ~~~ CT
  CT -.-> ZC
  ONCE ~~~ NB

  class DM,SIM,CT,NB data
  class E,G,PI frozen
  class TR,ZC,RS ours

  classDef ours fill:#ede9fe,stroke:#6d28d9,color:#2e1065,stroke-width:2px
  classDef sup fill:#cffafe,stroke:#0e7490,color:#083344
  classDef bad fill:#fff1e5,stroke:#bc4c00,color:#3d1300
  classDef frozen fill:#eaeef2,stroke:#6e7781,color:#1f2328
  classDef open fill:#ffffff,stroke:#6e7781,color:#424a53,stroke-dasharray:5 4
  classDef data fill:#ffffff,stroke:#57606a,color:#1f2328
```

<sub>**Figure 6. Deployment, one episode.** The context is encoded and trusted once per episode. Only the policy loops over timesteps, and nothing is updated. The causal test runs only during evaluation.</sub>

The demonstrations don't change during an episode, so the context is encoded and
trusted **once**. Only the policy loops over timesteps, and nothing is updated.

**Worked example.** There are four demonstrations and nobody tells the robot the
task. The numbers are illustrative.

| Step | What happens |
|---|---|
| 1. Encode | Each demonstration gets its own latent. D1 and D2 decode to *red → blue* with high confidence, D3 to *red → **green***, and D4 to *red → blue* with low confidence. |
| 2. Trust | **Destination:** three demonstrations say blue, so D3's destination trust drops to about 0 and D4's is lowered for uncertainty. **Object:** everyone says red, so D3 **keeps** its object trust. |
| 3. Combine | z_ctx is dominated by "red, blue". The total trust is high, so the context is believable. |
| 4. Act | Every timestep the policy reads z_ctx and the current observation and outputs the next action: reach for red, place it in blue. |
| 5. Explain | "I ignored demo 3's destination because it went to green and the other three went to blue. I down-weighted demo 4 because its execution was unclear." |

---

## 7. Trust, in detail

![Trust is set per demo and per factor from agreement and confidence; because it is not normalized, its total says how much to believe the context at all. Illustrative numbers; rule w = agreement x confidence.](docs/figures/trust-weights.svg)

<sub>**Figure 7. Trust, worked example.** Trust is set per demonstration and per factor from agreement and confidence. Because it isn't normalized, its total says how much to believe the context at all. Numbers are illustrative; panel 3 applies the softmax directly to the confidences to keep the comparison simple.</sub>

The proposal fixes *what* trust must do, not the formula. The figure uses one
simple rule to make that concrete:

$$
w_{k,f} = \text{agree}_{k,f} \times \text{conf}_{k,f},
\qquad
z_{\text{ctx},f} = \sum_{k} w_{k,f}\, z_{k,f}
$$

where $\text{agree}_{k,f} \in \{0, 1\}$ says whether demonstration $k$'s decoded
value for factor $f$ matches the rest of the context, and $\text{conf}_{k,f}$ is
the encoder's confidence.

- **Per factor, not per demonstration.** D3 is wrong about the destination but
  right about the object, so it still counts for the object.
- **Unnormalized.** A softmax forces the weights to sum to 1, so trust could only
  move *between* demonstrations, and an all-noisy context would look as
  trustworthy as a clean one. Without normalization, **the total trust is itself
  a confidence signal**, and the policy can doubt the whole context.
- **Readable.** Because each weight belongs to a named factor, a rejection comes
  out as a sentence, not a distance in an unnamed embedding space.

---

## 8. Causal validation: is the reason real?

A stated reason is only worth something if it is the actual cause. **Probing**
asks whether information *can be read* from the latent. Here the intent dimensions
are supervised, so probes are accurate by construction, and that proves nothing.
**Intervention** *writes* to the latent mid-rollout and checks that behaviour
follows.

![Probing only reads the latent; the causal test writes one dim mid-rollout and checks that the robot's path follows the edit.](docs/figures/intervention.svg)

<sub>**Figure 8. The causal test.** Probing only reads the latent. The causal test writes one dimension mid-rollout and checks that the robot's path follows the edit. The example carries the yellow block, so the edit produces yellow → green, a combination held out of training.</sub>

The test is set up to be falsifiable:

- **The pass criterion is fixed in advance:** the robot is redirected to the new
  target in a majority of rollouts.
- **It runs on held-out factor combinations** (e.g. yellow → green, never seen
  together in training). This checks that the causal structure **composes**.
- **Probe accuracy is reported only as a secondary diagnostic.**

```mermaid
flowchart TD
  M["Trained model (frozen)"]
  T["Overwrite one intent dim<br/>mid-rollout<br/>(held-out factor combos)"]
  Q1{"Redirected in a<br/>majority of rollouts?"}
  OK1["Claim holds:<br/>rejection reasons<br/>are causal"]
  CF["Retrain against<br/>counterfactual expert<br/>actions under<br/>overwritten dims"]
  Q2{"Re-test:<br/>majority<br/>redirected?"}
  OK2["Claim holds<br/>(after counterfactual<br/>training)"]
  NEG["Negative result:<br/>probe-based<br/>interpretability claims<br/>don't transfer to ICIL<br/>(fallback contribution)"]
  PR["Probe accuracy:<br/>secondary only<br/>(high by construction:<br/>the dims are supervised)"]

  M --> T
  T -->|"pass criterion<br/>fixed in advance"| Q1
  Q1 -->|"yes"| OK1
  Q1 -->|"no"| CF
  CF --> Q2
  Q2 -->|"yes"| OK2
  Q2 -->|"no"| NEG
  M -.->|"not evidence of use"| PR

  class M frozen
  class T,Q1,Q2,NEG,PR data
  class OK1,OK2 ours
  class CF sup

  classDef ours fill:#ede9fe,stroke:#6d28d9,color:#2e1065,stroke-width:2px
  classDef sup fill:#cffafe,stroke:#0e7490,color:#083344
  classDef bad fill:#fff1e5,stroke:#bc4c00,color:#3d1300
  classDef frozen fill:#eaeef2,stroke:#6e7781,color:#1f2328
  classDef open fill:#ffffff,stroke:#6e7781,color:#424a53,stroke-dasharray:5 4
  classDef data fill:#ffffff,stroke:#57606a,color:#1f2328
```

<sub>**Figure 9. Causal validation, decision flow.** The explanation counts only if overwriting a dimension redirects behaviour. The pass criterion is fixed in advance, and each failure has a fallback.</sub>

The known risk is **concept leakage**: bottleneck models often pass information
around the named dimensions, so the policy can get its answer elsewhere and ignore
the slot. The plan handles both outcomes. Counterfactual training is tried first.
If that also fails, the negative result is itself the contribution.

---

## 9. Evaluation plan

**Setup:** ManiSkill (fallback: Robosuite), a single simulated Franka arm,
low-dimensional state observations, and demonstrations from a scripted waypoint
expert with known intent labels and corruption injected at known rates.
Everything runs in simulation, where the ground-truth intent is known.

**Dataset: state only, no camera images.** The policy is given the actual poses
of the gripper, all four cubes and all four target zones directly, which keeps
the causal test free of perception errors. It sees every zone, never which one
is intended, so the intent can only come from the latent. `scripts/collect.py
--images` can still record camera videos if a camera-based policy is tried as a
stretch experiment.

### 9.1 Comparators

```mermaid
flowchart LR
  subgraph IN["given as input"]
    direction TB
    A["All K demos<br/>(incl. corrupted)"]
    C["Only clean demos<br/>(bad ones removed<br/>using true tags)"]
    T["True intent label"]
  end
  subgraph ME["method"]
    direction TB
    U["Ours<br/>(factored latents + trust)"]
    F["Flat ICIL<br/>(pools everything)"]
    OF["Oracle-filtered<br/>skips: spotting bad demos"]
    OI["Oracle-intent<br/>skips: inferring intent"]
  end
  subgraph MT["metrics"]
    direction TB
    AU["AUROC of trust weights<br/>vs corruption tags"]
    S["task success ·<br/>trajectory coherence"]
  end

  A --> U
  A --> F
  C --> OF
  T --> OI
  U --> AU
  U --> S
  F --> S
  OF --> S
  OI --> S

  class A bad
  class C,F,OF,OI,S data
  class T,AU sup
  class U ours

  classDef ours fill:#ede9fe,stroke:#6d28d9,color:#2e1065,stroke-width:2px
  classDef sup fill:#cffafe,stroke:#0e7490,color:#083344
  classDef bad fill:#fff1e5,stroke:#bc4c00,color:#3d1300
  classDef frozen fill:#eaeef2,stroke:#6e7781,color:#1f2328
  classDef open fill:#ffffff,stroke:#6e7781,color:#424a53,stroke-dasharray:5 4
  classDef data fill:#ffffff,stroke:#57606a,color:#1f2328
```

<sub>**Figure 10. What each comparator is given.** Each comparator removes one difficulty, so the gaps between them show which difficulty the method solves.</sub>

Each comparator removes one difficulty, so the gaps between them are the
informative numbers:

| Gap | What it measures |
|---|---|
| This project − flat ICIL | The value of factored latents and trust |
| Oracle-filtered − this project | How much of the filtering problem is still unsolved |
| Oracle-intent − oracle-filtered | The cost of inferring intent from demonstrations at all |

### 9.2 The robustness sweep

![The robustness sweep varies the fraction of bad demos per corruption type; below 1/2 the intent is identifiable, and the 1/2 split is a designed control where only coherence is informative. Design only, no results.](docs/figures/corruption-sweep.svg)

<sub>**Figure 11. The robustness sweep.** The fraction of bad demonstrations is swept separately for each corruption type. Below one half the intent is identifiable; the 50/50 split is a designed control where only coherence is informative. No results are drawn.</sub>

| Metric | Question it answers |
|---|---|
| **Task success** | Did the robot do the intended task? |
| **AUROC of trust weights** | Treating trust as a detector of corrupted demonstrations, how well does it rank bad below good? (1.0 is perfect, 0.5 is chance.) |
| **Trajectory coherence** | Did the robot cleanly complete *some* valid task? This separates choosing the wrong intent from averaging two intents. A rollout that fails to execute any task (e.g. drops the block) is also incoherent; averaging is the case of interest. |
| **Intervention success** | Does overwriting one intent dimension redirect behaviour? The primary explainability metric. |
| **Probe accuracy** | Can the intent be read from the latent? Secondary only. |

**Why the balanced split is a control, not a test.** With two "blue" and two
"green" demonstrations, no method can know which one you meant. The proposal
assumes corruption is a minority and reports the 50/50 split separately, where
success is capped near chance for everyone and coherence is the metric that still
says something. Strictly, this applies when the bad half shows a *different
intent* (conflicting demonstrations). A half-noisy context still agrees on the
intent, so for noisy demonstrations the 50/50 point tests execution robustness
instead (see [open questions](#11-open-design-questions)).

---

## 10. Risks and fallbacks

| Risk | What happens then |
|---|---|
| The latent is **named but unused**: probes succeed, intervention fails | Train the policy against **counterfactual expert actions** under an overwritten dimension. |
| Counterfactual training also fails | Report the **negative result**: probe-based interpretability claims don't transfer to ICIL. This becomes the fallback contribution. |
| The flat ICIL baseline already handles corrupted context well | The robustness claim collapses; **descope to the explainability result** alone. |
| Training all four factor combinations is too slow | Reduce to **one varying factor and a smaller context**, keeping both the rejection and intervention experiments. |

---

## 11. Open design questions

The proposal leaves these open. They are worth settling before implementation:

- **The factors themselves.** "All four factor combinations" implies two binary
  factors (perhaps object × destination), but the setup never names them.
- **Held-out combinations are thin.** With four combinations, a compositional test
  trains on three and tests on one.
- **Irrelevant demonstrations.** Factor disagreement catches conflicting
  demonstrations and uncertainty catches noisy ones, but it is unclear what flags
  a demonstration from a *different scene*. It might decode to the right factors.
- **Trust: rule or module?** A fixed rule (agreement × confidence) or a small
  learned network. Either way it runs at inference and is never trained per task.
- **How latents are combined.** A weighted sum, or every z_k as its own token
  with trust acting as a gate or an attention bias.
- **Where the intervention writes.** Into one demonstration's latent, or into
  z_ctx after weighting. The figures draw z_ctx.
- **The 50/50 control for noisy demonstrations.** Non-identifiability at a
  balanced split holds for conflicting demonstrations. A half-noisy context still
  agrees on the intent, so the protocol should say what that point measures for
  the noisy sweep.
- **Labels for irrelevant demonstrations.** A demonstration from a different scene
  has no obvious "true" value for this scene's factors, so it's unclear what the
  intent decoders should be trained to output for it.
- **Corruption during training.** Almost certainly needed. If the policy only ever
  saw fully trusted contexts, a low-trust context at test time would be
  out-of-distribution.
- **Behaviour under low total trust.** Stop, hedge, or something else.
- **Keeping discrete dimensions differentiable,** e.g. Gumbel-softmax or a
  straight-through estimator.
- **Context size K**, the loss weight λ, and the exact imitation loss.

---

## 12. Notation

| Symbol | Meaning |
|---|---|
| D_k, K | The k-th demonstration in the context; the number of demonstrations |
| o_t, a_t, a*_t | Observation, policy action and expert action at timestep t |
| E_φ | Shared per-demonstration encoder |
| z_k = [c_k \| s_k] | Latent of demonstration k: discrete intent part c_k, continuous style part s_k |
| f | An intent factor (e.g. object, destination) |
| g_ψ,f | Decoder for intent factor f; reads only c_k,f |
| ŷ_k,f, y_k,f | Decoded and ground-truth value of factor f for demonstration k |
| w_k,f | Trust in demonstration k on factor f (unnormalized) |
| z_ctx | Trust-weighted context latent |
| π_θ | Causal policy transformer |
| ρ | Fraction of corrupted demonstrations in the context |
| L_BC, L_intent, λ | Imitation loss, intent-label loss, and their weighting |

---

## 13. Related work

| Work | What it does | The gap this project targets |
|---|---|---|
| [ICRT](https://arxiv.org/abs/2408.15980) | ICIL as next-token prediction over concatenated trajectories with a causal transformer | Assumes a clean context; no representation in which two demonstrations disagree |
| [PEMIRL](https://arxiv.org/abs/1909.09314) | Meta-learns a probabilistic context variable to infer intent from one demonstration | The context variable is a black box: not factored, not named, not causally checked |
| [Robust Instant Policy](https://arxiv.org/abs/2506.15157) | Generates candidate trajectories in context and aggregates them with a Student's-t distribution | Filters the model's own outputs, not the input demonstrations, and can't explain a rejection |
| [Concept bottleneck models](https://arxiv.org/abs/2105.04289) | Shows bottleneck latents often leak information beyond their labels | Motivates making intervention, not probe accuracy, the main explainability metric |

---

## Setup

Needs Linux x86-64 and conda. From the repo root:

```bash
conda env create -f environment.yml
conda activate ilr_project
```

The simulator needs a Vulkan driver even in state-only mode, and it crashes if
`CUDA_VISIBLE_DEVICES` is empty and no CPU driver is selected. On a machine
without an NVIDIA GPU, or to keep the simulator off a busy GPU, install Mesa's
CPU driver (`libvulkan1` and `mesa-vulkan-drivers` on Ubuntu) and run:

```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
export CUDA_VISIBLE_DEVICES=
```

## Repository layout

| Path | Contents |
|---|---|
| [`environment.yml`](environment.yml) | Exact conda environment (see [Setup](#setup)) |
| [`training/`](training/) | Training pipeline: the model, rejection training and evaluation |
| [`paper/abstract/export/project_abstract.md`](paper/abstract/export/project_abstract.md) | The proposal in Markdown |
| [`paper/abstract/export/cs593irl_project_abstract.pdf`](paper/abstract/export/cs593irl_project_abstract.pdf) | The submitted extended abstract (PDF) |
| [`paper/abstract/ReadingReport_Template.tex`](paper/abstract/ReadingReport_Template.tex) | LaTeX source of the abstract (IEEEtran), with [`Reference.bib`](paper/abstract/Reference.bib) |
| [`docs/figures/`](docs/figures/) | SVG figures used in this README. The flow diagrams are Mermaid blocks inside this file, so you can edit them as text. |
