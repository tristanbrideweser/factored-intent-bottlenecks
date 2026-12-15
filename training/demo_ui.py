import argparse
import json
import queue
import random
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

import ilr_env
from ilr_env.expert import PHASE_INDEX, ExpertConfig, ScriptedExpert, ee_pose_action
from ilr_env.frames import obs_to_base
from ilr_env.intents import CUBE_NAMES, CUBE_RGBA, HELD_OUT, NUM_CUBES, NUM_ZONES, ZONE_NAMES, ZONE_RGBA, Intent
from ilr_env.intervention import carried_fraction
from ilr_env.layout import Layout, LayoutConfig, _in_region, _sample_point, sample_layout
from ilr_env.noise import NoisyExpert, sample_noise_plan
from ilr_env.style import sample_limits

from .custom_context import PATH_COLORS, Filmed, plot_paths
from .data import action_targets, demo_tokens
from .evaluate import ContextPolicy
from .model import INTENT_SIZES, load_model, stated_reasons
from .record_example import AFTER_OUTCOME, VIDEO_FPS

REPO = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("demo_ui.html")
CONFIG = LayoutConfig()
CONTEXT = 4
TRIES = 5
BAD_KINDS = ("wrong zone", "wrong cube", "sloppy")
SCENES = ("random", "same")
SWITCH_AT = 0.5


def check_picks(cube_xy: np.ndarray, zone_xy: np.ndarray, new_xy: np.ndarray | None = None) -> str | None:
    if not _in_region(cube_xy, CONFIG):
        return "the cube is outside the reachable area"
    if not _in_region(zone_xy, CONFIG):
        return "the zone is outside the reachable area"
    if np.linalg.norm(cube_xy - zone_xy) < CONFIG.min_zone_cube:
        return f"the cube and the zone must be at least {CONFIG.min_zone_cube * 100:.1f} cm apart"
    if new_xy is not None:
        if not _in_region(new_xy, CONFIG):
            return "the new zone is outside the reachable area"
        if np.linalg.norm(new_xy - zone_xy) < CONFIG.min_zone_zone:
            return f"the two zones must be at least {CONFIG.min_zone_zone * 100:.1f} cm apart"
        if np.linalg.norm(new_xy - cube_xy) < CONFIG.min_zone_cube:
            return f"the cube and the new zone must be at least {CONFIG.min_zone_cube * 100:.1f} cm apart"
    return None


def scene_with(fixed_cubes: dict[int, np.ndarray], fixed_zones: dict[int, np.ndarray],
               rng: np.random.RandomState) -> Layout:
    for _ in range(CONFIG.max_restarts):
        zones = dict(fixed_zones)
        for j in range(NUM_ZONES):
            if j in fixed_zones:
                continue
            xy = _sample_point(rng, CONFIG, [*zones.values(), *fixed_cubes.values()],
                               [CONFIG.min_zone_zone] * len(zones) + [CONFIG.min_zone_cube] * len(fixed_cubes))
            if xy is None:
                break
            zones[j] = xy
        else:
            cubes = dict(fixed_cubes)
            for i in range(NUM_CUBES):
                if i in fixed_cubes:
                    continue
                xy = _sample_point(rng, CONFIG, [*zones.values(), *cubes.values()],
                                   [CONFIG.min_zone_cube] * NUM_ZONES + [CONFIG.min_cube_cube] * len(cubes))
                if xy is None:
                    break
                cubes[i] = xy
            else:
                yaw = rng.uniform(-np.pi / 4, np.pi / 4, size=NUM_CUBES)
                return Layout(np.stack([cubes[i] for i in range(NUM_CUBES)]), yaw,
                              np.stack([zones[j] for j in range(NUM_ZONES)]))
    raise ValueError("couldn't fit the other cubes and zones around your picks; move them toward the middle")


def parse_request(body: dict) -> dict:
    request = {
        "cube": CUBE_NAMES.index(body["cube"]),
        "zone": ZONE_NAMES.index(body["zone"]),
        "cube_xy": np.array([float(v) for v in body["cube_xy"]]),
        "zone_xy": np.array([float(v) for v in body["zone_xy"]]),
        "corrupted": int(body["corrupted"]),
        "kind": body["kind"],
        "scenes": body["scenes"],
        "seed": int(body["seed"]) if body.get("seed") not in (None, "") else random.randrange(1_000_000),
    }
    if request["cube_xy"].shape != (2,) or request["zone_xy"].shape != (2,):
        raise ValueError("positions need x and y")
    if not 0 <= request["corrupted"] <= CONTEXT:
        raise ValueError(f"corrupted demos must be between 0 and {CONTEXT}")
    if request["kind"] not in BAD_KINDS or request["scenes"] not in SCENES:
        raise ValueError("unknown corruption type or scene option")
    switch = body.get("switch")
    request["switch"] = None
    if switch:
        request["switch"] = {"zone": ZONE_NAMES.index(switch["zone"]),
                             "zone_xy": np.array([float(v) for v in switch["zone_xy"]])}
        if request["switch"]["zone"] == request["zone"]:
            raise ValueError("the new zone must differ from the target zone")
    problem = check_picks(request["cube_xy"], request["zone_xy"],
                          request["switch"]["zone_xy"] if request["switch"] else None)
    if problem:
        raise ValueError(problem)
    return request


class Runner:
    def __init__(self, checkpoint: Path, device: str, out_root: Path, max_steps: int):
        self.checkpoint, self.device, self.out_root, self.max_steps = checkpoint, device, out_root, max_steps
        self.jobs: dict[str, dict] = {}
        self.queue: queue.Queue = queue.Queue()
        self.ready, self.startup_error = False, None
        threading.Thread(target=self.loop, daemon=True).start()

    def busy(self) -> bool:
        return any(job["state"] in ("queued", "running") for job in self.jobs.values())

    def submit(self, request: dict) -> str:
        job_id = time.strftime("%Y%m%d-%H%M%S") + f"-{request['seed']}"
        self.jobs[job_id] = {"state": "queued", "log": ["waiting for the simulator"], "result": None, "error": None}
        self.queue.put((job_id, request))
        return job_id

    def log(self, job: dict, line: str) -> None:
        job["log"].append(line)
        print(line, flush=True)

    def loop(self) -> None:
        try:
            saved = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
            self.model = load_model(saved).to(self.device)
            self.env = Filmed(gym.make(ilr_env.ENV_ID, obs_mode="state", control_mode="pd_ee_pose",
                                       intent_split="all", render_mode="rgb_array", max_episode_steps=1500), "all")
            self.ready = True
            print(f"model and simulator ready ({self.checkpoint}, step {saved['step']})", flush=True)
        except Exception as error:
            self.startup_error = f"{type(error).__name__}: {error}"
            traceback.print_exc()
            return
        while True:
            job_id, request = self.queue.get()
            job = self.jobs[job_id]
            job["state"] = "running"
            try:
                job["result"] = self.run(job_id, job, request)
                job["state"] = "done"
            except Exception as error:
                job["error"] = f"{type(error).__name__}: {error}"
                job["state"] = "error"
                traceback.print_exc()

    def record_demo(self, out: Path, k: int, label: str, intent: Intent, sloppy: bool, layout: Layout,
                    seed: int) -> tuple:
        for attempt in range(TRIES):
            demo_seed = seed * 100 + 10 * k + attempt
            rng = np.random.RandomState(demo_seed % 2**32)
            config = ExpertConfig(limits=sample_limits(rng))
            video = out / f"demo_{k + 1}.mp4"
            try:
                with imageio.get_writer(video, fps=VIDEO_FPS, codec="libx264", macro_block_size=1) as writer:
                    self.env.film(writer, [f"demo {k + 1} of {CONTEXT}  [{label}]  {intent}"])
                    self.env.reset(seed=demo_seed, options={"layout": layout.to_dict(), "intent": intent.name})
                    expert = (NoisyExpert(self.env, sample_noise_plan(rng, 50.0), config) if sloppy
                              else ScriptedExpert(self.env, config))
                    rollout = expert.run()
            except ValueError:
                rollout = None
            finally:
                self.env.film(None, [])
            if rollout is not None and rollout.usable:
                return rollout, video
        raise RuntimeError(f"the expert couldn't record demo {k + 1} in {TRIES} tries")

    def run(self, job_id: str, job: dict, request: dict) -> dict:
        seed = request["seed"]
        rng = np.random.RandomState(seed)
        intent = Intent(request["cube"], request["zone"])
        switch = request["switch"]
        fixed_zones = {intent.zone: request["zone_xy"]}
        if switch:
            fixed_zones[switch["zone"]] = switch["zone_xy"]
        scene = scene_with({intent.cube: request["cube_xy"]}, fixed_zones, rng)
        good = CONTEXT - request["corrupted"]
        plans = []
        for k in range(CONTEXT):
            if k < good:
                plans.append(("good", intent, False))
            elif request["kind"] == "wrong zone":
                zone = int(rng.choice([z for z in range(NUM_ZONES) if z != intent.zone]))
                plans.append(("bad: wrong zone", Intent(intent.cube, zone), False))
            elif request["kind"] == "wrong cube":
                cube = int(rng.choice([c for c in range(NUM_CUBES) if c != intent.cube]))
                plans.append(("bad: wrong cube", Intent(cube, intent.zone), False))
            else:
                plans.append(("bad: sloppy", intent, True))
        layouts = [scene if request["scenes"] == "same" else sample_layout(rng) for _ in range(CONTEXT)]

        out = self.out_root / job_id
        out.mkdir(parents=True, exist_ok=True)
        demos, tokens = [], []
        for k, ((label, demo_intent, sloppy), layout) in enumerate(zip(plans, layouts)):
            self.log(job, f"recording demo {k + 1} of {CONTEXT} ({label}, {demo_intent})")
            rollout, video = self.record_demo(out, k, label, demo_intent, sloppy, layout, seed)
            base = obs_to_base(rollout.obs)
            tokens.append(demo_tokens(base, action_targets(base, rollout.actions)))
            demos.append({"index": k + 1, "label": label, "good": label == "good", "intent": demo_intent.name,
                          "steps": rollout.num_steps, "video": video.name, "layout": layout,
                          "path": rollout.obs[:, 18:20], "noise": [e["type"] for e in rollout.noise_events],
                          "phases": [PHASE_INDEX[p] for p in rollout.phases]})

        self.log(job, "running the model in your scene")
        model, env = self.model, self.env
        policy = ContextPolicy(model, self.device)
        policy.use_context({"context_tokens": np.stack(tokens)})
        policy.reset()
        obs, _ = env.reset(seed=seed + 999, options={"layout": scene.to_dict(), "intent": intent.name})
        latent = {"source": intent.cube, "destination": intent.zone}
        position, yaw, gripper = policy.act(obs[0].cpu().numpy(), latent)
        encoded, chosen = policy.encoded, model.picked(policy.context)
        picked = f"{CUBE_NAMES[int(chosen['source'][0])]}->{ZONE_NAMES[int(chosen['destination'][0])]}"
        reasons = [reason.split(": ", 1)[1] for reason in stated_reasons(encoded)]
        for k, demo in enumerate(demos):
            demo["trust"] = {name: round(float(encoded.trust[name][0, k]), 3) for name in INTENT_SIZES}
            demo["reason"] = reasons[k]

        lines = [f"model picks {picked}   (target {intent})"]
        if switch:
            lines.append(f"mid-way test: the target zone switches to {ZONE_NAMES[switch['zone']]} "
                         f"halfway through the carry (not yet)")
        lines += [f"demo {d['index']} [{d['label']}] {d['intent']:<15} trust cube {d['trust']['source']:.2f}  "
                  f"zone {d['trust']['destination']:.2f}  -> {d['reason']}" for d in demos]
        start = obs_to_base(obs[0].cpu().numpy())
        start_xy, zone_xy = start.cube_pos[0, intent.cube, :2], start.zone_pos[0, intent.zone]
        video = out / "model_rollout.mp4"
        success_step = settled_step = switch_step = None
        picked_after = None
        cube_column = slice(25 + 7 * intent.cube, 28 + 7 * intent.cube)
        cube_track = [obs[0, cube_column].cpu().numpy()]
        with imageio.get_writer(video, fps=VIDEO_FPS, codec="libx264", macro_block_size=1) as writer:
            env.film(writer, lines)
            env._frame(obs)
            for step in range(self.max_steps):
                if step:
                    cube_track.append(obs[0, cube_column].cpu().numpy())
                if step:
                    state = obs[0].cpu().numpy()
                    if switch and switch_step is None and \
                            carried_fraction(state, intent.cube, start_xy, zone_xy) >= SWITCH_AT:
                        latent["destination"], switch_step = switch["zone"], step
                        lines[1] = f"mid-way test: target zone switched to {ZONE_NAMES[switch['zone']]} at step {step}"
                        self.log(job, f"switched the target zone to {ZONE_NAMES[switch['zone']]} at step {step}")
                    position, yaw, gripper = policy.act(state, latent)
                    if switch_step == step:
                        picked_after = ZONE_NAMES[int(model.picked(policy.context)["destination"][0])]
                obs, _, _, _, info = env.step(torch.from_numpy(ee_pose_action(position, yaw, gripper))[None])
                if step % 100 == 0:
                    job["log"][-1] = f"running the model in your scene: step {step} of at most {self.max_steps}"
                if success_step is None and bool(info["success"][0]):
                    success_step = step
                if settled_step is None and bool(info["coherent"][0]):
                    settled_step = step
                decided = success_step if success_step is not None else settled_step
                if decided is not None and step >= decided + AFTER_OUTCOME:
                    break
        cube_track.append(obs[0, cube_column].cpu().numpy())
        model_path = np.asarray(env.path)
        env.film(None, [])

        zone = int(info["placed_zone"][0, intent.cube])
        ended = f"{ZONE_NAMES[zone]} zone" if zone >= 0 else "no zone"
        cube_name = CUBE_NAMES[intent.cube]
        if switch:
            new = ZONE_NAMES[switch["zone"]]
            if switch_step is None:
                verdict = "never carried"
                outcome = f"never carried: the {cube_name} cube never got halfway, so the switch never happened"
            elif not bool(info["coherent"][0]) or zone < 0:
                verdict = "failed"
                outcome = f"failed after the switch: the {cube_name} cube ended on {ended}"
            elif zone == switch["zone"]:
                verdict = "redirected"
                outcome = f"redirected: the {cube_name} cube ended on the new {new} zone (switch at step {switch_step})"
            elif zone == intent.zone:
                verdict = "not redirected"
                outcome = f"not redirected: it went to the original {ZONE_NAMES[intent.zone]} zone"
            else:
                verdict = "other zone"
                outcome = f"wrong zone: the {cube_name} cube ended on {ended}"
            succeeded = verdict == "redirected"
        else:
            verdict = "success" if success_step is not None else "failed"
            succeeded = success_step is not None
            outcome = (f"success at step {success_step} ({success_step / 50:.1f} s)" if succeeded
                       else f"failed: the {cube_name} cube ended on {ended}")
        self.log(job, f"model: {outcome}")

        demo_lines = [(d["path"], f"demo {d['index']}: {d['label']} ({d['intent']})", color, False)
                      for d, color in zip(demos, PATH_COLORS)]
        model_line = (model_path, f"model ({intent}): {verdict}", "black", True)
        if request["scenes"] == "same":
            panels = [("your scene: demos and model", scene, demo_lines + [model_line])]
        else:
            panels = [(f"demo {d['index']} scene", d["layout"], [line]) for d, line in zip(demos, demo_lines)]
            panels.append(("your scene: model", scene, [model_line]))
        plot_paths(out / "paths_top_down.png", panels)

        files = f"/files/{job_id}"
        result = {
            "seed": seed, "target": intent.name, "held_out": intent.held_out, "picked": picked,
            "picked_right": picked == intent.name, "success": succeeded, "outcome": outcome,
            "switch": {"zone": ZONE_NAMES[switch["zone"]], "step": switch_step, "picked_after": picked_after,
                       "verdict": verdict} if switch else None,
            "scene": scene.to_dict(), "rollout_video": f"{files}/{video.name}", "paths": f"{files}/paths_top_down.png",
            "demos": [{"index": d["index"], "label": d["label"], "good": d["good"], "intent": d["intent"],
                       "steps": d["steps"], "trust": d["trust"], "reason": d["reason"], "noise": d["noise"],
                       "video": f"{files}/{d['video']}"} for d in demos],
        }
        trace = {
            "target_cube": intent.cube, "target_zone": intent.zone, "switch_zone": switch["zone"] if switch else None,
            "demos": [{"layout": d["layout"].to_dict(), "path": d["path"], "phases": d["phases"],
                       "cube": Intent.parse(d["intent"]).cube, "zone": Intent.parse(d["intent"]).zone, "good": d["good"]}
                      for d in demos],
            "model": {"layout": scene.to_dict(), "path": model_path, "cube": np.asarray(cube_track),
                      "switch_step": switch_step, "settled_step": settled_step, "success_step": success_step},
        }
        saved = {**result, "request": request, "checkpoint": str(self.checkpoint), "trace": trace}
        (out / "summary.json").write_text(json.dumps(saved, indent=2, default=lambda v: v.tolist()))
        return result


def css(rgba) -> str:
    return "rgb({}, {}, {})".format(*(round(255 * c) for c in rgba[:3]))


def make_handler(runner: Runner):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def reply_json(self, status: int, data: dict) -> None:
            self.reply(status, json.dumps(data).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/info":
                self.reply_json(200, {
                    "ready": runner.ready, "error": runner.startup_error, "busy": runner.busy(),
                    "checkpoint": str(runner.checkpoint), "context": CONTEXT, "bad_kinds": BAD_KINDS,
                    "cubes": [{"name": n, "color": css(c)} for n, c in zip(CUBE_NAMES, CUBE_RGBA)],
                    "zones": [{"name": n, "color": css(c)} for n, c in zip(ZONE_NAMES, ZONE_RGBA)],
                    "held_out": [[CUBE_NAMES[c], ZONE_NAMES[z]] for c, z in sorted(HELD_OUT)],
                    "region": {"x": CONFIG.x_range, "y": CONFIG.y_range, "base": CONFIG.robot_base_xy,
                               "reach": CONFIG.reach_range, "min_gap": CONFIG.min_zone_cube,
                               "min_zone_gap": CONFIG.min_zone_zone,
                               "cube_half": CONFIG.cube_half_size, "zone_half": CONFIG.zone_half_size},
                })
            elif url.path == "/status":
                job = runner.jobs.get(parse_qs(url.query).get("job", [""])[0])
                if job is None:
                    self.reply_json(404, {"error": "unknown run"})
                else:
                    self.reply_json(200, {"state": job["state"], "log": job["log"][-1],
                                          "result": job["result"], "error": job["error"]})
            elif url.path.startswith("/files/"):
                path = (runner.out_root / url.path[len("/files/"):]).resolve()
                kinds = {".mp4": "video/mp4", ".png": "image/png", ".json": "application/json"}
                if runner.out_root.resolve() not in path.parents or not path.is_file() or path.suffix not in kinds:
                    self.reply_json(404, {"error": "not found"})
                else:
                    self.reply(200, path.read_bytes(), kinds[path.suffix])
            else:
                self.reply_json(404, {"error": "not found"})

        def do_POST(self):
            if urlparse(self.path).path != "/run":
                self.reply_json(404, {"error": "not found"})
                return
            if not runner.ready:
                self.reply_json(503, {"error": runner.startup_error or "the simulator is still starting"})
                return
            if runner.busy():
                self.reply_json(409, {"error": "a run is already going; wait for it to finish"})
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                request = parse_request(body)
            except (KeyError, ValueError, TypeError) as error:
                self.reply_json(400, {"error": str(error)})
                return
            self.reply_json(200, {"job": runner.submit(request)})

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Pick a cube start and a target zone, build a 4-demo context "
                                                 "with some demos corrupted, and watch the model act on it.")
    parser.add_argument("checkpoint", type=Path, nargs="?", default=REPO / "outputs/training/factored/best.pt")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--out", type=Path, default=REPO / "outputs/ui")
    parser.add_argument("--max-steps", type=int, default=1200, help="the model's rollout limit (50 Hz)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runner = Runner(args.checkpoint, args.device, args.out, args.max_steps)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(runner))
    print(f"open http://localhost:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
