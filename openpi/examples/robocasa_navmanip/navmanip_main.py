"""Runner for the Nav + Manip benchmark (see navmanip_tasks.py).

Two-phase rollout per episode:

  Phase 1 - NAVIGATION:  the navigation model receives the ground-truth goal point
            (a pose in front of the target fixture) and a "find <fixture>" text
            instruction, and drives the robot's base toward the fixture.
  Phase 2 - MANIPULATION: the manipulation model receives a text subtask
            ("open the fridge door" / "pick up the bowl") and executes it.

The two models are pluggable via `nav_model_step` and `manip_model_step` below.
By DEFAULT both call the existing pi05 policy server (so this runs end-to-end out of
the box); replace the two functions with your own navigation / manipulation models.

Phase switch is configurable (--args.switch_mode):
  gt    : switch when the robot reaches the GT goal point (env._check_nav_success())
  model : switch when the navigation model returns done=True
  both  : switch on either condition

We report navigation success (reached GT goal) AND manipulation success per task.
"""

import collections
import dataclasses
import json
import logging
import os
import pathlib
import shutil
import tempfile
from datetime import datetime

import cv2
import imageio
import numpy as np
import tyro
import gymnasium as gym

from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy

from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
from robocasa.utils.env_utils import convert_action

# Importing this registers the navmanip gym envs and the "navmanip" task set.
import navmanip_tasks  # noqa: F401


@dataclasses.dataclass
class Args:
    # Policy server
    host: str = "127.0.0.1"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    # Benchmark
    split: str = "target"
    task_set: str = "navmanip"
    num_trials: int = 10  # rollouts per task

    # Two-phase budgets (we do NOT use dataset horizons; these names aren't registered)
    nav_budget: int = 800      # max env steps for the navigation phase
    manip_budget: int = 3000   # max env steps for the manipulation phase (3x)
    switch_mode: str = "gt"    # "gt" | "model" | "both"
    log_every: int = 25        # write a nav-progress line to the episode log every N steps

    # Navigation backend:
    #   "pi05"        -> the manipulation VLA also drives navigation (driven by the
    #                    natural-language nav instruction). Same spawn/setting as below;
    #                    this is the "pi0.5 does everything" baseline.
    #   "logoplanner" -> NavDP point-goal nav model for the nav phase.
    nav_backend: str = "pi05"
    logo_host: str = "127.0.0.1"
    logo_port: int = 9000
    logo_stop_threshold: float = -3.0

    # IO
    log_dir: str = None
    save_video: bool = True
    seed: int = 42

    # Parallel sharding across workers
    num_workers: int = 1
    worker_index: int = 0


# ---------------------------------------------------------------------------
# Default policy controller (pi05 VLA via the websocket policy server).
# ---------------------------------------------------------------------------
class VLAController:
    """Chunked-action controller around the pi05 policy server.

    Caches an action chunk and replans every `replan_steps` steps, exactly like
    the original examples/robocasa/main.py loop. `act(obs, prompt)` returns ONE
    flat action; the chunk is flushed whenever the text prompt changes.
    """

    def __init__(self, client, resize_size, replan_steps):
        self.client = client
        self.resize_size = resize_size
        self.replan_steps = replan_steps
        self._plan = collections.deque()
        self._prompt = None

    def reset(self):
        self._plan.clear()
        self._prompt = None

    @staticmethod
    def _build_element(obs, prompt, resize_size):
        def prep(key):
            return image_tools.convert_to_uint8(
                image_tools.resize_with_pad(
                    np.ascontiguousarray(obs[key]), resize_size, resize_size
                )
            )

        state = np.concatenate(
            (
                obs["state.end_effector_position_relative"],
                obs["state.end_effector_rotation_relative"],
                obs["state.base_position"],
                obs["state.base_rotation"],
                obs["state.gripper_qpos"],
            ),
            axis=0,
        )
        return {
            "observation/image": prep("video.robot0_agentview_left"),
            "observation/wrist_image": prep("video.robot0_eye_in_hand"),
            "observation/right_image": prep("video.robot0_agentview_right"),
            "observation/state": state,
            "prompt": prompt,
        }

    def act(self, obs, prompt):
        if prompt != self._prompt:
            self._plan.clear()
            self._prompt = prompt
        if not self._plan:
            element = self._build_element(obs, prompt, self.resize_size)
            chunk = self.client.infer(element)["actions"]
            assert len(chunk) >= self.replan_steps, (
                f"policy returned {len(chunk)} < replan_steps={self.replan_steps}"
            )
            self._plan.extend(chunk[: self.replan_steps])
        return self._plan.popleft()


# ===========================================================================
# PLUGGABLE MODEL HOOKS  --  replace the bodies with your own models.
# ===========================================================================
def nav_model_step(controller, obs, goal_point, goal_yaw, nav_text):
    """Navigation model. Inputs available to you:
        goal_point: np.array([x, y, z]) ground-truth point in front of the fixture
        goal_yaw  : float, target base yaw (radians)
        nav_text  : str, e.g. "find the fridge"
        obs       : full observation dict (3 camera views + robot state)
    Returns: (action: np.ndarray[12], done: bool)

    TODO: replace with YOUR navigation model. Default = pi05 VLA driven by nav_text.
    """
    return controller.act(obs, nav_text), False


def manip_model_step(controller, obs, subtask):
    """Manipulation model. Input: text `subtask` (+ obs). Returns action np.ndarray[12].

    TODO: replace with YOUR manipulation model. Default = pi05 VLA driven by subtask.
    """
    return controller.act(obs, subtask)


# ---------------------------------------------------------------------------
def _should_switch(switch_mode, gt_reached, model_done):
    if switch_mode == "gt":
        return gt_reached
    if switch_mode == "model":
        return model_done
    if switch_mode == "both":
        return gt_reached or model_done
    raise ValueError(f"Unknown switch_mode: {switch_mode}")


def _overlay(frame, lines):
    frame = np.ascontiguousarray(frame)
    y = 22
    for ln in lines:
        cv2.putText(frame, ln, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0), 1, cv2.LINE_AA)
        y += 20
    return frame


def _save_video(frames, path):
    if not frames:
        return
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        imageio.mimwrite(tmp_path, frames, fps=20, quality=8)
        shutil.copy2(tmp_path, str(path))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _robot_base_pose(unwrapped):
    """Ground-truth robot base (x, y, yaw) read from the sim body that
    _check_nav_success() uses ('mobilebase0_base')."""
    import robosuite.utils.transform_utils as T
    bid = unwrapped.sim.model.body_name2id("mobilebase0_base")
    pos = np.array(unwrapped.sim.data.body_xpos[bid], dtype=float)
    euler = T.mat2euler(np.array(unwrapped.sim.data.body_xmat[bid]).reshape(3, 3))
    return pos[:2], float(euler[2])


def _relative_goal_xy(base_xy, base_yaw, goal_xy):
    """Goal in the robot frame: x forward, y left (what a nav model receives)."""
    d = np.asarray(goal_xy, float) - np.asarray(base_xy, float)
    c, s = np.cos(-base_yaw), np.sin(-base_yaw)
    return float(c * d[0] - s * d[1]), float(s * d[0] + c * d[1])


class _EpLogger:
    """Writes a per-episode text log under the episode's log dir AND mirrors to root logging."""

    def __init__(self, path, tag):
        self.path = path
        self.tag = tag
        self._fh = open(path, "w")

    def log(self, msg):
        line = f"[{self.tag}] {msg}"
        self._fh.write(line + "\n")
        self._fh.flush()
        logging.info(line)

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass


def eval_env(env_name, args, client):
    now = datetime.now().strftime("%Y-%m-%d-%H-%M")
    log_path = f"{args.log_dir}/navmanip/{args.split}/{env_name}/{now}"

    # skip if already done
    for _root, _dirs, files in os.walk(os.path.dirname(log_path)):
        if "stats.json" in files:
            logging.info(f"{env_name}: stats exists, skipping.")
            return
    pathlib.Path(log_path).mkdir(parents=True, exist_ok=True)

    use_logo = args.nav_backend == "logoplanner"
    # LoGoPlanner needs RGBD -> enable depth rendering on the agentview cameras.
    make_kwargs = {"camera_depths": True} if use_logo else {}
    env = gym.make(f"robocasa/{env_name}", split=args.split, seed=args.seed, **make_kwargs)
    controller = VLAController(client, args.resize_size, args.replan_steps)

    logo_nav = None
    if use_logo:
        from logoplanner_nav import LogoPlannerNav
        logo_nav = LogoPlannerNav(
            env.unwrapped,
            host=args.logo_host,
            port=args.logo_port,
            stop_threshold=args.logo_stop_threshold,
        )

    nav_succ = manip_succ = 0
    episodes = []

    for ep in range(args.num_trials):
        episode_seed = args.seed + ep
        obs, info = env.reset(seed=episode_seed)
        u = env.unwrapped
        meta = u.get_navmanip_meta()
        goal_point = np.array(meta["nav_goal_pos"], dtype=float)
        goal_yaw = float(meta["nav_goal_ori_yaw"])
        nav_text = meta["nav_instruction"]
        subtask = meta["manip_instruction"]
        # Instruction actually given to the NAV phase. The pi0.5 VLA was not trained on
        # "find x" prompts, so when it drives navigation we give it the SAME manip-style
        # instruction as the manip phase ("pick up x" / "open x"). A dedicated point-goal
        # nav model (logoplanner) ignores text, so this only matters for nav_backend=pi05.
        nav_prompt = subtask if args.nav_backend == "pi05" else nav_text

        elog = _EpLogger(os.path.join(log_path, f"episode_{ep}.log"), f"{env_name} ep{ep}")

        # ---- initial-condition diagnostics (robot spawn vs. GT goal) ----
        spawn_xy, spawn_yaw = _robot_base_pose(u)
        rel_gx, rel_gy = _relative_goal_xy(spawn_xy, spawn_yaw, goal_point[:2])
        euclid0 = float(np.linalg.norm(goal_point[:2] - spawn_xy))
        manip_pre = bool(u._check_manip_success())     # should be False at reset
        nav_at0 = bool(u._check_nav_success())          # should be False (robot is far)

        elog.log(f"seed={episode_seed}")
        elog.log(f"start_fixture     = {meta['start_fixture']}")
        elog.log(f"nav_target        = {meta['nav_target_fixture']} ({meta['nav_target_class']})")
        elog.log(f"robot_spawn(world)= pos=({spawn_xy[0]:.3f}, {spawn_xy[1]:.3f}) yaw={spawn_yaw:.3f}")
        elog.log(f"GT_goal(world)    = pos=({goal_point[0]:.3f}, {goal_point[1]:.3f}) yaw={goal_yaw:.3f}")
        elog.log(f"euclid start->goal= {euclid0:.3f} m")
        elog.log(f"goal_in_robotframe= (fwd={rel_gx:.3f}, left={rel_gy:.3f})  <- given to nav model")
        elog.log(f"nav_instruction   = '{nav_text}'")
        elog.log(f"nav_prompt(given) = '{nav_prompt}'  (backend={args.nav_backend})")
        elog.log(f"manip_instruction = '{subtask}'")
        elog.log(f"nav_success@reset = {nav_at0}  (expect False; True => robot spawned AT goal / not teleported)")
        elog.log(f"manip_success@reset = {manip_pre}  (expect False; True => target pre-satisfied, e.g. door already open)")
        if nav_at0:
            elog.log("WARNING: robot already at GT goal on reset -> navigation will not trigger (problem #1).")
        if manip_pre:
            elog.log("WARNING: manip success already True before any manip action -> setup did not reset target (problem #2).")

        controller.reset()
        if logo_nav is not None:
            logo_nav.reset()
        frames = []
        nav_reached = False

        def record(phase):
            if not args.save_video:
                return
            if t % 2 != 0:
                return
            img = np.ascontiguousarray(image_tools.convert_to_uint8(env.render()))
            # Overlay the nav model's planned trajectory (green) + GT goal (red dot).
            if logo_nav is not None and phase == "NAV":
                img = logo_nav.draw_trajectory(img, goal_point)
                extra = [f"mode={logo_nav.last_mode}"]
            else:
                extra = []
            prompt_line = nav_prompt if phase == "NAV" else subtask
            frames.append(_overlay(img, [f"[{phase}]", prompt_line] + extra))

        # ---------- Phase 1: navigation ----------
        switch_reason = "nav_budget_exhausted"
        nav_steps = 0
        for t in range(args.nav_budget):
            if logo_nav is not None:
                action, model_done = logo_nav.step(obs, goal_point, goal_yaw, nav_prompt)
            else:
                action, model_done = nav_model_step(
                    controller, obs, goal_point, goal_yaw, nav_prompt
                )
            obs, _r, _d, _tr, info = env.step(convert_action(action))
            nav_steps = t + 1
            gt_reached = bool(u._check_nav_success())
            nav_reached = nav_reached or gt_reached
            record("NAV")
            if t % args.log_every == 0 or gt_reached:
                cur_xy, cur_yaw = _robot_base_pose(u)
                dist = float(np.linalg.norm(goal_point[:2] - cur_xy))
                elog.log(f"NAV t={t:4d} pos=({cur_xy[0]:.3f},{cur_xy[1]:.3f}) yaw={cur_yaw:.3f} "
                         f"dist={dist:.3f} gt_reached={gt_reached} model_done={bool(model_done)}")
            if _should_switch(args.switch_mode, gt_reached, model_done):
                switch_reason = "gt_reached" if gt_reached else "model_done"
                break
        end_xy, _ = _robot_base_pose(u)
        elog.log(f"NAV done: steps={nav_steps} reason={switch_reason} "
                 f"final_dist={float(np.linalg.norm(goal_point[:2]-end_xy)):.3f} reached={nav_reached}")

        # ---------- Phase 2: manipulation ----------
        success = False
        manip_steps = 0
        controller.reset()
        # Problem #2 fix: only count success as a False->True transition. If the target
        # is already satisfied at manip start (manip_pre), the episode is invalid and is
        # NOT counted as a manipulation success.
        for t in range(args.manip_budget):
            action = manip_model_step(controller, obs, subtask)
            obs, _r, _d, _tr, info = env.step(convert_action(action))
            manip_steps = t + 1
            record("MANIP")
            if bool(info["success"]) and not manip_pre:
                success = True
                break
        elog.log(f"MANIP done: steps={manip_steps} success={success} "
                 f"(pre_satisfied={manip_pre})")

        nav_succ += int(nav_reached)
        manip_succ += int(success)
        elog.log(f"RESULT nav_reached={nav_reached} manip_success={success}")
        elog.close()

        if args.save_video:
            suffix = "success" if success else "failure"
            _save_video(frames, pathlib.Path(log_path) / f"rollout_{ep}_{suffix}.mp4")

        episodes.append({
            "episode": ep,
            "seed": episode_seed,
            **meta,
            "robot_spawn_pos": [float(spawn_xy[0]), float(spawn_xy[1])],
            "robot_spawn_yaw": float(spawn_yaw),
            "euclid_start_goal": euclid0,
            "goal_in_robot_frame": [rel_gx, rel_gy],
            "nav_success_at_reset": nav_at0,
            "manip_pre_satisfied": manip_pre,
            "nav_steps": nav_steps,
            "manip_steps": manip_steps,
            "switch_reason": switch_reason,
            "nav_success": bool(nav_reached),
            "manip_success": bool(success),
        })

    stats = {
        "env_name": env_name,
        "num_episodes": args.num_trials,
        "nav_success_rate": nav_succ / max(1, args.num_trials),
        "manip_success_rate": manip_succ / max(1, args.num_trials),
        "switch_mode": args.switch_mode,
    }
    with open(os.path.join(log_path, "stats.json"), "w") as f:
        json.dump(stats, f, indent=4)
    # Per-episode manifest: GT goal point + nav/manip instructions + scene + result.
    with open(os.path.join(log_path, "benchmark_manifest.json"), "w") as f:
        json.dump(episodes, f, indent=4)

    logging.info(f"[{env_name}] nav={stats['nav_success_rate']:.2f} "
                 f"manip={stats['manip_success_rate']:.2f}")

    env.env.close()
    del env


def eval_main(args: Args) -> None:
    np.random.seed(args.seed)
    all_env_names = TASK_SET_REGISTRY[args.task_set]

    if args.num_workers > 1:
        all_env_names = [
            name for i, name in enumerate(all_env_names)
            if i % args.num_workers == args.worker_index
        ]
        logging.info(f"[Worker {args.worker_index}/{args.num_workers}] "
                     f"tasks: {all_env_names}")

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    for env_name in all_env_names:
        eval_env(env_name, args, client)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_main)