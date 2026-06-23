import collections
import cv2
import textwrap
import dataclasses
import logging
import math
import pathlib
import shutil
import tempfile
import imageio
from datetime import datetime
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro
import json
import os
from copy import deepcopy
from robocasa.utils.dataset_registry_utils import get_task_horizon

import robocasa.utils.robomimic.robomimic_dataset_utils as FileUtils
import robocasa.utils.robomimic.robomimic_env_utils as EnvUtils
import robocasa.utils.robomimic.robomimic_obs_utils as ObsUtils
import robocasa
from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
from robocasa.utils.dataset_registry_utils import get_ds_meta
import gymnasium as gym
from robocasa.utils.env_utils import convert_action

from vlm_planner import VLMPlanner
from vlm_memory_planner import VLMMemoryPlanner
from vlm_history_planner import VLMHistoryPlanner
from vlm_streaming_planner import VLMStreamingPlanner

# Custom test group
TASK_SET_REGISTRY["custom_20"] = [
    "DeliverStraw",
    "GetToastedBread",
    "ScrubCuttingBoard",
    "PackIdenticalLunches",
    "SearingMeat",
    "SetUpCuttingStation",
    "StackBowlsCabinet",
    "SteamInMicrowave",
    "StirVegetables",
    "StoreLeftoversInBowl",
    "ArrangeBreadBasket",
    "BreadSelection",
    "GatherTableware",
    "GarnishPancake",
    "HeatKebabSandwich",
    "MakeIceLemonade",
    "PortionHotDogs",
    "RecycleBottlesByType",
    "SeparateFreezerRack",
    "WaffleReheat",
]

@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "127.0.0.1"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    split: str = "pretrain"
    num_trials: int = 50  # Number of rollouts per task
    task_set: str = None

    #################################################################################################################
    # VLM hierarchical planner parameters
    #################################################################################################################
    vlm_url: str = ""  # VLM API endpoint, e.g. "http://localhost:8001/v1". Empty = disabled.
    vlm_model_name: str = "your-vlm-model"  # Model name registered in the VLM API
    vlm_api_key: str = ""  # API key for VLM; falls back to OPENAI_API_KEY env var
    vlm_call_interval: int = 20  # Call VLM every N VLA steps to replan subtask
    vlm_mode: str = "legacy"  # "legacy"=VLMPlanner, "memory"=two-phase VLMMemoryPlanner, "history"=history-window planner, "streaming"=total-plan + global text memory + per-subtask visual window + real-time replan
    vlm_history_window: int = 30  # History window size (number of frames) for history mode

    # --- Streaming mode (total plan + global text memory + per-subtask visual window + replan) ---
    vlm_streaming_window: int = 32  # Per-subtask visual-memory window size (frames) for streaming mode
    vlm_streaming_window_interval: int = 20  # Keep 1 frame every N observations in the window (uniform sampling fallback if window not filled)
    vlm_streaming_max_frames: int = 48  # Hard cap on images per VLM call (Gemini 3.5 context budget)
    vlm_streaming_allow_replan: bool = True  # Allow the VLM to revise the total plan in real time

    #################################################################################################################
    # Utils
    #################################################################################################################
    log_dir: str = None

    seed: int = 7  # Random Seed (for reproducibility)

    # Parallel evaluation: split tasks across workers
    num_workers: int = 1  # Total number of parallel worker processes
    worker_index: int = 0  # Index of this worker (0-based)

def eval_main(args: Args) -> None:
    # Set random seed
    np.random.seed(args.seed)

    split = args.split
    log_dir = args.log_dir
    num_trials = args.num_trials
    resize_size = args.resize_size
    replan_steps = args.replan_steps
    host = args.host
    port = args.port

    all_env_names = TASK_SET_REGISTRY[args.task_set]

    # Shard tasks across parallel workers
    if args.num_workers > 1:
        all_env_names = [
            name for i, name in enumerate(all_env_names)
            if i % args.num_workers == args.worker_index
        ]
        logging.info(
            f"[Worker {args.worker_index}/{args.num_workers}] "
            f"Assigned {len(all_env_names)} tasks: {all_env_names[:3]}..."
        )

    # Initialize VLM planner if configured
    vlm_planner = None
    vlm_mode = args.vlm_mode
    if args.vlm_url:
        if vlm_mode == "memory":
            vlm_planner = VLMMemoryPlanner(
                vllm_url=args.vlm_url,
                model_name=args.vlm_model_name,
                api_key=args.vlm_api_key or None,
            )
            logging.info(
                f"[VLM] Memory planner enabled (two-phase): url={args.vlm_url}, "
                f"model={args.vlm_model_name}, call_interval={args.vlm_call_interval}"
            )
        elif vlm_mode == "history":
            vlm_planner = VLMHistoryPlanner(
                vllm_url=args.vlm_url,
                model_name=args.vlm_model_name,
                api_key=args.vlm_api_key or None,
                history_window_size=args.vlm_history_window,
            )
            logging.info(
                f"[VLM] History planner enabled: url={args.vlm_url}, "
                f"model={args.vlm_model_name}, call_interval={args.vlm_call_interval}, "
                f"history_window={args.vlm_history_window}"
            )
        elif vlm_mode == "streaming":
            vlm_planner = VLMStreamingPlanner(
                vllm_url=args.vlm_url,
                model_name=args.vlm_model_name,
                api_key=args.vlm_api_key or None,
                subtask_window_size=args.vlm_streaming_window,
                max_context_frames=args.vlm_streaming_max_frames,
                allow_replan=args.vlm_streaming_allow_replan,
                window_frame_interval=args.vlm_streaming_window_interval,
            )
            logging.info(
                f"[VLM] Streaming planner enabled: url={args.vlm_url}, "
                f"model={args.vlm_model_name}, call_interval={args.vlm_call_interval}, "
                f"subtask_window={args.vlm_streaming_window}, "
                f"window_interval={args.vlm_streaming_window_interval}, "
                f"max_frames={args.vlm_streaming_max_frames}, "
                f"allow_replan={args.vlm_streaming_allow_replan}"
            )
        else:
            vlm_planner = VLMPlanner(
                vllm_url=args.vlm_url,
                model_name=args.vlm_model_name,
                api_key=args.vlm_api_key or None,
            )
            logging.info(
                f"[VLM] Legacy planner enabled: url={args.vlm_url}, "
                f"model={args.vlm_model_name}, call_interval={args.vlm_call_interval}"
            )
    else:
        logging.info("[VLM] Hierarchical planner disabled (no --vlm_url). Running VLA-only mode.")

    for env_name in all_env_names:
        eval_env(
            env_name,
            split,
            log_dir,
            num_trials,
            resize_size,
            replan_steps,
            host,
            port,
            args.seed,
            vlm_planner=vlm_planner,
            vlm_call_interval=args.vlm_call_interval,
            vlm_mode=vlm_mode,
        )

def _build_composite_frame(video_frame: np.ndarray, vlm_state: dict) -> np.ndarray:
    """Build a composite frame with the video on the left and a text info panel on the right.

    Args:
        video_frame: RGB uint8 image (H, W, 3).
        vlm_state:   Dict with keys depending on vlm_mode.
            Legacy:  task, subtask, memory, step, vlm_step
            Memory:  task, subtask, plan_lines, progress, reason, step, vlm_step

    Returns:
        Composite RGB uint8 image (H, W + panel_width, 3).
    """
    frame_height, frame_width = video_frame.shape[:2]
    is_memory_mode = "plan_lines" in vlm_state
    is_streaming_mode = "global_memory" in vlm_state
    # Widen the text panel for the richer layouts so long text has room to the
    # right. Streaming carries the most text (full plan + global memory + reason),
    # so it gets the widest panel; the font auto-shrinks if it still overflows.
    if is_streaming_mode:
        panel_width = 680
    elif is_memory_mode:
        panel_width = 480
    else:
        panel_width = 360
    panel = np.zeros((frame_height, panel_width, 3), dtype=np.uint8)
    panel[:] = (30, 30, 30)  # dark gray background

    font = cv2.FONT_HERSHEY_SIMPLEX
    max_chars = 50 if is_memory_mode else 38

    def draw_text_lines(lines, start_y, color, font_scale=0.42, line_height=18, max_lines=20):
        """Draw multiple text lines, return next y position."""
        y = start_y
        for line in lines[:max_lines]:
            cv2.putText(panel, line, (14, y), font, font_scale, color, 1, cv2.LINE_AA)
            y += line_height
        return y

    def draw_section_title(title, start_y, title_color):
        """Draw a section title with separator, return content start y."""
        cv2.putText(panel, title, (12, start_y), font, 0.55, title_color, 1, cv2.LINE_AA)
        sep_y = start_y + 6
        cv2.line(panel, (12, sep_y), (panel_width - 12, sep_y), (80, 80, 80), 1)
        return sep_y + 18

    def draw_section(title, content, start_y, title_color, text_color=(220, 220, 220)):
        """Draw a section with title + wrapped text content."""
        y = draw_section_title(title, start_y, title_color)
        wrapped = textwrap.wrap(content, width=max_chars) if content else ["(empty)"]
        y = draw_text_lines(wrapped, y, text_color, max_lines=6)
        return y + 6

    if is_memory_mode:
        # ============= Memory / streaming layout (full text, auto-fit) =============
        # Goal: never truncate the VLM text. We lay out the ENTIRE content (full
        # plan, full global memory, full reason) at a candidate font scale; if it
        # would overflow the panel height we shrink the font (and line spacing,
        # and re-wrap wider) until it fits. The widest panel above gives the text
        # more horizontal room before any shrinking is needed.
        plan_lines = vlm_state.get("plan_lines", [])
        task_text = vlm_state.get("task", "") or "(empty)"
        subtask_text = vlm_state.get("subtask", "") or "(none)"
        progress = vlm_state.get("progress", 0)
        global_memory = vlm_state.get("global_memory", "")
        reason = vlm_state.get("reason", "")

        def _plan_color(line):
            if line.startswith("[DONE]"):
                return (100, 180, 100)   # green
            if line.startswith("[NOW"):
                return (80, 220, 255)    # cyan highlight
            return (150, 150, 150)       # gray

        def render_panel(scale, draw):
            """Lay out (optionally draw) the whole panel at font `scale`.

            Returns the total content height in pixels. When draw=False nothing
            is rendered; we only measure the height so the caller can pick a
            scale that fits.
            """
            body = scale
            title_s = scale * 1.25
            lh = max(10, int(round(scale * 40)))          # body line height
            # Approx character width for HERSHEY_SIMPLEX, used to wrap to width.
            char_w = max(5.0, body * 19.0)
            wrap_w = max(10, int((panel_width - 28) / char_w))

            def put(txt, x, yy, sc, color):
                if draw:
                    cv2.putText(panel, txt, (x, yy), font, sc, color, 1, cv2.LINE_AA)

            def draw_lines(text_lines_list, yy, color):
                for ln in text_lines_list:
                    put(ln, 14, yy, body, color)
                    yy += lh
                return yy

            def section(title, yy, color):
                put(title, 12, yy, title_s, color)
                sep_y = yy + 6
                if draw:
                    cv2.line(panel, (12, sep_y), (panel_width - 12, sep_y),
                             (80, 80, 80), 1)
                return sep_y + lh

            # Header (step / call counter)
            y = 22
            put(f"Step: {vlm_state['step']}  |  VLM calls: {vlm_state['vlm_step']}",
                12, y, body * 1.05, (140, 140, 140))
            y += int(lh * 1.3)

            # TASK
            y = section("TASK", y, (100, 200, 255))
            y = draw_lines(textwrap.wrap(task_text, width=wrap_w) or ["(empty)"],
                           y, (200, 200, 200))
            y += 4

            # TOTAL PLAN (every subtask, fully wrapped, color-coded by status)
            y = section("TOTAL PLAN", y, (120, 255, 120))
            for pl in plan_lines:
                col = _plan_color(pl)
                for wl in textwrap.wrap(pl, width=wrap_w):
                    put(wl, 14, y, body, col)
                    y += lh
            y += 4

            # NOW EXECUTING
            y = section("NOW EXECUTING", y, (255, 220, 80))
            y = draw_lines(textwrap.wrap(subtask_text, width=wrap_w) or ["(none)"],
                           y, (255, 255, 255))
            y += 4

            # Progress bar
            bar_x = 14
            bar_w = panel_width - 70
            bar_h = max(10, int(round(lh * 0.85)))
            if draw:
                cv2.rectangle(panel, (bar_x, y), (bar_x + bar_w, y + bar_h),
                              (60, 60, 60), -1)
                fill_w = int(bar_w * progress / 100)
                if fill_w > 0:
                    bcol = (80, 220, 80) if progress < 100 else (80, 255, 255)
                    cv2.rectangle(panel, (bar_x, y), (bar_x + fill_w, y + bar_h),
                                  bcol, -1)
                put(f"{progress}%", bar_x + bar_w + 6, y + bar_h - 1, body,
                    (200, 200, 200))
            y += bar_h + 8

            # GLOBAL MEMORY (streaming mode)
            if global_memory:
                y = section("GLOBAL MEMORY", y, (255, 180, 120))
                y = draw_lines(textwrap.wrap(global_memory, width=wrap_w),
                               y, (210, 200, 180))
                y += 4

            # LAST REASON
            if reason:
                y = section("LAST REASON", y, (200, 160, 255))
                y = draw_lines(textwrap.wrap(reason, width=wrap_w),
                               y, (180, 180, 180))

            return y

        # Auto-fit: pick the LARGEST scale whose full content fits the panel
        # height; shrink down to a floor if it still overflows.
        avail_h = frame_height - 6
        min_scale, max_scale, step = 0.24, 0.50, 0.02
        chosen = min_scale
        s = max_scale
        while s >= min_scale - 1e-9:
            if render_panel(s, draw=False) <= avail_h:
                chosen = s
                break
            s -= step
        render_panel(chosen, draw=True)

    else:
        # ==================== Legacy mode layout ====================
        # Step counter at top
        step_text = f"Step: {vlm_state['step']}  |  VLM calls: {vlm_state['vlm_step']}"
        cv2.putText(panel, step_text, (12, 24), font, 0.45, (140, 140, 140), 1, cv2.LINE_AA)
        y_cursor = draw_section(
            "GLOBAL TASK", vlm_state.get("task", ""),
            start_y=52, title_color=(100, 200, 255)
        )
        y_cursor = draw_section(
            "VLM SUBTASK", vlm_state.get("subtask", ""),
            start_y=y_cursor, title_color=(255, 220, 80)
        )
        draw_section(
            "VLM MEMORY", vlm_state.get("memory", ""),
            start_y=y_cursor, title_color=(120, 255, 120)
        )

    # Concatenate: video on left, panel on right
    composite = np.hstack([video_frame, panel])
    return composite

def eval_env(env_name, split, log_dir, num_trials, resize_size, replan_steps, host, port, seed,
             vlm_planner=None, vlm_call_interval=10, vlm_mode="legacy"):
    # set args based on task
    assert split in ["pretrain", "target"]
    horizon = get_task_horizon(env_name)
    
    # horizon long more
    horizon = horizon * 3
    now = datetime.now()
    now_formatted = now.strftime("%Y-%m-%d-%H-%M")
    log_path = f"{log_dir}/evals_1.5/{split}/{env_name}/{now_formatted}"

    for root, dirs, files in os.walk(os.path.dirname(log_path)):
        if "stats.json" in files:
            print(f"{env_name}/{split}, stats path exists, skipping.")
            return

    pathlib.Path(log_path).mkdir(parents=True, exist_ok=True)

    client = _websocket_client_policy.WebsocketClientPolicy(host, port)

    # Start evaluation
    total_episodes, total_successes = 0, 0
    # Get task
    env = gym.make(f"robocasa/{env_name}", split=split, seed=seed)

    # Start episodes
    task_episodes, task_successes = 0, 0
    for episode_idx in tqdm.tqdm(range(num_trials)):

        # Reset environment with a deterministic per-episode seed so that
        # different experiments share the exact same scene settings for each
        # episode (layout, style, object placement, etc.).
        episode_seed = seed + episode_idx if seed is not None else None
        obs, info = env.reset(seed=episode_seed)
        task_lang = obs["annotation.human.task_description"]
        action_plan = collections.deque()

        # VLM state per episode
        current_subtask = None
        vlm_step_counter = 0
        if vlm_planner is not None:
            vlm_planner.reset()

        # Setup
        t = 0
        replay_images = []

        logging.info(f"Starting episode {task_episodes+1}...")
        while t < horizon:
            # ====== VLM hierarchical planning ======
            if vlm_planner is not None and vlm_mode == "memory":
                # ---------- Memory mode (two-phase) ----------
                vlm_step_counter += 1
                raw_left = np.ascontiguousarray(obs["video.robot0_agentview_left"])
                raw_wrist = np.ascontiguousarray(obs["video.robot0_eye_in_hand"])
                raw_right = np.ascontiguousarray(obs["video.robot0_agentview_right"])

                if vlm_planner.needs_initial_plan():
                    # Phase 1: generate total plan
                    plan = vlm_planner.plan(
                        task_name=task_lang,
                        left_img=raw_left,
                        wrist_img=raw_wrist,
                        right_img=raw_right,
                    )
                    current_subtask = vlm_planner.current_subtask
                    logging.info(
                        f"[VLM-Memory] Phase-1 plan ({len(plan)} subtasks): {plan}"
                    )
                elif vlm_step_counter % vlm_call_interval == 0:
                    # Phase 2: track progress
                    if not vlm_planner.memory.all_subtasks_done:
                        track_result = vlm_planner.track(
                            task_name=task_lang,
                            left_img=raw_left,
                            wrist_img=raw_wrist,
                            right_img=raw_right,
                        )
                        logging.info(
                            f"[VLM-Memory] Phase-2 track: "
                            f"subtask='{track_result.now_subtask}' | "
                            f"progress={track_result.progress}% | "
                            f"completed={track_result.is_completed} | "
                            f"reason='{track_result.reason[:80]}'"
                        )
                        if track_result.is_completed:
                            vlm_planner.advance_subtask(
                                left_img=raw_left,
                                wrist_img=raw_wrist,
                                right_img=raw_right,
                            )
                    current_subtask = vlm_planner.current_subtask

            elif vlm_planner is not None and vlm_mode == "streaming":
                # ---------- Streaming mode (total plan + global text memory
                #            + per-subtask visual window + real-time replan) ----------
                vlm_step_counter += 1
                raw_left = np.ascontiguousarray(obs["video.robot0_agentview_left"])
                raw_wrist = np.ascontiguousarray(obs["video.robot0_eye_in_hand"])
                raw_right = np.ascontiguousarray(obs["video.robot0_agentview_right"])

                # Per-subtask visual memory: accumulate the wrist frame every step.
                vlm_planner.add_observation(raw_wrist)

                if vlm_planner.needs_initial_plan():
                    # Phase 1: generate the total plan.
                    plan = vlm_planner.plan(
                        task_name=task_lang,
                        left_img=raw_left,
                        wrist_img=raw_wrist,
                        right_img=raw_right,
                    )
                    current_subtask = vlm_planner.current_subtask
                    logging.info(
                        f"[VLM-Streaming] Phase-1 plan ({len(plan)} subtasks): {plan}"
                    )
                elif vlm_step_counter % vlm_call_interval == 0:
                    # Phase 2: track progress + (optionally) replan the global plan.
                    if not vlm_planner.all_done:
                        vlm_planner.track_and_replan(
                            task_name=task_lang,
                            left_img=raw_left,
                            wrist_img=raw_wrist,
                            right_img=raw_right,
                        )
                    current_subtask = vlm_planner.current_subtask

            elif vlm_planner is not None and vlm_mode == "history":
                # ---------- History window mode ----------
                vlm_step_counter += 1
                raw_wrist = np.ascontiguousarray(obs["video.robot0_eye_in_hand"])
                # Add every observation to history buffer
                vlm_planner.add_observation(raw_wrist)

                if vlm_step_counter % vlm_call_interval == 0 or current_subtask is None:
                    raw_left = np.ascontiguousarray(obs["video.robot0_agentview_left"])
                    raw_right = np.ascontiguousarray(obs["video.robot0_agentview_right"])
                    current_subtask = vlm_planner.predict(
                        task_name=task_lang,
                        left_img=raw_left,
                        wrist_img=raw_wrist,
                        right_img=raw_right,
                    )
                    logging.info(
                        f"[VLM-History] Step {vlm_step_counter}: "
                        f"subtask='{current_subtask}' | "
                        f"history={len(vlm_planner._history_window)}/{vlm_planner.history_window_size}"
                    )

            elif vlm_planner is not None and vlm_mode == "legacy":
                # ---------- Legacy mode ----------
                vlm_step_counter += 1
                need_replan = (current_subtask is None) or (vlm_step_counter % vlm_call_interval == 0)
                if need_replan:
                    raw_left = np.ascontiguousarray(obs["video.robot0_agentview_left"])
                    raw_wrist = np.ascontiguousarray(obs["video.robot0_eye_in_hand"])
                    raw_right = np.ascontiguousarray(obs["video.robot0_agentview_right"])
                    current_subtask = vlm_planner.predict(
                        task_name=task_lang,
                        left_img=raw_left,
                        wrist_img=raw_wrist,
                        right_img=raw_right,
                    )
                    logging.info(
                        f"[VLM] Step {vlm_step_counter}: subtask = '{current_subtask}' | "
                        f"memory = '{vlm_planner.memory[:80]}...'"
                    )

            # Determine the prompt for VLA: use VLM subtask if available, else global task
            vla_prompt = current_subtask if current_subtask is not None else task_lang
            # ====== VLM hierarchical planning end ======

            if not action_plan:
                # Only resize images when we actually need to call the VLA model
                img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(
                        np.ascontiguousarray(obs["video.robot0_agentview_left"]),
                        resize_size, resize_size,
                    )
                )
                wrist_img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(
                        np.ascontiguousarray(obs["video.robot0_eye_in_hand"]),
                        resize_size, resize_size,
                    )
                )
                img_right = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(
                        np.ascontiguousarray(obs["video.robot0_agentview_right"]),
                        resize_size, resize_size,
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

                # Prepare observations dict
                element = {
                    "observation/image": img,
                    "observation/wrist_image": wrist_img,
                    "observation/right_image": img_right,
                    "observation/state": state,
                    "prompt": vla_prompt,
                }

                # Query model to get action
                action_chunk = client.infer(element)["actions"]
                assert (
                    len(action_chunk) >= replan_steps
                ), f"We want to replan every {replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                action_plan.extend(action_chunk[: replan_steps])

            action = action_plan.popleft()
            action = convert_action(action)

            # Execute action in environment
            obs, reward, done, truncated, info = env.step(action)
            done = info["success"]  # for robocasa, use success entry in info

            replay_img = env.render()
            replay_img = np.ascontiguousarray(replay_img)
            replay_img = image_tools.convert_to_uint8(replay_img)

            if t % 2 == 0 or t == horizon - 1 or done:
                # Store frame with current VLM state for text overlay in saved video
                if vlm_planner is not None and vlm_mode == "memory":
                    plan_lines = vlm_planner.get_plan_lines()
                    vlm_state = {
                        "task": task_lang,
                        "subtask": current_subtask or "(no subtask)",
                        "plan_lines": plan_lines,
                        "progress": vlm_planner.memory.last_progress,
                        "reason": getattr(vlm_planner, '_last_reason', ""),
                        "step": t,
                        "vlm_step": vlm_planner._call_count,
                    }
                elif vlm_planner is not None and vlm_mode == "streaming":
                    vlm_state = {
                        "task": task_lang,
                        "subtask": current_subtask or "(no subtask)",
                        "plan_lines": vlm_planner.get_plan_lines(),
                        "progress": vlm_planner.memory.last_progress,
                        "reason": getattr(vlm_planner, "_last_reason", ""),
                        "global_memory": vlm_planner.memory.global_memory,
                        "step": t,
                        "vlm_step": vlm_planner._call_count,
                    }
                elif vlm_planner is not None and vlm_mode == "history":
                    vlm_state = {
                        "task": task_lang,
                        "subtask": current_subtask or "(no subtask)",
                        "memory": vlm_planner.get_status_summary(),
                        "step": t,
                        "vlm_step": vlm_planner._call_count,
                    }
                else:
                    vlm_state = {
                        "task": task_lang,
                        "subtask": current_subtask or "(VLM disabled)",
                        "memory": vlm_planner.memory if vlm_planner else "",
                        "step": t,
                        "vlm_step": vlm_planner._call_count if vlm_planner else 0,
                    }
                replay_images.append((replay_img, vlm_state))

            if done:
                task_successes += 1
                total_successes += 1
                break
            t += 1

        task_episodes += 1
        total_episodes += 1

        # Save a replay video of the episode
        # Write to a local temp file first, then copy to target path.
        # This avoids "Error writing trailer" on FUSE/OSS filesystems
        # that don't support seek, which MP4's moov-atom finalization requires.
        suffix = "success" if done else "failure"
        video_filename = f"rollout_{episode_idx}_{suffix}.mp4"
        final_video_path = pathlib.Path(log_path) / video_filename
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            tmp_video_path = tmp_file.name
        # Build composite frames: video on left, VLM text panel on right
        composite_frames = []
        target_shape = None
        for frame_data in replay_images:
            frame_img, vlm_state_snapshot = frame_data
            # Skip invalid frames (all zeros or wrong shape)
            if frame_img is None or frame_img.size == 0:
                continue
            composite = _build_composite_frame(frame_img, vlm_state_snapshot)
            # Lock the target shape to the first valid frame
            if target_shape is None:
                target_shape = composite.shape
            # Ensure all frames have the same shape (resize if needed)
            if composite.shape != target_shape:
                composite = cv2.resize(
                    composite,
                    (target_shape[1], target_shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            # Ensure uint8 and contiguous
            composite = np.ascontiguousarray(composite, dtype=np.uint8)
            composite_frames.append(composite)

        try:
            if composite_frames:
                imageio.mimwrite(
                    tmp_video_path,
                    composite_frames,
                    fps=20,
                    quality=8,
                )
                shutil.copy2(tmp_video_path, str(final_video_path))
            else:
                logging.warning(f"No valid frames to save for episode {episode_idx}")
        finally:
            if os.path.exists(tmp_video_path):
                os.remove(tmp_video_path)

        # Log current results
        logging.info(f"Success: {done}")
        logging.info(f"# episodes completed so far: {total_episodes}")
        logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info(f"[{env_name}] Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"[{env_name}] Total episodes: {total_episodes}")
    print()
    with open(os.path.join(log_path, "stats.json"), "w") as f:
        stats = {
            "num_episodes": total_episodes,
            "success_rate": float(total_successes) / float(total_episodes),
        }
        json.dump(stats, f, indent=4)

    # close and delete the env
    env.env.close()
    del env.env
    del env

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_main)
