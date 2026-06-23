from __future__ import annotations

"""
VLM Streaming Planner — total plan + global text memory + per-subtask visual
window + real-time replanning, designed to stay within a hard image-context
budget (default 128 frames) so it can run against Gemini 3.5.

Idea (a fusion of vlm_memory_planner and vlm_history_planner):

  Phase 1 (Planning), once at episode start:
    - Input:  global task + 3 current camera images.
    - Output: total_plan (ordered list of subtasks).
    - Side effect: initialise global text memory + the current-subtask visual
      window.

  Phase 2 (Track + Replan), every N VLA steps after Phase 1:
    - Two kinds of memory are maintained and fed back to the model:
        * GLOBAL TEXT MEMORY  -> tracks overall task progress and *which*
          subtask should be executing now (the global cursor).
        * PER-SUBTASK VISUAL MEMORY -> a sliding window of past frames
          collected *since the current subtask started*, used to judge how far
          along the current subtask is.
    - The model may, in real time:
        * keep the plan as-is, or REPLAN the whole remaining plan,
        * report which subtask index is current,
        * report progress (0-100) and whether the current subtask is done,
        * rewrite the global text memory.
    - When a subtask completes (or the cursor moves), we snapshot one
      "milestone" frame for it and reset the per-subtask visual window.

Image-context budget:
    Every Phase-2 call sends, in order:
        [milestone frames]  (1 per completed subtask, oldest->newest)
      + [subtask window]    (uniformly sampled wrist frames of current subtask)
      + [3 current images]  (left, wrist, right)
    The total is hard-capped at `max_context_frames` (default 128). When the cap
    would be exceeded we trim the subtask window first, then the milestones,
    keeping the 3 current images always present.

Backend selection (same convention as the other planners):
    - URL contains "idealab" or "vertex" -> Gemini REST API
    - Otherwise -> OpenAI-compatible SDK
"""

import base64
import dataclasses
import json
import logging
import os
import re
from typing import Optional

import cv2
import numpy as np
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger("vlm_streaming_planner")
logger.setLevel(logging.INFO)


@dataclasses.dataclass
class StreamingMemory:
    """Structured state maintained across an episode."""

    total_plan: list[str] = dataclasses.field(default_factory=list)
    current_subtask_index: int = 0
    last_progress: int = 0
    global_memory: str = ""  # free-text global progress summary
    # One representative (wrist) frame per completed subtask, oldest -> newest.
    milestone_frames: list[np.ndarray] = dataclasses.field(default_factory=list)

    @property
    def current_subtask(self) -> str:
        if not self.total_plan:
            return ""
        if self.current_subtask_index >= len(self.total_plan):
            return ""
        return self.total_plan[self.current_subtask_index]

    @property
    def all_subtasks_done(self) -> bool:
        return (
            len(self.total_plan) > 0
            and self.current_subtask_index >= len(self.total_plan)
        )


@dataclasses.dataclass
class StreamingResult:
    """Parsed output from a Phase-2 (track + replan) call."""

    replanned: bool = False
    new_plan: list[str] = dataclasses.field(default_factory=list)
    now_index: int = -1  # 0-based; -1 = not provided
    now_subtask: str = ""
    progress: int = 0
    is_completed: bool = False
    global_memory: str = ""
    reason: str = ""


class VLMStreamingPlanner:
    """Streaming planner: global text memory + per-subtask visual window + replan."""

    # ================================================================
    #  Prompts
    # ================================================================

    # The low-level VLA policy was trained mainly on the RoboCasa atomic-skill
    # instructions below, so it understands them best. PREFER composing the plan
    # from these skills; but not every task decomposes cleanly into them, so the
    # model is allowed to add short bridging actions of its own when no listed
    # skill fits. This guide is injected into both the planning and the
    # tracking/replan system prompts.
    VLA_SKILL_GUIDE = (
        "PREFERRED LOW-LEVEL SKILL VOCABULARY (the controller was trained mainly "
        "on these and understands them best):\n"
        "PREFER making each subtask a SINGLE atomic skill phrased like one "
        "template below, with concrete nouns filled in. Keep each subtask to one "
        "atomic action when you can. HOWEVER, if no listed skill fits a needed "
        "step (e.g. an unusual manipulation, or a short motion to bridge two "
        "skills), you MAY write your own concise, concrete imperative instruction "
        "for that step. Reuse the wording of the templates whenever a skill "
        "applies; only improvise when none does.\n"
        "- Doors:  \"Open the <microwave/cabinet/fridge/oven/dishwasher/toaster oven> door.\" | "
        "\"Close the <...> door.\" | \"Open the <left/right> drawer.\" | "
        "\"Close the <left/right> drawer.\" | \"Fully open the fridge drawer.\" | "
        "\"Fully close the fridge drawer.\"\n"
        "- Lids / heads:  \"Open the blender by taking off the lid and placing it on the counter.\" | "
        "\"Close the lid blender by securely placing the lid on top.\" | "
        "\"Open the lid of the electric kettle.\" | \"Close the lid of the electric kettle.\" | "
        "\"Open the stand mixer head.\" | \"Close the stand mixer head.\"\n"
        "- Pick & place:  \"Pick the <item> from the <counter/cabinet/drawer/sink/microwave/oven/"
        "stove/fridge shelf/fridge drawer/toaster oven> and place it <in/on> the <target>.\" "
        "(e.g. \"Pick the item from the counter and place it in the microwave.\")\n"
        "- Coffee mug:  \"Pick the mug from the counter and place it under the coffee machine dispenser.\" | "
        "\"Pick the mug from under the coffee machine dispenser and place it on the counter.\"\n"
        "- Buttons:  \"Press the start button on the microwave.\" | \"Press the stop button on the microwave.\" | "
        "\"Press the button on the coffee machine to serve coffee.\" | "
        "\"Turn on the blender by pressing the power button.\" | "
        "\"Press down the lever to turn on the electric kettle.\"\n"
        "- Levers / faucet / toaster:  \"Turn on the sink faucet.\" | \"Turn off the sink faucet.\" | "
        "\"Turn the sink spout to the <left/right>.\" | \"Push down the lever of the toaster to turn it on.\"\n"
        "- Knobs:  \"Turn on the <burner location> burner of the stove.\" | "
        "\"Turn off the <burner location> burner of the stove.\" | "
        "\"Preheat the oven by turning the temperature knob.\"\n"
        "- Racks:  \"Fully slide the <oven/top dishwasher/toaster oven> rack in.\" | "
        "\"Fully slide the <...> rack out.\"\n"
    )

    PLANNING_SYSTEM_PROMPT = (
        "You are a household robot task planner. You observe the environment "
        "through three cameras (left view, wrist/gripper view, right view).\n\n"
        "Given a high-level task instruction and the current visual observations, "
        "decompose the task into an ordered list of subtasks that the robot should "
        "execute sequentially to complete the full task.\n\n"
        "PREFER making each subtask one atomic skill instruction taken from the "
        "skill vocabulary below, with the concrete object / appliance / location "
        "filled in from what you see, phrased in that style. If a needed step has "
        "no matching skill, you may add your own short, concrete imperative "
        "subtask to bridge or cover it.\n\n"
        + VLA_SKILL_GUIDE +
        "\nOutput between 2 and 8 subtasks. Do NOT include any explanation.\n\n"
        "You MUST reply using exactly this format:\n"
        "[Total Plan]\n"
        "1. <subtask 1>\n"
        "2. <subtask 2>\n"
        "3. <subtask 3>\n"
        "..."
    )

    PLANNING_USER_TEMPLATE = (
        "The three images show the current observation from the robot's cameras:\n"
        "- Image 1: Left camera (left-side overview)\n"
        "- Image 2: Wrist camera (gripper/end-effector view)\n"
        "- Image 3: Right camera (right-side overview)\n\n"
        "Global task: {task}\n\n"
        "Decompose this task into an ordered list of subtasks.\n"
        "[Total Plan]\n"
        "1. ..."
    )

    # Phase-2 system prompt. Replanning is enabled/disabled by the caller via
    # `allow_replan`; we build the prompt accordingly.
    TRACK_SYSTEM_PROMPT_HEAD = (
        "You are a household robot supervisor that monitors task execution in a "
        "streaming fashion. You keep two kinds of memory:\n"
        "  (A) a GLOBAL TEXT MEMORY describing overall progress and which subtask "
        "should be executing now;\n"
        "  (B) a VISUAL MEMORY for the CURRENT subtask: a sequence of evenly "
        "time-spaced frames since the current subtask started, used to judge how "
        "far along the current subtask is by comparing earlier vs. later frames.\n\n"
        "You are given, as images (in this exact order):\n"
        "  1. MILESTONE frames: one snapshot taken at the moment each earlier "
        "subtask finished (oldest -> newest). These show what is already done.\n"
        "  2. CURRENT-SUBTASK visual memory: evenly time-spaced frames ordered "
        "oldest -> newest (the last one is closest to now). Compare the earlier "
        "frames against the later ones to gauge progress on the current subtask.\n"
        "  3. Three CURRENT observation images: left camera, wrist camera, right "
        "camera, showing the present state.\n\n"
        "You are also given the overall task, the current total plan with status "
        "markers, the index of the subtask the system believes is current, and the "
        "current global text memory.\n\n"
    )

    TRACK_SYSTEM_PROMPT_REPLAN = (
        "RE-ASSESS THE WHOLE TASK ON EVERY CALL. The plan and the system's current "
        "index are only suggestions from the previous step -- you are free, and "
        "expected, to update your understanding of overall progress and of which "
        "subtask should run now whenever the latest images justify it.\n\n"
        "Your job each step:\n"
        "1. PLAN. Re-examine the existing total plan. If a step is now impossible, "
        "unnecessary, already done by accident, mis-ordered, or a new step is "
        "needed, set Plan Status to REPLAN and output a revised FULL ordered plan "
        "for the WHOLE task. Put the subtasks you judge ALREADY COMPLETED first "
        "(in the order they were done), then the remaining subtasks. If nothing "
        "needs to change, set KEEP and echo the current plan.\n"
        "2. CURRENT SUBTASK. Decide which subtask index is genuinely being executed "
        "RIGHT NOW (1-based, w.r.t. the plan you output below). You MAY move the "
        "cursor forward (a step finished or was skipped) or backward (a step "
        "failed / regressed) relative to the system's index -- choose what the "
        "images actually show.\n"
        "3. PROGRESS. Estimate progress (0-100 integer) on that current subtask, "
        "comparing the CURRENT-SUBTASK history frames against the current images.\n"
        "4. COMPLETED. Judge whether that current subtask is fully completed.\n"
        "5. GLOBAL MEMORY. Rewrite it in 1-3 sentences: what is done, what remains, "
        "and what to do next. This text is the ONLY state carrying global progress "
        "forward, so keep it accurate and compact.\n\n"
        "For every subtask you write (in [Total Plan] and [Current Subtask]), "
        "PREFER a single atomic skill phrased in the controller's vocabulary below; "
        "if no listed skill fits a needed step, you may add your own short, "
        "concrete imperative instruction to bridge or cover it.\n\n"
        + VLA_SKILL_GUIDE +
        "\nYou MUST reply using EXACTLY this format:\n"
        "[Plan Status]\n"
        "<KEEP or REPLAN>\n\n"
        "[Total Plan]\n"
        "1. <subtask 1>\n"
        "2. <subtask 2>\n"
        "...\n\n"
        "[Current Subtask]\n"
        "<index>. <subtask text>\n\n"
        "[Progress]\n"
        "<integer 0-100>\n\n"
        "[Completed]\n"
        "<true or false>\n\n"
        "[Global Memory]\n"
        "<1-3 sentences>\n\n"
        "[Reason]\n"
        "<brief explanation>"
    )

    TRACK_SYSTEM_PROMPT_NOREPLAN = (
        "Your job each step:\n"
        "1. The total plan and the subtask execution order are FIXED by the system; "
        "you MUST NOT change them. Always set Plan Status to KEEP and echo the plan "
        "exactly as given.\n"
        "2. Report which subtask index is being executed RIGHT NOW (1-based). This "
        "MUST equal the system's current subtask index.\n"
        "3. Estimate progress (0-100 integer) on that current subtask, using the "
        "CURRENT-SUBTASK history frames vs the current images.\n"
        "4. Judge whether that current subtask is fully completed.\n"
        "5. Rewrite the GLOBAL TEXT MEMORY: 1-3 sentences capturing what is done "
        "and what remains.\n\n"
        "You MUST reply using EXACTLY this format:\n"
        "[Plan Status]\n"
        "KEEP\n\n"
        "[Total Plan]\n"
        "1. <subtask 1>\n"
        "2. <subtask 2>\n"
        "...\n\n"
        "[Current Subtask]\n"
        "<index>. <subtask text>\n\n"
        "[Progress]\n"
        "<integer 0-100>\n\n"
        "[Completed]\n"
        "<true or false>\n\n"
        "[Global Memory]\n"
        "<1-3 sentences>\n\n"
        "[Reason]\n"
        "<brief explanation>"
    )

    TRACK_USER_TEMPLATE = (
        "Global task: {task}\n\n"
        "Current total plan (status: [DONE]/[NOW]/[TODO]):\n{plan_formatted}\n\n"
        "System current subtask index (1-based): {subtask_number}\n"
        "System current subtask: {current_subtask}\n\n"
        "Current global text memory:\n{global_memory}\n\n"
        "Image layout: {num_milestone} milestone frame(s), then {num_window} "
        "current-subtask visual-memory frame(s) (evenly time-spaced, oldest -> "
        "newest), then 3 current images (left, wrist, right).\n\n"
        "Now produce your structured answer."
    )

    # ================================================================
    #  Init
    # ================================================================

    def __init__(
        self,
        vllm_url: str = "http://localhost:8001/v1",
        model_name: str = "your-vlm-model",
        max_tokens: int = 4096,
        temperature: float = 0.0,
        api_key: str | None = None,
        subtask_window_size: int = 32,
        max_context_frames: int = 128,
        allow_replan: bool = True,
        window_frame_interval: int = 20,
    ):
        self.vllm_url = vllm_url
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.subtask_window_size = max(1, int(subtask_window_size))
        self.max_context_frames = max(8, int(max_context_frames))
        self.allow_replan = allow_replan
        # Keep one frame every `window_frame_interval` observations in the window.
        self.window_frame_interval = max(1, int(window_frame_interval))

        self._call_count = 0
        self._last_reason = ""

        self.memory = StreamingMemory()

        # Per-subtask visual memory: every frame collected since the current
        # subtask started, plus the uniformly-downsampled window.
        self._subtask_all_frames: list[np.ndarray] = []
        self._subtask_window: list[np.ndarray] = []

        self._use_gemini = "idealab" in vllm_url or "vertex" in vllm_url

        if self._use_gemini:
            self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
            self._session = requests.Session()
            if "{model}" in vllm_url:
                self._gemini_url_template = vllm_url
            elif vllm_url.rstrip("/").endswith("generateContent"):
                self._gemini_url_template = vllm_url
            else:
                base = vllm_url.rstrip("/")
                self._gemini_url_template = (
                    f"{base}/models/{{model}}:generateContent"
                )
            logger.info(
                f"[VLM-Streaming] Using Gemini backend: {self._gemini_url_template}"
            )
        else:
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
            from urllib.parse import urlparse
            import httpx
            from openai import OpenAI

            # vLLM / OpenAI-compatible servers serve the API under /v1. The OpenAI
            # SDK appends "/chat/completions" to base_url, so a bare host:port
            # base_url POSTs to "/chat/completions" and gets a 404. Auto-append
            # /v1 when the URL has no path.
            if urlparse(vllm_url).path in ("", "/"):
                vllm_url = vllm_url.rstrip("/") + "/v1"
                logger.warning(
                    "[VLM-Streaming] base_url had no path; normalised to %s "
                    "(otherwise requests 404 at /chat/completions)", vllm_url
                )
            self.vllm_url = vllm_url

            # Multi-image requests are slow, so give a generous read timeout and a
            # tolerant connect timeout across subnets (the SDK default connect is
            # only 5s), with a couple of retries.
            self.client = OpenAI(
                base_url=vllm_url,
                api_key=self.api_key,
                timeout=httpx.Timeout(600.0, connect=20.0),
                max_retries=2,
            )
            logger.info(
                f"[VLM-Streaming] Using OpenAI-compatible backend: {vllm_url}"
            )

    # ================================================================
    #  Public interface
    # ================================================================

    def reset(self):
        """Reset all state at the start of each episode."""
        self.memory = StreamingMemory()
        self._subtask_all_frames = []
        self._subtask_window = []
        self._call_count = 0
        self._last_reason = ""
        logger.info("[VLM-Streaming] State reset for new episode")

    def needs_initial_plan(self) -> bool:
        return len(self.memory.total_plan) == 0

    @property
    def current_subtask(self) -> str:
        return self.memory.current_subtask

    @property
    def all_done(self) -> bool:
        return self.memory.all_subtasks_done

    def add_observation(self, wrist_img: np.ndarray):
        """Add a wrist-camera frame to the CURRENT subtask's visual memory.

        Call this every (or every few) env steps. The buffer is uniformly
        downsampled to `subtask_window_size` to preserve temporal coverage.
        """
        self._subtask_all_frames.append(wrist_img.copy())
        self._update_window()

    def plan(
        self,
        task_name: str,
        left_img: np.ndarray,
        wrist_img: np.ndarray,
        right_img: np.ndarray,
    ) -> list[str]:
        """Phase 1: produce the total plan and initialise memory."""
        self._call_count += 1

        user_text = self.PLANNING_USER_TEMPLATE.format(task=task_name)
        labeled = [
            ("Left camera", left_img),
            ("Wrist camera", wrist_img),
            ("Right camera", right_img),
        ]

        try:
            raw = self._call_vlm(self.PLANNING_SYSTEM_PROMPT, user_text, labeled)
            subtasks = self._parse_plan(raw)
        except Exception as exc:
            logger.warning(
                f"[VLM-Streaming] Phase-1 plan call failed: {_root_cause(exc)}"
            )
            subtasks = []

        if not subtasks:
            logger.warning("[VLM-Streaming] Empty plan, falling back to global task")
            subtasks = [task_name]

        self.memory.total_plan = subtasks
        self.memory.current_subtask_index = 0
        self.memory.last_progress = 0
        self.memory.global_memory = (
            f"Plan created with {len(subtasks)} subtasks. Starting subtask 1."
        )
        self.memory.milestone_frames = []
        # Fresh visual window for the first subtask.
        self._subtask_all_frames = [wrist_img.copy()]
        self._update_window()

        logger.info(
            f"[VLM-Streaming] Phase-1 plan ({len(subtasks)} subtasks): {subtasks}"
        )
        return subtasks

    def track_and_replan(
        self,
        task_name: str,
        left_img: np.ndarray,
        wrist_img: np.ndarray,
        right_img: np.ndarray,
    ) -> StreamingResult:
        """Phase 2: judge progress, optionally replan, update both memories.

        Mutates `self.memory` in place and returns the parsed StreamingResult.
        """
        self._call_count += 1

        if self.memory.all_subtasks_done:
            return StreamingResult(
                now_subtask="", progress=100, is_completed=True
            )

        plan_formatted = "\n".join(self.get_plan_lines())
        user_text = self.TRACK_USER_TEMPLATE.format(
            task=task_name,
            plan_formatted=plan_formatted,
            subtask_number=self.memory.current_subtask_index + 1,
            current_subtask=self.memory.current_subtask,
            global_memory=self.memory.global_memory or "(empty)",
            num_milestone=len(self.memory.milestone_frames),
            num_window=len(self._subtask_window),
        )

        labeled = self._build_labeled_images(left_img, wrist_img, right_img)
        system_prompt = self.TRACK_SYSTEM_PROMPT_HEAD + (
            self.TRACK_SYSTEM_PROMPT_REPLAN
            if self.allow_replan
            else self.TRACK_SYSTEM_PROMPT_NOREPLAN
        )

        try:
            raw = self._call_vlm(system_prompt, user_text, labeled)
        except Exception as exc:
            logger.warning(
                f"[VLM-Streaming] Phase-2 call failed: {_root_cause(exc)}"
            )
            return StreamingResult(
                now_subtask=self.memory.current_subtask,
                progress=self.memory.last_progress,
                is_completed=False,
            )

        result = self._parse_tracking(raw)
        self._apply_result(result, left_img, wrist_img, right_img)

        logger.info(
            "[VLM-Streaming] call=%d | replan=%s | plan=%s | now=#%d '%s' | "
            "progress=%d%% | completed=%s | mem='%s' | reason='%s'",
            self._call_count,
            result.replanned,
            [s[:24] for s in self.memory.total_plan],
            self.memory.current_subtask_index + 1,
            self.memory.current_subtask,
            self.memory.last_progress,
            result.is_completed,
            self.memory.global_memory[:80],
            result.reason[:80],
        )
        return result

    # ================================================================
    #  Result application (memory update rules)
    # ================================================================

    def _apply_result(self, result, left_img, wrist_img, right_img):
        prev_index = self.memory.current_subtask_index

        # 1) Replan: replace the plan if the model asked to and gave a valid one.
        if self.allow_replan and result.replanned and result.new_plan:
            self.memory.total_plan = result.new_plan

        # 2) Move the global cursor. With replanning the model chooses the index;
        #    without it the cursor only advances on completion.
        if self.allow_replan and result.now_index >= 0:
            new_index = max(0, min(result.now_index, len(self.memory.total_plan)))
            self.memory.current_subtask_index = new_index

        # 3) Global text memory always reflects the latest summary.
        if result.global_memory:
            self.memory.global_memory = result.global_memory
        self._last_reason = result.reason
        self.memory.last_progress = result.progress

        # 4) Completion advances the cursor by one.
        if result.is_completed and not self.memory.all_subtasks_done:
            self.memory.current_subtask_index += 1
            self.memory.last_progress = 0

        # 5) If the cursor moved, reset the per-subtask visual window. Only
        #    snapshot a milestone when we moved FORWARD (a subtask was finished);
        #    a backward move (the model decided a step regressed/failed) just
        #    re-opens that subtask without recording a false completion.
        new_index = self.memory.current_subtask_index
        if new_index != prev_index:
            if new_index > prev_index:
                self.memory.milestone_frames.append(wrist_img.copy())
            # If we jumped backward past earlier milestones, drop the stale ones
            # so milestones stay consistent with "subtasks believed finished".
            elif new_index < prev_index:
                self.memory.milestone_frames = self.memory.milestone_frames[:new_index]
            self._subtask_all_frames = [wrist_img.copy()]
            self._update_window()

    # ================================================================
    #  Visual window management
    # ================================================================

    def _update_window(self):
        """Build the per-subtask visual window from all collected frames.

        Policy:
          * Sub-sample the subtask history at a fixed temporal interval, keeping
            one frame every `window_frame_interval` observations (e.g. 1 / 20).
          * Keep the most recent `window_size` of those strided frames so the
            window slides forward as the subtask runs.
          * If strided sampling does not yield enough frames to fill the window
            (the subtask is still short), fall back to uniformly sampling the
            full history so the window capacity is used instead of left empty.

        Frames in the window are always ordered oldest -> newest.
        """
        total = len(self._subtask_all_frames)
        win = self.subtask_window_size
        if total <= win:
            # Cannot overflow even taking every frame -> keep them all.
            self._subtask_window = list(self._subtask_all_frames)
            return

        # 1 frame every `interval` observations (indices 0, interval, 2*interval...).
        strided = list(range(0, total, self.window_frame_interval))
        if len(strided) >= win:
            # Window is filled by strided sampling -> keep the most recent `win`.
            sel = strided[-win:]
        else:
            # Not enough strided frames to fill the window -> uniform sampling.
            sel = np.linspace(0, total - 1, win, dtype=int).tolist()
        self._subtask_window = [self._subtask_all_frames[i] for i in sel]

    def _build_labeled_images(self, left_img, wrist_img, right_img):
        """Assemble the image list, enforcing the max-context-frames budget.

        Order: milestones -> subtask window -> 3 current images. The 3 current
        images are never dropped; we trim the window first, then milestones.
        """
        current = [
            ("Now: Left camera", left_img),
            ("Now: Wrist camera", wrist_img),
            ("Now: Right camera", right_img),
        ]
        budget = self.max_context_frames - len(current)

        milestones = list(self.memory.milestone_frames)
        window = list(self._subtask_window)

        # Trim the subtask window first if we are over budget, by uniformly
        # sub-sampling it (keeps temporal coverage, oldest -> newest).
        if len(milestones) + len(window) > budget:
            allowed_window = max(0, budget - len(milestones))
            if allowed_window == 0:
                window = []
            elif allowed_window < len(window):
                idx = np.linspace(0, len(window) - 1, allowed_window, dtype=int)
                window = [window[i] for i in idx]
        # Then trim milestones (keep the most recent ones).
        if len(milestones) + len(window) > budget:
            keep = max(0, budget - len(window))
            milestones = milestones[len(milestones) - keep:] if keep > 0 else []

        labeled = []
        n_ms = len(milestones)
        for i, img in enumerate(milestones):
            labeled.append((f"Milestone {i + 1}/{n_ms} (finished subtask)", img))
        # Window frames are evenly spaced in time, ordered oldest -> newest; the
        # last one is the closest to the present.
        n_win = len(window)
        for i, img in enumerate(window):
            labeled.append((f"Subtask history {i + 1}/{n_win} (old->new)", img))
        labeled.extend(current)
        return labeled

    # ================================================================
    #  Summary helpers (for video overlay / logging)
    # ================================================================

    def get_plan_lines(self):
        """Plan lines with [DONE]/[NOW xx%]/[TODO] markers for the video panel."""
        if not self.memory.total_plan:
            return ["(no plan yet)"]
        lines = []
        for i, subtask in enumerate(self.memory.total_plan):
            if i < self.memory.current_subtask_index:
                marker = "[DONE]"
            elif i == self.memory.current_subtask_index:
                marker = "[NOW %d%%]" % self.memory.last_progress
            else:
                marker = "[TODO]"
            lines.append("%s %d. %s" % (marker, i + 1, subtask))
        return lines

    def get_status_summary(self) -> str:
        return (
            f"Subtask #{self.memory.current_subtask_index + 1}/"
            f"{len(self.memory.total_plan)} ({self.memory.last_progress}%) | "
            f"window={len(self._subtask_window)}/{self.subtask_window_size} | "
            f"milestones={len(self.memory.milestone_frames)}\n"
            f"Memory: {self.memory.global_memory[:120]}"
        )

    # ================================================================
    #  Parsing helpers
    # ================================================================

    @staticmethod
    def _parse_plan(text: str) -> list[str]:
        if not text:
            return []
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        plan_match = re.search(r"\[Total Plan\]\s*\n(.*)", text, re.DOTALL)
        block = plan_match.group(1) if plan_match else text
        subtasks = []
        for line in block.strip().split("\n"):
            cleaned = re.sub(r"^\s*\d+[\.\)]\s*", "", line).strip()
            cleaned = re.sub(r"^\*+\s*|\s*\*+$", "", cleaned).strip()
            cleaned = re.sub(r"^[-*]\s+", "", cleaned).strip()
            # Stop if we run into the next section header.
            if cleaned.startswith("[") and cleaned.endswith("]"):
                break
            if cleaned:
                subtasks.append(cleaned)
        return subtasks

    @classmethod
    def _parse_tracking(cls, text: str) -> StreamingResult:
        result = StreamingResult()
        if not text:
            return result
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

        status_match = re.search(
            r"\[Plan Status\]\s*\n\s*(KEEP|REPLAN)", text, re.IGNORECASE
        )
        if status_match:
            result.replanned = status_match.group(1).upper() == "REPLAN"

        plan_match = re.search(
            r"\[Total Plan\]\s*\n(.+?)(?=\n\s*\[Current Subtask\]|\Z)",
            text,
            re.DOTALL,
        )
        if plan_match:
            result.new_plan = cls._parse_plan(
                "[Total Plan]\n" + plan_match.group(1)
            )

        subtask_match = re.search(
            r"\[Current Subtask\]\s*\n(.+?)(?=\n\s*\[|\Z)", text, re.DOTALL
        )
        if subtask_match:
            raw_sub = subtask_match.group(1).strip()
            idx_match = re.match(r"\s*(\d+)\s*[\.\)]\s*(.*)", raw_sub, re.DOTALL)
            if idx_match:
                result.now_index = int(idx_match.group(1)) - 1  # to 0-based
                result.now_subtask = idx_match.group(2).strip()
            else:
                result.now_subtask = raw_sub

        progress_match = re.search(r"\[Progress\]\s*\n\s*(\d+)", text)
        if progress_match:
            result.progress = max(0, min(100, int(progress_match.group(1))))

        completed_match = re.search(
            r"\[Completed\]\s*\n\s*(true|false)", text, re.IGNORECASE
        )
        if completed_match:
            result.is_completed = completed_match.group(1).lower() == "true"

        mem_match = re.search(
            r"\[Global Memory\]\s*\n(.+?)(?=\n\s*\[|\Z)", text, re.DOTALL
        )
        if mem_match:
            result.global_memory = mem_match.group(1).strip()

        reason_match = re.search(
            r"\[Reason\]\s*\n(.+?)(?=\n\s*\[|\Z)", text, re.DOTALL
        )
        if reason_match:
            result.reason = reason_match.group(1).strip()

        if result.progress >= 100:
            result.is_completed = True

        return result

    # ================================================================
    #  Image encoding
    # ================================================================

    @staticmethod
    def _encode_image_b64(img: np.ndarray) -> str:
        if img.dtype != np.uint8:
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    @staticmethod
    def _encode_image_data_uri(img: np.ndarray) -> str:
        return (
            "data:image/jpeg;base64,"
            + VLMStreamingPlanner._encode_image_b64(img)
        )

    # ================================================================
    #  Unified VLM call (labeled images)
    # ================================================================

    def _call_vlm(self, system_prompt, user_text, labeled_images):
        if self._use_gemini:
            return self._call_gemini(system_prompt, user_text, labeled_images)
        return self._call_openai(system_prompt, user_text, labeled_images)

    @retry(
        wait=wait_exponential(multiplier=2, min=4, max=30),
        stop=stop_after_attempt(5),
    )
    def _call_gemini(self, system_prompt, user_text, labeled_images):
        url = self._gemini_url_template.format(model=self.model_name)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        parts = [{"text": f"System instruction:\n{system_prompt}\n\n"}]
        for label, img in labeled_images:
            parts.append({"text": f"{label}: "})
            parts.append(
                {
                    "inlineData": {
                        "data": self._encode_image_b64(img),
                        "mimeType": "image/jpeg",
                    }
                }
            )
        parts.append({"text": user_text})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"maxOutputTokens": self.max_tokens},
        }

        response = self._session.post(
            url, headers=headers, json=payload, timeout=180
        )
        if response.status_code != 200:
            body_preview = response.text[:500] if response.text else "(empty)"
            logger.warning(
                f"[VLM-Streaming/Gemini] HTTP {response.status_code}: {body_preview}"
            )
        response.raise_for_status()

        res_data = response.json()
        try:
            return res_data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as err:
            finish_reason = ""
            try:
                finish_reason = res_data["candidates"][0].get(
                    "finishReason", "unknown"
                )
            except Exception:
                pass
            logger.warning(
                f"[VLM-Streaming/Gemini] Parse failed (finishReason={finish_reason}): "
                f"{err} | raw: {json.dumps(res_data, ensure_ascii=False)[:500]}"
            )
            raise ValueError(
                f"Gemini response parse failed (finishReason={finish_reason})"
            )

    def _call_openai(self, system_prompt, user_text, labeled_images):
        user_content = []
        for label, img in labeled_images:
            user_content.append({"type": "text", "text": f"{label}:"})
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": self._encode_image_data_uri(img)},
                }
            )
        user_content.append({"type": "text", "text": user_text})

        kwargs = dict(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

        # Disable "thinking"/reasoning mode for ALL vLLM backends (not only
        # localhost). Qwen3.x models reason by default, which is slow, can exhaust
        # max_tokens, and pollutes the structured output -> request timeouts.
        # Unused chat_template_kwargs are ignored by templates that don't read
        # them, so this stays safe for non-Qwen models.
        kwargs["extra_body"] = {
            "chat_template_kwargs": {
                "enable_thinking": False,
                "thinking": False,
            },
        }

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content


def _root_cause(exc: Exception) -> str:
    root = exc
    if hasattr(exc, "last_attempt"):
        inner = exc.last_attempt.exception()
        if inner is not None:
            root = inner
    return f"{type(root).__name__}: {root}"
