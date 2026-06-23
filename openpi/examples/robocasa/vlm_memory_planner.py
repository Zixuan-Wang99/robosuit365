from __future__ import annotations

"""
VLM Memory Planner — Two-phase hierarchical planner with structured memory.

Phase 1 (Planning):
  - Triggered at the very first step of an episode.
  - Input:  global task instruction + 3 current camera images.
  - Output: total_plan (ordered list of subtasks).

Phase 2 (Tracking):
  - Triggered every N steps after Phase 1.
  - Input:  global task + history (total_plan, current subtask,
            3 reference images from subtask start) + 3 current images.
  - Output: current subtask name + progress (0-100) + is_completed (bool).

Memory update rules:
  - When is_completed=True  → advance to next subtask, snapshot current images
                               as new reference, reset progress to 0.
  - When is_completed=False → only update progress value; no other changes.

Backend selection (reuses VLMPlanner conventions):
  - URL contains "idealab" or "vertex" → Gemini REST API
  - Otherwise → OpenAI-compatible SDK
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

logger = logging.getLogger("vlm_memory_planner")
logger.setLevel(logging.INFO)


@dataclasses.dataclass
class PlannerMemory:
    """Structured memory maintained across an episode."""

    total_plan: list[str] = dataclasses.field(default_factory=list)
    current_subtask_index: int = 0
    subtask_start_images: Optional[list[np.ndarray]] = None  # [left, wrist, right]
    last_progress: int = 0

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
class TrackingResult:
    """Parsed output from Phase 2 (tracking) call."""

    now_subtask: str = ""
    progress: int = 0
    is_completed: bool = False
    reason: str = ""


class VLMMemoryPlanner:
    """Two-phase VLM planner with persistent structured memory."""

    # ================================================================
    #  Prompts
    # ================================================================

    PLANNING_SYSTEM_PROMPT = (
        "You are a household robot task planner. You observe the environment "
        "through three cameras (left view, wrist/gripper view, right view).\n\n"
        "Given a high-level task instruction and the current visual observations, "
        "decompose the task into an ordered list of subtasks that the robot should "
        "execute sequentially to complete the full task.\n\n"
        "Each subtask should be a short, concrete, imperative sentence describing "
        "one atomic action (e.g., \"Pick up the bowl from the counter\", "
        "\"Place the bowl into the microwave\").\n\n"
        "Output between 2 and 8 subtasks. Do NOT include any explanation.\n\n"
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

    TRACKING_SYSTEM_PROMPT = (
        "You are a household robot progress tracker. You observe the environment "
        "through three cameras (left view, wrist/gripper view, right view).\n\n"
        "You are given:\n"
        "- The overall task instruction\n"
        "- A pre-planned list of subtasks (total plan) for context\n"
        "- The CURRENT subtask that the robot is executing right now "
        "(this is FIXED by the system -- you MUST NOT change it)\n"
        "- Three REFERENCE images from when this subtask started\n"
        "- Three CURRENT observation images showing the latest state\n\n"
        "Your ONLY job is to:\n"
        "1. Compare the REFERENCE images with the CURRENT images\n"
        "2. Estimate progress on the CURRENT subtask (0-100 integer)\n"
        "3. Judge whether the CURRENT subtask is fully completed\n\n"
        "CRITICAL RULES:\n"
        "- You MUST output the EXACT same subtask text that is given to you "
        "as 'Current subtask'. Do NOT output a different subtask.\n"
        "- The subtask execution order is strictly controlled by the system. "
        "Even if you think a different subtask is being executed, you MUST "
        "evaluate ONLY the given current subtask.\n"
        "- The robot follows the total plan in strict sequential order. "
        "It will NOT skip or reorder subtasks.\n"
        "- Focus on visual differences between reference and current images "
        "to judge progress of the CURRENT subtask only.\n\n"
        "Progress guidelines:\n"
        "- 0: no visible change from reference images\n"
        "- 1-30: early stage, robot is approaching or orienting toward target\n"
        "- 31-70: mid stage, robot is actively manipulating the object\n"
        "- 71-99: near completion, object is almost in target state\n"
        "- 100: subtask is fully completed, the goal state is achieved\n\n"
        "Only set Completed to true when you are confident the subtask goal "
        "has been fully achieved. If in doubt, set false.\n\n"
        "You MUST reply using exactly this format:\n"
        "[Current Subtask]\n"
        "<MUST be the exact same text as the given current subtask>\n\n"
        "[Progress]\n"
        "<integer 0-100>\n\n"
        "[Completed]\n"
        "<true or false>\n\n"
        "[Reason]\n"
        "<brief explanation of what changed between reference and current images>"
    )

    TRACKING_USER_TEMPLATE = (
        "The first three images are REFERENCE images from when the current "
        "subtask started:\n"
        "- Image 1 (ref): Left camera at subtask start\n"
        "- Image 2 (ref): Wrist camera at subtask start\n"
        "- Image 3 (ref): Right camera at subtask start\n\n"
        "The next three images are CURRENT observations:\n"
        "- Image 4 (now): Left camera now\n"
        "- Image 5 (now): Wrist camera now\n"
        "- Image 6 (now): Right camera now\n\n"
        "Global task: {task}\n\n"
        "Total Plan (for context, executed in strict order):\n{total_plan_formatted}\n\n"
        ">>> CURRENT SUBTASK (#{subtask_number}): {current_subtask} <<<\n\n"
        "IMPORTANT: You MUST evaluate ONLY the above subtask. Output it exactly as shown.\n\n"
        "[Current Subtask]\n"
        "(copy the exact subtask text above)\n\n"
        "[Progress]\n"
        "(0-100 integer)\n\n"
        "[Completed]\n"
        "(true or false)\n\n"
        "[Reason]\n"
        "(brief explanation)"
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
    ):
        self.vllm_url = vllm_url
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._call_count = 0
        self._last_reason = ""

        self.memory = PlannerMemory()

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
                f"[VLM-Memory] Using Gemini backend: {self._gemini_url_template}"
            )
        else:
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
            from openai import OpenAI

            self.client = OpenAI(base_url=vllm_url, api_key=self.api_key)
            logger.info(
                f"[VLM-Memory] Using OpenAI-compatible backend: {vllm_url}"
            )

    # ================================================================
    #  Public interface
    # ================================================================

    def reset(self):
        """Reset all state at the start of each episode."""
        self.memory = PlannerMemory()
        self._call_count = 0
        self._last_reason = ""
        logger.info("[VLM-Memory] Memory reset for new episode")

    def needs_initial_plan(self) -> bool:
        """Return True if Phase 1 (planning) has not been done yet."""
        return len(self.memory.total_plan) == 0

    @property
    def current_subtask(self) -> str:
        return self.memory.current_subtask

    def plan(
        self,
        task_name: str,
        left_img: np.ndarray,
        wrist_img: np.ndarray,
        right_img: np.ndarray,
    ) -> list[str]:
        """Phase 1: Generate the total plan (subtask list).

        Also initialises subtask_start_images to the current observation.
        """
        self._call_count += 1

        user_text = self.PLANNING_USER_TEMPLATE.format(task=task_name)
        images = [left_img, wrist_img, right_img]

        try:
            raw = self._call_vlm(
                self.PLANNING_SYSTEM_PROMPT, user_text, images
            )
        except Exception as exc:
            logger.warning(
                f"[VLM-Memory] Phase-1 plan call failed: {_root_cause(exc)}"
            )
            self.memory.total_plan = [task_name]
            self.memory.current_subtask_index = 0
            self.memory.subtask_start_images = [
                img.copy() for img in images
            ]
            self.memory.last_progress = 0
            return self.memory.total_plan

        subtasks = self._parse_plan(raw)
        if not subtasks:
            logger.warning(
                f"[VLM-Memory] Failed to parse plan, using global task. "
                f"Raw: '{raw[:300]}'"
            )
            subtasks = [task_name]

        self.memory.total_plan = subtasks
        self.memory.current_subtask_index = 0
        self.memory.subtask_start_images = [img.copy() for img in images]
        self.memory.last_progress = 0

        logger.info(
            f"[VLM-Memory] Phase-1 plan generated ({len(subtasks)} subtasks): "
            f"{subtasks}"
        )
        return subtasks

    def track(
        self,
        task_name: str,
        left_img: np.ndarray,
        wrist_img: np.ndarray,
        right_img: np.ndarray,
    ) -> TrackingResult:
        """Phase 2: Track progress of the current subtask.

        Returns a TrackingResult. Does NOT automatically advance the subtask;
        the caller should call advance_subtask() when result.is_completed is True.
        """
        self._call_count += 1

        if self.memory.all_subtasks_done:
            return TrackingResult(
                now_subtask="", progress=100, is_completed=True
            )

        plan_text = "\n".join(
            f"{i + 1}. {s}" for i, s in enumerate(self.memory.total_plan)
        )
        user_text = self.TRACKING_USER_TEMPLATE.format(
            task=task_name,
            total_plan_formatted=plan_text,
            subtask_number=self.memory.current_subtask_index + 1,
            current_subtask=self.memory.current_subtask,
        )

        ref_images = self.memory.subtask_start_images or []
        current_images = [left_img, wrist_img, right_img]
        all_images = ref_images + current_images  # 6 images total

        try:
            raw = self._call_vlm(
                self.TRACKING_SYSTEM_PROMPT, user_text, all_images
            )
        except Exception as exc:
            logger.warning(
                f"[VLM-Memory] Phase-2 track call failed: {_root_cause(exc)}"
            )
            return TrackingResult(
                now_subtask=self.memory.current_subtask,
                progress=self.memory.last_progress,
                is_completed=False,
            )

        result = self._parse_tracking(raw)

        # Force subtask to match memory — the execution order is strictly controlled
        result.now_subtask = self.memory.current_subtask

        self.memory.last_progress = result.progress
        self._last_reason = result.reason  # store for video overlay

        logger.info(
            f"[VLM-Memory] Phase-2 track | "
            f"plan={[s[:30] for s in self.memory.total_plan]} | "
            f"memory_subtask=#{self.memory.current_subtask_index + 1} "
            f"'{self.memory.current_subtask}' | "
            f"vlm_output_subtask='{result.now_subtask}' | "
            f"progress={result.progress}% | "
            f"completed={result.is_completed} | "
            f"reason='{result.reason[:80]}'"
        )
        return result

    def advance_subtask(
        self,
        left_img: np.ndarray,
        wrist_img: np.ndarray,
        right_img: np.ndarray,
    ):
        """Advance to the next subtask in the plan.

        Call this when Phase 2 returns is_completed=True.
        Snapshots the current images as the new subtask's reference.
        """
        old_idx = self.memory.current_subtask_index
        old_subtask = self.memory.current_subtask

        self.memory.current_subtask_index += 1
        self.memory.subtask_start_images = [
            img.copy() for img in [left_img, wrist_img, right_img]
        ]
        self.memory.last_progress = 0

        new_subtask = self.memory.current_subtask
        logger.info(
            f"[VLM-Memory] Subtask advanced: #{old_idx + 1} '{old_subtask}' "
            f"→ #{self.memory.current_subtask_index + 1} '{new_subtask}'"
        )

    # ================================================================
    #  Summary helpers (for video overlay / logging)
    # ================================================================

    def get_status_summary(self) -> str:
        """Return a compact text summary of the current planner state."""
        if not self.memory.total_plan:
            return "No plan yet"
        plan_lines = []
        for i, subtask in enumerate(self.memory.total_plan):
            if i < self.memory.current_subtask_index:
                marker = "✓"
            elif i == self.memory.current_subtask_index:
                marker = f"► ({self.memory.last_progress}%)"
            else:
                marker = "○"
            plan_lines.append(f"{marker} {i + 1}. {subtask}")
        return "\n".join(plan_lines)

    def get_plan_lines(self):
        """Return a list of plan line strings with status markers.

        Used by the video overlay to render each subtask with color coding.
        """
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

    # ================================================================
    #  Parsing helpers
    # ================================================================

    @staticmethod
    def _parse_plan(text: str) -> list[str]:
        """Parse Phase 1 output into a list of subtask strings."""
        if not text:
            return []

        text = re.sub(r"", "", text, flags=re.DOTALL).strip()

        plan_match = re.search(
            r"\[Total Plan\]\s*\n(.*)", text, re.DOTALL
        )
        block = plan_match.group(1) if plan_match else text

        subtasks = []
        for line in block.strip().split("\n"):
            cleaned = re.sub(r"^\s*\d+[\.\)]\s*", "", line).strip()
            cleaned = re.sub(r"^\*+\s*|\s*\*+$", "", cleaned).strip()
            cleaned = re.sub(r"^[-*]\s+", "", cleaned).strip()
            if cleaned:
                subtasks.append(cleaned)

        return subtasks

    @staticmethod
    def _parse_tracking(text: str) -> TrackingResult:
        """Parse Phase 2 output into a TrackingResult."""
        result = TrackingResult()
        if not text:
            return result

        text = re.sub(r"", "", text, flags=re.DOTALL).strip()

        subtask_match = re.search(
            r"\[Current Subtask\]\s*\n(.+?)(?=\n\s*\[|\Z)",
            text,
            re.DOTALL,
        )
        if subtask_match:
            result.now_subtask = subtask_match.group(1).strip()

        progress_match = re.search(
            r"\[Progress\]\s*\n\s*(\d+)", text
        )
        if progress_match:
            val = int(progress_match.group(1))
            result.progress = max(0, min(100, val))

        completed_match = re.search(
            r"\[Completed\]\s*\n\s*(true|false)", text, re.IGNORECASE
        )
        if completed_match:
            result.is_completed = completed_match.group(1).lower() == "true"

        reason_match = re.search(
            r"\[Reason\]\s*\n(.+?)(?=\n\s*\[|\Z)",
            text,
            re.DOTALL,
        )
        if reason_match:
            result.reason = reason_match.group(1).strip()

        if result.progress >= 100:
            result.is_completed = True

        return result

    # ================================================================
    #  Image encoding (same as VLMPlanner)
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
            f"data:image/jpeg;base64,"
            f"{VLMMemoryPlanner._encode_image_b64(img)}"
        )

    # ================================================================
    #  Unified VLM call (dispatches to Gemini or OpenAI)
    # ================================================================

    def _call_vlm(
        self,
        system_prompt: str,
        user_text: str,
        images: list[np.ndarray],
    ) -> str:
        """Call the VLM backend with a system prompt, user text, and images."""
        if self._use_gemini:
            return self._call_gemini(system_prompt, user_text, images)
        return self._call_openai(system_prompt, user_text, images)

    # ----------------------------------------------------------------
    #  Gemini backend
    # ----------------------------------------------------------------

    @retry(
        wait=wait_exponential(multiplier=2, min=4, max=30),
        stop=stop_after_attempt(5),
    )
    def _call_gemini(
        self,
        system_prompt: str,
        user_text: str,
        images: list[np.ndarray],
    ) -> str:
        url = self._gemini_url_template.format(model=self.model_name)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        parts = [{"text": f"System instruction:\n{system_prompt}\n\n"}]

        image_labels = self._make_image_labels(len(images))
        for label, img in zip(image_labels, images):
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
            "generationConfig": {
                "maxOutputTokens": self.max_tokens,
            },
        }

        response = self._session.post(
            url, headers=headers, json=payload, timeout=120
        )
        if response.status_code != 200:
            body_preview = response.text[:500] if response.text else "(empty)"
            logger.warning(
                f"[VLM-Memory/Gemini] HTTP {response.status_code}: {body_preview}"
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
                f"[VLM-Memory/Gemini] Parse failed (finishReason={finish_reason}): "
                f"{err} | raw: {json.dumps(res_data, ensure_ascii=False)[:500]}"
            )
            raise ValueError(
                f"Gemini response parse failed (finishReason={finish_reason})"
            )

    # ----------------------------------------------------------------
    #  OpenAI-compatible backend
    # ----------------------------------------------------------------

    def _call_openai(
        self,
        system_prompt: str,
        user_text: str,
        images: list[np.ndarray],
    ) -> str:
        user_content = []
        for img in images:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": self._encode_image_data_uri(img)
                    },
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

        base_url_str = str(self.client.base_url)
        if "127.0.0.1" in base_url_str or "localhost" in base_url_str:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {
                    "enable_thinking": False,
                    "thinking": False,
                },
            }

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content

    # ----------------------------------------------------------------
    #  Helpers
    # ----------------------------------------------------------------

    @staticmethod
    def _make_image_labels(count: int) -> list[str]:
        """Generate descriptive labels for each image passed to the VLM."""
        if count == 3:
            return ["Left camera", "Wrist camera", "Right camera"]
        if count == 6:
            return [
                "Ref: Left camera (subtask start)",
                "Ref: Wrist camera (subtask start)",
                "Ref: Right camera (subtask start)",
                "Now: Left camera",
                "Now: Wrist camera",
                "Now: Right camera",
            ]
        return [f"Image {i + 1}" for i in range(count)]


def _root_cause(exc: Exception) -> str:
    """Extract the root cause from a potentially wrapped RetryError."""
    root = exc
    if hasattr(exc, "last_attempt"):
        inner = exc.last_attempt.exception()
        if inner is not None:
            root = inner
    return f"{type(root).__name__}: {root}"
