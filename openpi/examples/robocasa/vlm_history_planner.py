from __future__ import annotations

"""
VLM History Planner — History-window based subtask planner.

Design:
  - Maintains a fixed-size window of historical observation images.
  - Every N steps, sends: task instruction + history images + current 3 images → VLM.
  - VLM outputs the next subtask to execute.
  - When the window is full, uniformly samples from all collected frames to keep
    the window at the configured max size, preserving temporal coverage.

The history stores ONE representative image per observation step (wrist camera),
so 30 history slots = 30 past wrist-camera frames at different timesteps.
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

logger = logging.getLogger("vlm_history_planner")
logger.setLevel(logging.INFO)


class VLMHistoryPlanner:
    """VLM planner that uses a sliding history window of images."""

    # ================================================================
    #  Prompts
    # ================================================================

    SYSTEM_PROMPT = (
        "You are a household robot task planner with visual memory. "
        "You observe the environment through cameras and have access to "
        "a history of past observations showing what the robot has done so far.\n\n"
        "You are given:\n"
        "- The overall task instruction\n"
        "- A sequence of HISTORY images showing past observations (oldest to newest) "
        "— these show what the robot has already accomplished\n"
        "- Three CURRENT observation images (left camera, wrist camera, right camera) "
        "showing the present state\n\n"
        "Your job is to:\n"
        "1. Analyze what has already been done based on the history\n"
        "2. Analyze the current state from the current images\n"
        "3. Determine the NEXT immediate subtask the robot should execute\n\n"
        "The subtask should be a short, concrete, imperative sentence describing "
        "one atomic action (e.g., \"Pick up the bowl from the counter\", "
        "\"Place the bowl into the microwave\").\n\n"
        "You MUST reply using exactly this format:\n"
        "[Next Subtask]\n"
        "<one concrete subtask sentence>\n\n"
        "[Reasoning]\n"
        "<brief explanation of what has been done and why this is the next step>"
    )

    USER_TEMPLATE = (
        "The first {num_history} images are HISTORY observations (oldest to newest), "
        "showing what the robot has done so far.\n\n"
        "The last 3 images are CURRENT observations:\n"
        "- Current Left camera\n"
        "- Current Wrist camera\n"
        "- Current Right camera\n\n"
        "Global task: {task}\n\n"
        "Based on the history and current state, what is the NEXT subtask?\n\n"
        "[Next Subtask]\n"
        "(one concrete subtask)\n\n"
        "[Reasoning]\n"
        "(brief explanation)"
    )

    # ================================================================
    #  Init
    # ================================================================

    def __init__(
        self,
        vllm_url="http://localhost:8001/v1",
        model_name="your-vlm-model",
        max_tokens=4096,
        temperature=0.0,
        api_key=None,
        history_window_size=30,
    ):
        self.vllm_url = vllm_url
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.history_window_size = history_window_size
        self._call_count = 0
        self._last_reasoning = ""

        # History storage: list of all collected frames (wrist camera)
        self._all_history_frames = []
        # Current windowed history (uniformly sampled from _all_history_frames)
        self._history_window = []

        self._current_subtask = ""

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
                    base + "/models/{model}:generateContent"
                )
            logger.info(
                "[VLM-History] Using Gemini backend: %s",
                self._gemini_url_template,
            )
        else:
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
            from openai import OpenAI

            self.client = OpenAI(base_url=vllm_url, api_key=self.api_key)
            logger.info(
                "[VLM-History] Using OpenAI-compatible backend: %s", vllm_url
            )

    # ================================================================
    #  Public interface
    # ================================================================

    def reset(self):
        """Reset all state at the start of each episode."""
        self._all_history_frames = []
        self._history_window = []
        self._current_subtask = ""
        self._call_count = 0
        self._last_reasoning = ""
        logger.info("[VLM-History] Reset for new episode")

    @property
    def current_subtask(self):
        return self._current_subtask

    def add_observation(self, wrist_img: np.ndarray):
        """Add a wrist camera observation to the history buffer.

        Should be called every step (or every few steps) to build up history.
        The history is uniformly downsampled when it exceeds the window size.
        """
        self._all_history_frames.append(wrist_img.copy())
        self._update_window()

    def predict(
        self,
        task_name: str,
        left_img: np.ndarray,
        wrist_img: np.ndarray,
        right_img: np.ndarray,
    ) -> str:
        """Call VLM with history window + current images to get next subtask.

        Returns the predicted next subtask string.
        """
        self._call_count += 1

        user_text = self.USER_TEMPLATE.format(
            task=task_name,
            num_history=len(self._history_window),
        )

        # Build image list: history (oldest→newest) + current 3
        all_images = list(self._history_window) + [left_img, wrist_img, right_img]

        try:
            raw = self._call_vlm(self.SYSTEM_PROMPT, user_text, all_images)
        except Exception as exc:
            logger.warning(
                "[VLM-History] Call failed: %s", _root_cause(exc)
            )
            return self._current_subtask or task_name

        subtask, reasoning = self._parse_response(raw)

        if subtask:
            self._current_subtask = subtask
        elif not self._current_subtask:
            self._current_subtask = task_name

        self._last_reasoning = reasoning

        logger.info(
            "[VLM-History] Predict | "
            "history_frames=%d/%d (window=%d) | "
            "subtask='%s' | "
            "reasoning='%s'",
            len(self._all_history_frames),
            len(self._all_history_frames),
            len(self._history_window),
            self._current_subtask,
            reasoning[:80],
        )
        return self._current_subtask

    # ================================================================
    #  Summary helpers (for video overlay / logging)
    # ================================================================

    def get_status_summary(self) -> str:
        """Return a compact text summary of the current planner state."""
        return (
            f"History: {len(self._history_window)}/{self.history_window_size} frames "
            f"(total collected: {len(self._all_history_frames)})\n"
            f"Subtask: {self._current_subtask}\n"
            f"Reasoning: {self._last_reasoning[:100]}"
        )

    # ================================================================
    #  History window management
    # ================================================================

    def _update_window(self):
        """Uniformly sample from all collected frames to maintain window size."""
        total = len(self._all_history_frames)
        if total <= self.history_window_size:
            self._history_window = list(self._all_history_frames)
        else:
            # Uniformly sample indices to keep temporal coverage
            indices = np.linspace(0, total - 1, self.history_window_size, dtype=int)
            self._history_window = [self._all_history_frames[i] for i in indices]

    # ================================================================
    #  Parsing helpers
    # ================================================================

    @staticmethod
    def _parse_response(text):
        """Parse VLM response into (subtask, reasoning)."""
        subtask = ""
        reasoning = ""

        if not text:
            return subtask, reasoning

        # Remove think tags if present
        text = re.sub(r"", "", text, flags=re.DOTALL).strip()

        subtask_match = re.search(
            r"\[Next Subtask\]\s*\n(.+?)(?=\n\s*\[|\Z)",
            text,
            re.DOTALL,
        )
        if subtask_match:
            subtask = subtask_match.group(1).strip()
            # Clean up any markdown or numbering
            subtask = re.sub(r"^\d+[\.\)]\s*", "", subtask).strip()
            subtask = re.sub(r"^\*+\s*|\s*\*+$", "", subtask).strip()

        reasoning_match = re.search(
            r"\[Reasoning\]\s*\n(.+?)(?=\n\s*\[|\Z)",
            text,
            re.DOTALL,
        )
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()

        return subtask, reasoning

    # ================================================================
    #  Image encoding
    # ================================================================

    @staticmethod
    def _encode_image_b64(img):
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
    def _encode_image_data_uri(img):
        return (
            "data:image/jpeg;base64,"
            + VLMHistoryPlanner._encode_image_b64(img)
        )

    # ================================================================
    #  Unified VLM call
    # ================================================================

    def _call_vlm(self, system_prompt, user_text, images):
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
    def _call_gemini(self, system_prompt, user_text, images):
        url = self._gemini_url_template.format(model=self.model_name)
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self.api_key,
        }

        parts = [{"text": "System instruction:\n" + system_prompt + "\n\n"}]

        num_history = len(images) - 3
        for i, img in enumerate(images):
            if i < num_history:
                label = "History frame %d/%d" % (i + 1, num_history)
            else:
                current_idx = i - num_history
                labels = ["Current: Left camera", "Current: Wrist camera", "Current: Right camera"]
                label = labels[current_idx]
            parts.append({"text": label + ": "})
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
            url, headers=headers, json=payload, timeout=180
        )
        if response.status_code != 200:
            body_preview = response.text[:500] if response.text else "(empty)"
            logger.warning(
                "[VLM-History/Gemini] HTTP %d: %s",
                response.status_code,
                body_preview,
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
                "[VLM-History/Gemini] Parse failed (finishReason=%s): "
                "%s | raw: %s",
                finish_reason,
                err,
                json.dumps(res_data, ensure_ascii=False)[:500],
            )
            raise ValueError(
                "Gemini response parse failed (finishReason=%s)" % finish_reason
            )

    # ----------------------------------------------------------------
    #  OpenAI-compatible backend
    # ----------------------------------------------------------------

    def _call_openai(self, system_prompt, user_text, images):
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


def _root_cause(exc):
    """Extract the root cause from a potentially wrapped RetryError."""
    root = exc
    if hasattr(exc, "last_attempt"):
        inner = exc.last_attempt.exception()
        if inner is not None:
            root = inner
    return "%s: %s" % (type(root).__name__, root)
