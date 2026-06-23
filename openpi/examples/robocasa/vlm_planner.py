from __future__ import annotations

"""
VLM Planner with persistent memory.
Calls an external VLM via OpenAI-compatible API or Gemini (idealab vertex proxy)
for periodic subtask prediction.

Input format:
  - 3 images (agentview_left, eye_in_hand, agentview_right)
  - global task description
  - current memory (from previous VLM output)

Output format:
  [Next Subtask]
  <subtask text>

  [Updated Memory]
  <memory text>

Backend selection:
  - If vllm_url contains "idealab" or "vertex" -> Gemini REST API
  - Otherwise -> OpenAI-compatible SDK (vLLM, OpenAI, etc.)
"""

import base64
import re
import logging
import numpy as np
import cv2
import os
import json
import requests

from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger("vlm_planner")
logger.setLevel(logging.INFO)


class VLMPlanner:
    """Per-frame VLM planner with persistent memory, supporting both OpenAI-compatible and Gemini APIs."""

    SYSTEM_PROMPT = (
        "You are a household robot assistant. You observe the environment through "
        "three cameras (left view, wrist/gripper view, right view) and must:\n"
        "1. Understand the current state of the environment from visual observations\n"
        "2. Maintain and update a compact text memory of what has been accomplished\n"
        "3. Predict the next subtask the robot should execute\n\n"
        "Your memory should be concise (1-3 sentences), capturing only information "
        "relevant for completing the remaining task. Compress repeated actions and "
        "remove irrelevant details.\n\n"
        "You MUST reply using exactly these two section headers (no numbering, no extra sections):\n"
        "[Next Subtask]\n"
        "<one short imperative sentence for the robot>\n\n"
        "[Updated Memory]\n"
        "<1-3 sentences summarizing progress>"
    )

    USER_TEMPLATE = (
        "The three images above show the current observation from the robot's cameras:\n"
        "- Image 1: Left camera (left-side overview)\n"
        "- Image 2: Wrist camera (gripper/end-effector view)\n"
        "- Image 3: Right camera (right-side overview)\n\n"
        "Global task: {task}\n\n"
        "Current memory:\n{memory}\n\n"
        "Based on the visual observations and your memory, output:\n"
        "[Next Subtask]\n"
        "(next subtask to execute -- one short sentence)\n\n"
        "[Updated Memory]\n"
        "(updated memory after this subtask)"
    )

    def __init__(
        self,
        vllm_url: str = "http://localhost:8001/v1",
        model_name: str = "your-vlm-model",
        max_tokens: int = 8192,
        temperature: float = 0.0,
        api_key: str | None = None,
    ):
        self.vllm_url = vllm_url
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.memory = ""
        self._call_count = 0

        # Detect backend type from URL
        self._use_gemini = ("idealab" in vllm_url or "vertex" in vllm_url)

        if self._use_gemini:
            self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
            self._session = requests.Session()
            if "{model}" in vllm_url:
                self._gemini_url_template = vllm_url
            elif vllm_url.rstrip("/").endswith("generateContent"):
                self._gemini_url_template = vllm_url
            else:
                base = vllm_url.rstrip("/")
                self._gemini_url_template = f"{base}/models/{{model}}:generateContent"
            logger.info(f"[VLM] Using Gemini backend: {self._gemini_url_template}")
        else:
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
            from openai import OpenAI
            self.client = OpenAI(base_url=vllm_url, api_key=self.api_key)
            logger.info(f"[VLM] Using OpenAI-compatible backend: {vllm_url}")

    def reset(self):
        """Reset memory at the start of each episode."""
        self.memory = ""
        self._call_count = 0
        logger.info("[VLM] Memory reset for new episode")

    @staticmethod
    def _encode_image_b64(img: np.ndarray) -> str:
        """Encode a numpy RGB image to raw base64 string (no data URI prefix)."""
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
        """Encode a numpy RGB image to a data URI string for OpenAI API."""
        return f"data:image/jpeg;base64,{VLMPlanner._encode_image_b64(img)}"

    @staticmethod
    def _clean_field(text: str) -> str:
        """Strip markdown bullets/bold and extra whitespace from a parsed field."""
        text = text.strip()
        text = re.sub(r"^\*+\s*|\s*\*+$", "", text)
        text = re.sub(r"^[-*]\s+", "", text)
        return text.strip()

    @staticmethod
    def _parse_response(text: str) -> tuple:
        """Parse VLM output into (subtask, updated_memory)."""
        if not text:
            return "", ""

        text = re.sub(r"", "", text, flags=re.DOTALL).strip()

        subtask = ""
        memory = ""

        subtask_patterns = [
            r"\[Next Subtask\]\s*\n(.*?)(?=\s*\[Updated Memory\])",
            r"\[Next Subtask\]\s*\n(.*)",
            r"(?is)1\.\s*\*?\*?Next\s+subtask[^:]*:\*?\*?\s*\n+(.*?)(?=\n\s*2\.|\s*\[Updated)",
            r"(?is)next\s+subtask.*?:(?:\s*\*+)?\s*\n+(.*?)(?=\n\s*2\.|\s*\[Updated)",
        ]
        for pat in subtask_patterns:
            match = re.search(pat, text, re.DOTALL)
            if match:
                subtask = VLMPlanner._clean_field(match.group(1))
                if subtask:
                    break

        memory_patterns = [
            r"\[Updated Memory\]\s*\n(.*)",
            r"(?is)2\.\s*\*?\*?Updated\s+memory[^:]*:\*?\*?\s*\n+(.*)",
            r"(?is)updated\s+memory.*?:(?:\s*\*+)?\s*\n+(.*)",
        ]
        for pat in memory_patterns:
            match = re.search(pat, text, re.DOTALL)
            if match:
                memory = VLMPlanner._clean_field(match.group(1))
                if memory:
                    break

        return subtask, memory

    # ================================================================
    #  Gemini backend
    # ================================================================

    @retry(
        wait=wait_exponential(multiplier=2, min=4, max=30),
        stop=stop_after_attempt(5),
    )
    def _call_gemini(self, user_text: str, images: list[np.ndarray]) -> str:
        """Call Gemini API via idealab vertex proxy with images + text."""
        url = self._gemini_url_template.format(model=self.model_name)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        parts = [{"text": f"System instruction:\n{self.SYSTEM_PROMPT}\n\n"}]

        image_labels = ["Left camera", "Wrist camera", "Right camera"]
        for label, img in zip(image_labels, images):
            parts.append({"text": f"{label}: "})
            parts.append({
                "inlineData": {
                    "data": self._encode_image_b64(img),
                    "mimeType": "image/jpeg",
                }
            })

        parts.append({"text": user_text})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "maxOutputTokens": self.max_tokens,
            },
        }

        response = self._session.post(url, headers=headers, json=payload, timeout=120)

        # Log HTTP errors with full detail BEFORE raise_for_status
        if response.status_code != 200:
            body_preview = response.text[:500] if response.text else "(empty)"
            logger.warning(
                f"[VLM/Gemini] HTTP {response.status_code} from {url}: {body_preview}"
            )
        response.raise_for_status()

        res_data = response.json()

        try:
            candidate = res_data["candidates"][0]
            content = candidate["content"]
            text = content["parts"][0]["text"]
            return text
        except (KeyError, IndexError, TypeError) as parse_err:
            # TypeError covers None["key"] when a field is null (e.g. safety-filtered)
            # Log full response for debugging
            finish_reason = ""
            try:
                finish_reason = res_data["candidates"][0].get("finishReason", "unknown")
            except Exception:
                pass
            logger.warning(
                f"[VLM/Gemini] Failed to parse response (finishReason={finish_reason}): "
                f"{type(parse_err).__name__}: {parse_err} | "
                f"raw: {json.dumps(res_data, ensure_ascii=False)[:500]}"
            )
            raise ValueError(f"Gemini response parse failed (finishReason={finish_reason})")

    # ================================================================
    #  OpenAI-compatible backend
    # ================================================================

    def _call_openai(self, user_text: str, images: list[np.ndarray]) -> str:
        """Call OpenAI-compatible API (vLLM, OpenAI, etc.) with images + text."""
        user_content = []
        for img in images:
            user_content.append({
                "type": "image_url",
                "image_url": {"url": self._encode_image_data_uri(img)},
            })
        user_content.append({"type": "text", "text": user_text})

        kwargs = dict(
            model=self.model_name,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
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

    # ================================================================
    #  Unified predict interface
    # ================================================================

    def predict(
        self,
        task_name: str,
        left_img: np.ndarray,
        wrist_img: np.ndarray,
        right_img: np.ndarray,
    ) -> str:
        """
        Core inference: call the VLM API with 3 camera images + task + memory.
        Automatically dispatches to Gemini or OpenAI-compatible backend.
        """
        self._call_count += 1

        user_text = self.USER_TEMPLATE.format(
            task=task_name,
            memory=self.memory if self.memory else "(empty - episode just started)",
        )

        images = [left_img, wrist_img, right_img]

        try:
            if self._use_gemini:
                response_text = self._call_gemini(user_text, images)
            else:
                response_text = self._call_openai(user_text, images)
        except Exception as exc:
            backend = "Gemini" if self._use_gemini else "OpenAI"
            # Extract the real cause from RetryError for better diagnostics
            root_cause = exc
            if hasattr(exc, "last_attempt"):
                inner_exc = exc.last_attempt.exception()
                if inner_exc is not None:
                    root_cause = inner_exc
            logger.warning(
                f"[VLM/{backend}] API call failed (call #{self._call_count}): "
                f"{type(root_cause).__name__}: {root_cause}"
            )
            logger.warning("[VLM] Falling back to global task_name as subtask")
            return task_name

        subtask, updated_memory = self._parse_response(response_text)

        if updated_memory:
            self.memory = updated_memory

        if not subtask:
            logger.warning(
                f"[VLM] Empty subtask from response (call #{self._call_count}), "
                f"raw: '{response_text[:200]}...'"
            )
            subtask = task_name

        mem_preview = (self.memory[:100] + "...") if len(self.memory) > 100 else self.memory
        logger.info(
            f"[VLM] call={self._call_count} | subtask='{subtask}' | memory='{mem_preview}'"
        )
        return subtask
