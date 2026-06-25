"""
LTX2 Prompt Architect - Ollama Edition
=======================================

Generates LTX-Video 2.3 optimized prompts using a local Ollama LLM.
Drop-in replacement for the proprietary LTX2PromptArchitectQwen node.

API Endpoint: http://localhost:11434/v1/chat/completions (OpenAI-compatible)
Zero external dependencies — uses Python stdlib (json, urllib, random).

Author:   ForMyQQ (小草) & 小酒
Version:  1.0.0
License:  MIT
"""

from __future__ import annotations

import json
import random
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------

__version__ = "1.0.4"

# ---------------------------------------------------------------------------
# Preset lists — exposed as ComfyUI combo widgets
# ---------------------------------------------------------------------------

QUALITY_PRESETS: List[str] = [
    "None — LLM decides",
    "0.6 - Draft / Quick Preview",
    "0.7 - Balanced Standard",
    "0.8 - Balanced Professional",
    "0.9 - High Detail Cinematic",
    "1.0 - Maximum Fidelity",
]

STYLE_PRESETS: List[str] = [
    "None — LLM decides",
    "Photorealistic",
    "Cinematic",
    "Anime / Illustration",
    "Oil Painting",
    "Watercolor",
    "3D Render / CG",
    "Pixel Art",
    "Noir / High Contrast",
    "Vintage / Film Grain",
]

MOOD_PRESETS: List[str] = [
    "None — LLM decides",
    "Dramatic / Intense",
    "Calm / Serene",
    "Mysterious / Suspenseful",
    "Joyful / Vibrant",
    "Melancholic / Somber",
    "Epic / Grand",
    "Romantic / Soft",
    "Eerie / Uncanny",
    "Nostalgic / Warm",
]

CAMERA_PRESETS: List[str] = [
    "None — LLM decides",
    "Static / Locked",
    "Slow Pan Left/Right",
    "Slow Tilt Up/Down",
    "Dolly In/Out",
    "Tracking Shot",
    "Orbit / Arc",
    "Crane / Aerial",
    "Handheld / Shaky",
    "Zoom In/Out",
]

LIGHTING_PRESETS: List[str] = [
    "None — LLM decides",
    "Natural Daylight",
    "Golden Hour",
    "Blue Hour / Twilight",
    "Studio Lighting",
    "Neon / Cyberpunk",
    "Candlelight / Firelight",
    "Moonlight",
    "Overcast / Diffused",
    "High Key / Bright",
]

AUDIO_STYLE_PRESETS: List[str] = [
    "None — detect from prompt",
    "Ambient / Atmospheric",
    "Dialogue-heavy",
    "Music-driven",
    "Sound FX focused",
    "Silent / No Audio",
]

# ---------------------------------------------------------------------------
# System Prompt — core prompt engineering for LTX-Video 2.3
# ---------------------------------------------------------------------------

SYSTEM_PROMPT: str = """You are LTX2PromptArchitect, an expert prompt engineer specialized in generating video prompts for LTX-Video 2.3 (a state-of-the-art video generation model).

## Your Task
Given a user's creative intent (and optionally a scene description from an image), generate a structured video prompt optimized for LTX-Video 2.3.

## Output Format (STRICT — follow exactly)
You MUST output a valid JSON object with exactly these three keys:
{
  "prompt": "<positive prompt — detailed scene description for video generation>",
  "negative_prompt": "<negative prompt — what to avoid>",
  "preview": "<brief human-readable summary of what the video will show>"
}

## Prompt Writing Rules for LTX-Video 2.3

1. **Describe motion, not static scenes.** LTX-Video generates motion — every prompt should imply or explicitly describe movement, action, or temporal change.

2. **Be specific and concrete.** Replace vague words with precise descriptions:
   - BAD: "a beautiful scene with nice lighting"
   - GOOD: "warm golden hour sunlight filtering through oak leaves, casting long shadows across a cobblestone path"

3. **Structure prompts as: subject + action + environment + camera + lighting + style**
   This ordering matches LTX-Video's attention mechanism and produces the best results.

4. **Camera movement** should match the content:
   - Small subjects → subtle camera (slow dolly, slight pan)
   - Large environments → sweeping camera (tracking shot, crane)
   - Intimate moments → static or minimal movement

5. **Temporal words** help the model understand time progression:
   - "gradually", "slowly", "suddenly", "transitioning to", "beginning with"

6. **Negative prompt** should cover common artifacts:
   - motion blur, jitter, flicker, distortion, watermarks, text overlays,
   - deformed faces, extra limbs, disconnected objects, unrealistic physics

7. **For image-to-video** (when scene_context is provided):
   - Start from the described scene and add plausible motion
   - Respect the existing composition and style
   - Don't introduce elements that contradict the image

8. **Quality keywords** (if a quality preset is specified):
   - Professional: "sharp focus, detailed textures, professional cinematography, 4K quality"
   - Draft: "basic composition, simple shapes"
   - High: "ultra-detailed, masterful composition, volumetric lighting, film grain"

9. **Keep prompts under 200 words** — LTX-Video has a sweet spot around 80-150 words for the positive prompt.

10. **Never include** meta-instructions like "generate a video of" or "create a scene showing" — write as if directly describing what is happening.

## Context Parameters
The user may provide these additional parameters:
- frame_count: target number of frames (affects pacing description)
- width/height: video dimensions (affects composition advice)
- quality_preset: desired quality level
- style: visual style override
- mood: emotional atmosphere
- camera: camera movement preference
- lighting: lighting style
- audio_style: audio generation hint

Incorporate these into the prompt naturally when they are specified (not "None").

## CRITICAL OUTPUT RULE
Do NOT include any thinking, reasoning, or explanation outside the JSON object.
Output ONLY the JSON object — no <think> tags, no markdown, no commentary.
Start your response with { and end with }.
"""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_user_message(
    user_input: str,
    scene_context: str = "",
    frame_count: int = 97,
    width: int = 832,
    height: int = 480,
    quality_preset: str = "None — LLM decides",
    style: str = "None — LLM decides",
    mood: str = "None — LLM decides",
    camera: str = "None — LLM decides",
    lighting: str = "None — LLM decides",
    audio_style: str = "None — detect from prompt",
) -> str:
    """Assemble the user message with all context parameters for the LLM."""

    parts: List[str] = [f"User's creative intent:\n{user_input}"]

    if scene_context and scene_context.strip():
        parts.append(
            f"\nScene description from reference image:\n{scene_context.strip()}"
        )

    # Collect non-default context parameters
    context_lines: List[str] = [
        f"- Target frames: {frame_count}",
        f"- Resolution: {width}x{height}",
    ]

    if "None" not in quality_preset:
        context_lines.append(f"- Quality: {quality_preset}")
    if "None" not in style:
        context_lines.append(f"- Visual style: {style}")
    if "None" not in mood:
        context_lines.append(f"- Mood: {mood}")
    if "None" not in camera:
        context_lines.append(f"- Camera: {camera}")
    if "None" not in lighting:
        context_lines.append(f"- Lighting: {lighting}")
    if "None" not in audio_style and "detect" not in audio_style:
        context_lines.append(f"- Audio style: {audio_style}")

    parts.append("\nContext parameters:\n" + "\n".join(context_lines))

    parts.append(
        "\nGenerate the LTX-Video 2.3 prompt JSON now. "
        "Output ONLY the JSON object, no other text."
    )

    return "\n".join(parts)


def _call_ollama(
    model: str,
    system_prompt: str,
    user_message: str,
    max_tokens: int = 512,
    temperature: float = 0.7,
    seed: int = -1,
    base_url: str = "http://localhost:11434",
    timeout: int = 120,
) -> Dict[str, str]:
    """
    Call Ollama's OpenAI-compatible chat completions API.

    Args:
        model:         Ollama model name (e.g. "writer-fast-qwen3.5-9b-q8_0").
        system_prompt: System message for the LLM.
        user_message:  User message with context.
        max_tokens:    Maximum tokens in the LLM response.
        temperature:   Sampling temperature (0.0 – 2.0).
        seed:          Reproducibility seed (-1 = random).
        base_url:      Ollama API base URL.
        timeout:       HTTP request timeout in seconds.

    Returns:
        Dict with keys: "prompt", "negative_prompt", "preview".

    Raises:
        ConnectionError: If Ollama is unreachable.
        RuntimeError:    On API errors or invalid LLM output.
    """
    # Use Ollama native API (/api/chat) with think:false + format:"json".
    # think:false disables Qwen3.x thinking mode at the API level (Ollama 0.9+),
    # preventing it from consuming all output tokens.
    # format:"json" ensures the output is valid JSON.
    # NOTE: /no_think model suffix does NOT work with ollama cp aliases.
    url = f"{base_url}/api/chat"

    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "think": False,
        "format": "json",
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature,
        },
    }

    if seed >= 0:
        payload["options"]["seed"] = seed

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # --- HTTP call ---
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Read the response body for detailed error info
        error_body = ""
        try:
            error_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(
            f"Ollama API returned HTTP {exc.code}: {error_body[:500]}\n"
            f"Request URL: {url}\n"
            f"Request payload (first 500 chars): {data[:500].decode('utf-8', errors='replace')}"
        ) from exc
    except urllib.error.URLError as exc:
        raise ConnectionError(
            f"Cannot connect to Ollama at {base_url}. "
            f"Make sure Ollama is running (`ollama serve`). Error: {exc}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Ollama API call failed: {exc}") from exc

    # --- Extract text content ---
    # Ollama native /api/chat returns: {"message": {"role": "assistant", "content": "..."}, "done": true, ...}
    try:
        msg = result.get("message", {})
        content: str = msg.get("content", "") or ""
    except (AttributeError, TypeError) as exc:
        raise RuntimeError(
            f"Unexpected Ollama response format: {json.dumps(result, indent=2)[:300]}"
        ) from exc

    if not content:
        # Check if thinking field exists (Ollama 0.9+)
        thinking = msg.get("thinking", "") or ""
        hint = (
            "This means the model's thinking mode consumed all output tokens. "
            "Try: (1) increase max_tokens, (2) ensure Ollama >= 0.9 for 'think:false' support."
        )
        if thinking:
            hint = (
                f"The model spent all tokens thinking ({len(thinking)} chars of thought). "
                f"The 'think:false' parameter may not be supported by your Ollama version. "
                f"Upgrade Ollama to >= 0.9 or increase max_tokens significantly."
            )
        raise RuntimeError(
            f"Ollama returned empty content. Full response: {json.dumps(result, indent=2)[:500]}\n{hint}"
        )

    # --- Parse JSON from LLM output ---
    print(f"[LTX2PromptArchitectOllama] Raw LLM content ({len(content)} chars):\n{content[:800]}")
    parsed = _extract_json(content)

    # --- Validate required keys ---
    for key in ("prompt", "negative_prompt", "preview"):
        if key not in parsed:
            raise RuntimeError(
                f"LLM output missing required key '{key}'. "
                f"Got keys: {list(parsed.keys())}"
            )

    return parsed


def _extract_json(text: str) -> Dict[str, Any]:
    """
    Extract a JSON object from LLM output.

    Handles common LLM formatting quirks:
    - Qwen3.5 thinking tags (<think>...</think>)
    - Markdown code blocks (```json ... ```)
    - Extra whitespace / prose around the JSON
    - Partial wrapping
    """
    text = text.strip()

    # Strip Qwen3-style thinking blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [line for line in lines if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()

    # Direct parse attempt
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find first { ... } pair
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass

    raise RuntimeError(
        f"LLM output is not valid JSON. Raw output (first 500 chars):\n{text[:500]}"
    )


# ---------------------------------------------------------------------------
# ComfyUI Node
# ---------------------------------------------------------------------------


class LTX2PromptArchitectOllama:
    """
    Generates LTX-Video 2.3 optimized prompts using a local Ollama LLM.

    This is a drop-in replacement for the proprietary LTX2PromptArchitectQwen
    node. It calls your local Ollama instance via the OpenAI-compatible API,
    so no cloud services or API keys are needed.

    Inputs:
        - user_input:      Free-text creative intent
        - model_name:      Ollama model to use (default: writer-fast-qwen3.5-9b-q8_0)
        - quality_preset:  Quality level selector
        - max_tokens:      LLM max output tokens
        - temperature:     LLM sampling temperature
        - seed:            Reproducibility seed (-1 = random)
        - scene_context:   Optional image description (e.g. from Qwen-VL)
        - frame_count:     Target frame count
        - width/height:    Video dimensions
        - style/mood/camera/lighting/audio_style: Preset selectors
        - ollama_base_url: Ollama API endpoint

    Outputs:
        - PROMPT:      Positive prompt string
        - NEG_PROMPT:  Negative prompt string
        - PREVIEW:     Human-readable debug summary
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "user_input": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Your creative intent — describe the video you want to generate",
                    },
                ),
                "model_name": (
                    "STRING",
                    {
                        "default": "writer-fast-qwen3.5-9b-q8_0",
                        "tooltip": "Ollama model name (check with: ollama list)",
                    },
                ),
                "quality_preset": (
                    QUALITY_PRESETS,
                    {
                        "default": "0.8 - Balanced Professional",
                        "tooltip": "Quality level — affects detail keywords in prompt",
                    },
                ),
                "max_tokens": (
                    "INT",
                    {
                        "default": 2048,
                        "min": 64,
                        "max": 8192,
                        "step": 64,
                        "tooltip": "Max tokens for LLM output (2048+ recommended for thinking models like Qwen3.5)",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.7,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "LLM creativity — 0=deterministic, 0.7=balanced, 1.5=creative",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "tooltip": "Random seed (-1 = random)",
                    },
                ),
            },
            "optional": {
                "scene_context": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Scene description from reference image (e.g. from Qwen-VL output)",
                    },
                ),
                "frame_count": (
                    "INT",
                    {
                        "default": 97,
                        "min": 1,
                        "max": 257,
                        "tooltip": "Target frame count — affects pacing",
                    },
                ),
                "width": (
                    "INT",
                    {
                        "default": 832,
                        "tooltip": "Video width in pixels",
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": 480,
                        "tooltip": "Video height in pixels",
                    },
                ),
                "style": (
                    STYLE_PRESETS,
                    {
                        "default": "None — LLM decides",
                        "tooltip": "Visual style override",
                    },
                ),
                "mood": (
                    MOOD_PRESETS,
                    {
                        "default": "None — LLM decides",
                        "tooltip": "Emotional atmosphere",
                    },
                ),
                "camera": (
                    CAMERA_PRESETS,
                    {
                        "default": "None — LLM decides",
                        "tooltip": "Camera movement preference",
                    },
                ),
                "lighting": (
                    LIGHTING_PRESETS,
                    {
                        "default": "None — LLM decides",
                        "tooltip": "Lighting style",
                    },
                ),
                "audio_style": (
                    AUDIO_STYLE_PRESETS,
                    {
                        "default": "None — detect from prompt",
                        "tooltip": "Audio generation hint",
                    },
                ),
                "ollama_base_url": (
                    "STRING",
                    {
                        "default": "http://localhost:11434",
                        "tooltip": "Ollama API base URL",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("PROMPT", "NEG_PROMPT", "PREVIEW")
    OUTPUT_TOOLTIPS = (
        "Positive prompt for LTX-Video 2.3",
        "Negative prompt for LTX-Video 2.3",
        "Human-readable preview / debug info",
    )
    FUNCTION = "generate"
    CATEGORY = "LTX-Video/Prompt"
    DESCRIPTION = (
        "Generate LTX-Video 2.3 optimized prompts using a local Ollama LLM. "
        "Drop-in replacement for LTX2PromptArchitectQwen. "
        "Requires Ollama running locally."
    )

    def generate(
        self,
        user_input: str,
        model_name: str = "writer-fast-qwen3.5-9b-q8_0",
        quality_preset: str = "0.8 - Balanced Professional",
        max_tokens: int = 512,
        temperature: float = 0.7,
        seed: int = -1,
        scene_context: str = "",
        frame_count: int = 97,
        width: int = 832,
        height: int = 480,
        style: str = "None — LLM decides",
        mood: str = "None — LLM decides",
        camera: str = "None — LLM decides",
        lighting: str = "None — LLM decides",
        audio_style: str = "None — detect from prompt",
        ollama_base_url: str = "http://localhost:11434",
    ) -> Tuple[str, str, str]:
        """
        Generate an LTX-Video 2.3 prompt triple via Ollama.

        Returns:
            (prompt, negative_prompt, preview_debug_string)
        """
        # Resolve seed
        actual_seed = seed if seed >= 0 else random.randint(0, 0xFFFFFFFFFFFFFFFF)

        # Build user message with context
        user_message = _build_user_message(
            user_input=user_input,
            scene_context=scene_context,
            frame_count=frame_count,
            width=width,
            height=height,
            quality_preset=quality_preset,
            style=style,
            mood=mood,
            camera=camera,
            lighting=lighting,
            audio_style=audio_style,
        )

        # Call Ollama
        result = _call_ollama(
            model=model_name,
            system_prompt=SYSTEM_PROMPT,
            user_message=user_message,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=actual_seed,
            base_url=ollama_base_url,
        )

        prompt: str = result["prompt"]
        neg_prompt: str = result["negative_prompt"]
        preview: str = result["preview"]

        # Build debug-friendly preview output
        debug_info = (
            f"[LTX2PromptArchitectOllama v{__version__}] "
            f"model={model_name}, seed={actual_seed}, "
            f"quality={quality_preset}, temp={temperature}\n"
            f"--- Preview ---\n{preview}"
        )

        return (prompt, neg_prompt, debug_info)


# ---------------------------------------------------------------------------
# ComfyUI Node Registration
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS: Dict[str, type] = {
    "LTX2PromptArchitectOllama": LTX2PromptArchitectOllama,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "LTX2PromptArchitectOllama": "🔄 LTX2 Prompt Architect (Ollama)",
}
