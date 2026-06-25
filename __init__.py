"""
LTX2 Prompt Architect - Ollama Edition
=======================================
A ComfyUI custom node that generates LTX-Video 2.3 optimized prompts
using a local Ollama LLM.

Drop-in replacement for the proprietary LTX2PromptArchitectQwen node.
Calls Ollama's OpenAI-compatible API (http://localhost:11434/v1).

Requirements:
    - Ollama running locally with a compatible model installed
    - No extra Python packages needed (uses stdlib only)

Author:   ForMyQQ (小草) & 小酒
Version:  1.0.0
License:  MIT
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__version__ = "1.0.0"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
