"""Optional LLM adapter. The system is fully functional without it (deterministic, testable, free); when
ANTHROPIC_API_KEY is set it is used to phrase answers more fluently from *retrieved evidence only*."""
from __future__ import annotations

import base64
import os
from typing import Optional


_HF_PIPES = {}


class LLM:
    """provider: 'auto' (Anthropic if a key exists, else local HF model if DSA_HF_MODEL is set), 'anthropic', 'hf', 'off'."""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None, provider: str = "auto",
                 enabled: bool = True):
        self.available, self.client, self.provider = False, None, "none"
        self.model = model or os.getenv("DSA_LLM_MODEL", "claude-sonnet-5-5")
        if not enabled or provider == "off":
            return
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if provider in ("auto", "anthropic") and key:
            try:
                import anthropic  # type: ignore
                self.client = anthropic.Anthropic(api_key=key)
                self.available, self.provider = True, "anthropic"
                return
            except Exception:
                pass
        if provider == "hf" or (provider == "auto" and os.getenv("DSA_HF_MODEL")):
            self.model = os.getenv("DSA_HF_MODEL", "google/flan-t5-base")
            self.available, self.provider = True, "hf"  # model is loaded lazily on first use

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}" if self.available else "none"

    def complete(self, system: str, user: str, max_tokens: int = 300) -> Optional[str]:
        if not self.available:
            return None
        try:
            if self.provider == "hf":
                from transformers import pipeline  # type: ignore
                pipe = _HF_PIPES.get(self.model) or _HF_PIPES.setdefault(
                    self.model, pipeline("text2text-generation", model=self.model))
                out = pipe(f"{system}\n\n{user}", max_new_tokens=min(max_tokens, 120))[0]["generated_text"]
                return out.strip() or None
            r = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                            messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip() or None
        except Exception:
            return None

    def caption_image(self, image_bytes: bytes, media_type: str = "image/jpeg") -> Optional[str]:
        """Real-video extension point: turn a frame into the text description the pipeline consumes."""
        if self.provider != "anthropic":
            return None
        try:
            r = self.client.messages.create(
                model=self.model, max_tokens=200,
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                                 "data": base64.b64encode(image_bytes).decode()}},
                    {"type": "text", "text": "Describe vehicles (colour, make), people (clothing, activity) and hazards in "
                                             "this drone frame as short clauses separated by ';'. Mention the zone."}]}])
            return "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip() or None
        except Exception:
            return None
