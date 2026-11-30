# One-time: encode desynth's fixed prompts with Qwen-Image 2.1's Qwen3-VL text
# encoder and cache them, so desynth.py never loads the ~17.5 GB encoder.

from __future__ import annotations

from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline

ROOT = Path(__file__).parent
EMBEDS_CACHE = ROOT / "embeds_cache.pt"
QWEN_IMAGE_REPO = "Qwen/Qwen-Image-2.1"
PROMPT_POS = ""
PROMPT_NEG = "blurry, ugly, bad quality,"


def _extract_mask(result, embeds):
    """Best-effort attention mask from encode_prompt's return value.

    Older code discarded whatever mask the pipeline returned and stored
    all-ones. If a returned tensor looks like a mask (1-D/2-D, matching
    sequence length), keep it; otherwise fall back to all-ones as before.
    """
    seq = embeds.shape[1]
    for extra in result[1:]:
        if torch.is_tensor(extra) and extra.ndim in (1, 2) and extra.shape[-1] == seq:
            m = extra[0] if extra.ndim == 2 else extra
            return m.to(dtype=torch.int64, device="cpu")
    return torch.ones(seq, dtype=torch.int64)


def _primitive(value):
    """Coerce a value to weights_only-loadable primitives (or drop it)."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _primitive(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_primitive(v) for v in value]
    return str(value)


def main() -> None:
    # Text encoder only, on CPU: bf16 needs ~18 GB of RAM, more than 8 GB VRAM
    # holds, and a single short forward pass is quick anyway. Going through the
    # pipeline's encode_prompt keeps the template, system-token drop and
    # pre-norm hidden state exactly as 2.1 expects them.
    pipe = QwenImage21Pipeline.from_pretrained(
        QWEN_IMAGE_REPO, transformer=None, vae=None, dtype=torch.bfloat16
    )
    device = torch.device("cpu")

    cache = {}
    for key, prompt in (("prompt", PROMPT_POS), ("negative_prompt", PROMPT_NEG)):
        result = pipe.encode_prompt(prompt, device=device)
        embeds = result[0]
        cache[f"{key}_embeds"] = embeds[0]
        cache[f"{key}_embeds_mask"] = _extract_mask(result, embeds)
    # Only tensors + primitives are stored, so desynth.py can load the cache
    # with torch.load(..., weights_only=True).
    cache["meta"] = {
        "template": _primitive(pipe.prompt_template_t2i),
        "drop_idx": _primitive(pipe._drop_idx),
        "prompt_pos": PROMPT_POS,
        "prompt_neg": PROMPT_NEG,
        "source": f"{QWEN_IMAGE_REPO}/text_encoder",
    }

    torch.save(cache, EMBEDS_CACHE)
    print(
        f"wrote {EMBEDS_CACHE.name}: pos={tuple(cache['prompt_embeds'].shape)} "
        f"neg={tuple(cache['negative_prompt_embeds'].shape)}"
    )


if __name__ == "__main__":
    main()
