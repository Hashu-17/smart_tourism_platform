"""Downloads OSNet weights from the torchreid author's Hugging Face repo (MIT).

The originals are pre-1.6 pickles, which need torch.load(weights_only=False). That is only done
once, on a file from that repo, and the state dict is re-saved so later loads are weights_only.
"""
from pathlib import Path

import requests

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
HF = "https://huggingface.co/kaiyangzhou/osnet/resolve/main/"
MSMT17 = "_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"


def osnet(name="osnet_x0_25", trained_on="msmt17"):
    """trained_on: msmt17 (a person ReID dataset, ~4k identities) or imagenet (generic classification)."""
    import torch
    path = WEIGHTS_DIR / f"{name}_{trained_on}.pt"
    if path.exists():
        return path
    WEIGHTS_DIR.mkdir(exist_ok=True)
    filename = name + (MSMT17 if trained_on == "msmt17" else "_imagenet.pth")
    print(f"downloading {filename}")
    r = requests.get(HF + filename, timeout=300)
    r.raise_for_status()
    raw = WEIGHTS_DIR / filename
    raw.write_bytes(r.content)
    ckpt = torch.load(raw, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    torch.save({k.removeprefix("module."): v for k, v in state.items()}, path)
    raw.unlink()
    return path
