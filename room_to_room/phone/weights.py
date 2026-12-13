"""Fetch only the two checkpoints used by the optional phone solver."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

CHECKPOINTS = {
    "aliked-n16.pth": (
        "https://raw.githubusercontent.com/Shiaoming/ALIKED/main/models/aliked-n16.pth",
        "5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2",
    ),
    "aliked_lightglue_v0-1_arxiv.pth": (
        "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/aliked_lightglue.pth",
        "d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503",
    ),
}


def verified_weights(download=False):
    import torch

    folder = Path(torch.hub.get_dir()) / "checkpoints"
    for filename, (url, digest) in CHECKPOINTS.items():
        path = folder / filename
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Run 'room-to-room weights' to install {filename}")
            folder.mkdir(exist_ok=True, parents=True)
            with urlopen(url, timeout=60) as response:
                data = response.read(128 * 1024 * 1024 + 1)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Download failed checksum for {filename}")
            with NamedTemporaryFile(dir=folder, delete=False) as f:
                f.write(data)
            Path(f.name).replace(path)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checkpoint at {path}. Check the file before replacing it.")
        print(f"Verified {filename}", flush=True)


def add_parser(commands):
    p = commands.add_parser("weights", help="Download and verify optional ALIKED and LightGlue checkpoints")
    p.set_defaults(handler=verified_weights, download=True)
