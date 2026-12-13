"""Portable SPZ v3 export and scoring import. World axes are RUB. Quaternions in memory are WXYZ.

See https://github.com/nianticlabs/spz for the format and the MIT reference codec.
"""

import gzip
import struct
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

HEADER = struct.Struct("<4sII4B")
COLOR_SCALE = 0.15
FRAC = 12


def morton(xyz):
    """Interleave the bits of a 10-bit grid to keep spatial neighbours close in the gzip stream."""
    lo, hi = np.percentile(xyz, [0.1, 99.9], axis=0)
    grid = np.clip((xyz - lo) / np.maximum(hi - lo, 1e-6) * 1023, 0, 1023).astype(np.uint32)
    key = np.zeros(len(xyz), dtype=np.uint32)
    for bit in range(10):
        for axis in range(3):
            key |= ((grid[:, axis] >> bit) & 1) << (3 * bit + axis)
    return np.argsort(key, kind="stable")


def pack_rotations(quats):
    q = np.roll(quats, -1, axis=1)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if (norm < 1e-10).any():
        raise ValueError("Degenerate rotation")
    q = q / norm
    largest = np.argmax(abs(q), axis=1)
    q *= np.sign(q[np.arange(len(q)), largest])[:, None]
    rest = q[np.arange(4) != largest[:, None]].reshape(-1, 3)
    magnitude = np.rint(abs(rest) * (511 * np.sqrt(2))).astype(np.uint32)
    field = magnitude | ((rest < 0).astype(np.uint32) << 9)
    word = largest.astype(np.uint32) << 30
    for i, shift in enumerate((20, 10, 0)):
        word |= field[:, i] << shift
    return word.astype("<u4")


def unpack_rotations(words):
    largest = words >> 30
    field = (words[:, None] >> np.array([20, 10, 0], np.uint32)) & 1023
    rest = (field & 511).astype(np.float32) / np.float32(511 * np.sqrt(2))
    rest[(field & 512) != 0] *= -1
    q = np.empty((len(words), 4), dtype=np.float32)
    q[np.arange(4) != largest[:, None]] = rest.ravel()
    q[np.arange(len(q)), largest] = np.sqrt(np.maximum(0, 1 - (rest * rest).sum(axis=1)))
    return np.roll(q, 1, axis=1)


def _bytes(values):
    return np.rint(values).clip(0, 255).astype(np.uint8).tobytes()


def write_spz(path: Path, arrays: dict, degree: int):
    """Store log-scale, opacity logits, WXYZ quaternions and real spherical harmonics from gsplat."""
    n = len(arrays["means"])
    if degree not in (0, 1, 2, 3) or not 1 <= n <= 10_000_000:
        raise ValueError("Expected 1 to 10M Gaussians and SH degree 0–3")
    layout = {
        "means": (3,),
        "quats": (4,),
        "opacities": (),
        "sh0": (1, 3),
        "scales": (3,),
        "shN": ((degree + 1) ** 2 - 1, 3),
    }
    for key, shape in layout.items():
        a = arrays[key]
        if a.shape != (n, *shape) or not np.isfinite(a).all():
            raise ValueError(f"Invalid parameter {key} with shape {a.shape}")
    order = morton(arrays["means"])
    fixed = np.rint(arrays["means"][order] * (1 << FRAC))
    if (fixed < -(1 << 23)).any() or (fixed >= (1 << 23)).any():
        raise ValueError("Scene exceeds the signed 24-bit SPZ position range")
    coords = fixed.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
    rotations = pack_rotations(arrays["quats"][order])
    with (
        path.open("wb") as target,
        gzip.GzipFile(filename="", mode="wb", fileobj=target, compresslevel=5, mtime=0) as stream,
    ):
        stream.write(HEADER.pack(b"NGSP", 3, n, degree, FRAC, 0, 0))
        stream.write(coords.tobytes())
        stream.write(_bytes(255 * expit(arrays["opacities"][order])))
        stream.write(_bytes(255 * (0.5 + COLOR_SCALE * arrays["sh0"][order])))
        stream.write(_bytes(16 * (arrays["scales"][order] + 10)))
        stream.write(rotations.tobytes())
        if degree:
            for start in range(0, n, 65536):
                sh = arrays["shN"][order[start : start + 65536]]
                sh[:, :3] = 8 * np.rint(sh[:, :3] * 16)
                sh[:, 3:] = 16 * np.rint(sh[:, 3:] * 8)
                stream.write(_bytes(sh + 128))


def read_spz(path: Path):
    """Read the exact packed representation so evaluation includes storage quantization."""
    with gzip.open(path, "rb") as stream:
        header = stream.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError("Truncated SPZ header")
        magic, version, n, degree, bits, flags, reserved = HEADER.unpack(header)
        if (
            (magic, version, flags, reserved) != (b"NGSP", 3, 0, 0)
            or not 1 <= n <= 10_000_000
            or degree > 3
            or bits > 23
        ):
            raise ValueError("Expected classic SPZ v3, with no extensions and at most 10M Gaussians")
        bands = (degree + 1) ** 2 - 1
        length = n * (20 + 3 * bands)
        data = stream.read(length + 1)
    if len(data) != length:
        raise ValueError("Incorrect SPZ payload length")
    raw = np.frombuffer(data, np.uint8)
    xyz = raw[: 9 * n].reshape(-1, 3).astype(np.int32)
    xyz = xyz[:, 0] | (xyz[:, 1] << 8) | (xyz[:, 2] << 16)
    xyz = (xyz << 8) >> 8
    alpha = raw[9 * n : 10 * n].astype(np.float32) / 255
    return {
        "means": xyz.reshape(n, 3).astype(np.float32) / (1 << bits),
        "opacities": logit(alpha.clip(1e-7, 1 - 1e-7)),
        "sh0": (raw[10 * n : 13 * n].astype(np.float32).reshape(n, 1, 3) / 255 - 0.5) / COLOR_SCALE,
        "scales": raw[13 * n : 16 * n].astype(np.float32).reshape(n, 3) / 16 - 10,
        "quats": unpack_rotations(np.frombuffer(data, "<u4", n, 16 * n)),
        "shN": (raw[20 * n :].astype(np.float32).reshape(n, bands, 3) - 128) / 128,
    }
