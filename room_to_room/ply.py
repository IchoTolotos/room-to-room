"""Write sparse coloured points or standard Gaussian properties to binary little-endian PLY."""

from pathlib import Path

import numpy as np

from .spz import read_spz


def write(out, columns):
    n = len(columns[0][1])
    if not n:
        raise ValueError("No vertices to export")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    specs = []
    arrays = []
    for names, values, kind in columns:
        if values.shape != (n, len(names)) or not np.isfinite(values).all():
            raise ValueError(f"Expected {n} finite rows for {names}")
        if kind == "uchar" and values.dtype != np.uint8:
            raise ValueError("Point colours must be bytes")
        for i, name in enumerate(names):
            header.append(f"property {kind} {name}")
            specs.append((name, "<f4" if kind == "float" else "u1"))
            arrays.append(values[:, i])
    with out.open("xb") as f:
        f.write(("\n".join([*header, "end_header"]) + "\n").encode("ascii"))
        for begin in range(0, n, 65536):
            block = np.empty(min(65536, n - begin), dtype=specs)
            for (name, _), array in zip(specs, arrays, strict=True):
                block[name] = array[begin : begin + len(block)]
            block.tofile(f)


def ply(source: Path, out: Path):
    if source.is_dir():
        with np.load(source / "seeds.npz", allow_pickle=False) as data:
            write(out, [("xyz", data["xyz"], "float"), (["red", "green", "blue"], data["rgb"], "uchar")])
        return
    a = read_spz(source)
    n = len(a["means"])
    rest = a["shN"].transpose(0, 2, 1).reshape(n, -1)
    write(
        out,
        [
            ("xyz", a["means"], "float"),
            (["nx", "ny", "nz"], np.zeros_like(a["means"]), "float"),
            ([f"f_dc_{i}" for i in range(3)], a["sh0"][:, 0], "float"),
            ([f"f_rest_{i}" for i in range(rest.shape[1])], rest, "float"),
            (["opacity"], a["opacities"][:, None], "float"),
            ([f"scale_{i}" for i in range(3)], a["scales"], "float"),
            ([f"rot_{i}" for i in range(4)], a["quats"], "float"),
        ],
    )


def add_parser(commands):
    p = commands.add_parser("ply", help="Export a scene bundle as points or a v3 SPZ as Gaussians")
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.set_defaults(handler=ply)
