"""Exercise the file layout independently of the bundled WebGL decoder."""

import gzip
import struct

import numpy as np
import pytest
from scipy.special import expit

from room_to_room.ply import ply
from room_to_room.spz import pack_rotations, read_spz, unpack_rotations, write_spz


def example(degree=1):
    return {
        "means": np.array([[-0.5, 1.0, -0.000244140625]], dtype=np.float32),
        "scales": np.array([[-8.0, -6.0, -4.0]], dtype=np.float32),
        "opacities": np.zeros(1, dtype=np.float32),
        "sh0": np.zeros((1, 1, 3), dtype=np.float32),
        "shN": np.zeros((1, (degree + 1) ** 2 - 1, 3), dtype=np.float32),
        "quats": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    }


def test_exact_little_endian_stream_for_identity_rotation(tmp_path):
    target = tmp_path / "test.spz"
    write_spz(target, example(0), 0)
    raw = gzip.decompress(target.read_bytes())
    # Negative fixed-point positions are sign extended from three bytes.
    assert raw[:16] == b"NGSP" + struct.pack("<II4B", 3, 1, 0, 12, 0, 0)
    assert raw[16:25] == bytes.fromhex("00 f8 ff 00 10 00 ff ff ff")
    assert raw[25:32] == bytes([128, 128, 128, 128, 32, 64, 96])
    assert raw[32:] == bytes.fromhex("00 00 00 c0")
    assert np.array_equal(read_spz(target)["means"], example()["means"])


@pytest.mark.parametrize("degree", range(4))
def test_spz_roundtrip_includes_colour_rotation_and_spatial_reordering(degree, tmp_path):
    rng = np.random.default_rng(42)
    n = 214
    xyz = rng.uniform(-2, 2, (n, 3)).astype(np.float32)
    xyz[:, 0] = np.arange(n) * 0.01
    src = {
        "means": xyz,
        "scales": rng.uniform(-8, -2, (n, 3)),
        "opacities": rng.uniform(-4, 4, n),
        "quats": rng.normal(size=(n, 4)),
        "sh0": rng.uniform(-1, 1, (n, 1, 3)),
        "shN": rng.uniform(-0.75, 0.75, (n, (degree + 1) ** 2 - 1, 3)),
    }
    target = tmp_path / "test.spz"
    saved = src["shN"].copy()
    write_spz(target, src, degree)
    assert np.array_equal(src["shN"], saved)
    other = tmp_path / "other.spz"
    write_spz(other, src, degree)
    assert target.read_bytes() == other.read_bytes()
    packed = read_spz(target)
    order = np.argsort(packed["means"][:, 0])
    assert not np.array_equal(order, np.arange(n))
    got = {k: v[order] for k, v in packed.items()}
    for key, err in (("means", 1 / 8192), ("scales", 1 / 32), ("sh0", 0.0131), ("shN", 0.06251)):
        np.testing.assert_allclose(got[key], src[key], atol=err, rtol=0)
    np.testing.assert_allclose(expit(got["opacities"]), expit(src["opacities"]), atol=1 / 510)
    unit = src["quats"] / np.linalg.norm(src["quats"], axis=1, keepdims=True)
    # q and -q represent the same rotation.
    assert np.min(np.abs(np.sum(got["quats"] * unit, axis=1))) > 0.99999


def test_sign_invariant_rotations_and_invalid_rotation():
    q = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]], float)
    assert (pack_rotations(q) >> 30).tolist() == [0, 1, 2, 3]
    assert np.array_equal(unpack_rotations(pack_rotations(-q)), q)
    with pytest.raises(ValueError, match="Degenerate"):
        pack_rotations(np.zeros((1, 4)))


@pytest.mark.parametrize(
    ("key", "value"), [("means", 2048), ("means", -2049), ("scales", np.nan), ("shN", np.inf)]
)
def test_invalid_parameters_never_wrap_or_disappear(key, value, tmp_path):
    src = example()
    src[key].flat[0] = value
    with pytest.raises(ValueError):
        write_spz(tmp_path / "bad.spz", src, 1)
    assert not (tmp_path / "bad.spz").exists()


@pytest.mark.parametrize(
    "raw",
    [
        b"NGSP",
        struct.pack("<4sII4B", b"NGSP", 3, 10_000_001, 0, 12, 0, 0),
        struct.pack("<4sII4B", b"NGSP", 3, 1, 1, 12, 0, 0) + bytes(28),
        struct.pack("<4sII4B", b"NGSP", 3, 1, 1, 12, 0, 0) + bytes(30),
        struct.pack("<4sII4B", b"NGSP", 2, 1, 1, 12, 0, 0) + bytes(29),
    ],
)
def test_bad_streams_fail_before_scoring(tmp_path, raw):
    path = tmp_path / "broken.spz"
    path.write_bytes(gzip.compress(raw))
    with pytest.raises(ValueError, match="SPZ"):
        read_spz(path)


def test_ply_orders_harmonics_by_channel_and_preserves_wxyz(tmp_path):
    src = example()
    src["shN"][0] = np.arange(9).reshape(3, 3) / 16
    spz = tmp_path / "one.spz"
    write_spz(spz, src, 1)
    out = tmp_path / "out.ply"
    ply(spz, out)
    header, data = out.read_bytes().split(b"end_header\n")
    assert header.startswith(b"ply\nformat binary_little_endian 1.0\nelement vertex 1")
    assert header.endswith(b"property float rot_3\n")
    fields = np.frombuffer(data, dtype="<f4")
    np.testing.assert_array_equal(fields[9:18] * 16, [0, 3, 6, 1, 4, 7, 2, 5, 8])
    np.testing.assert_array_equal(fields[-4:], [1, 0, 0, 0])
    with pytest.raises(FileExistsError):
        ply(spz, out)


def test_sparse_ply_preserves_colour_bytes(tmp_path):
    np.savez(
        tmp_path / "seeds.npz", xyz=np.array([[1.0, 2.0, 3.0]]), rgb=np.array([[1, 2, 255]], dtype=np.uint8)
    )
    out = tmp_path / "sparse.ply"
    ply(tmp_path, out)
    assert out.read_bytes().endswith(struct.pack("<3f3B", 1, 2, 3, 1, 2, 255))
