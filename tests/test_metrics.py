import numpy as np
import pytest

from room_to_room.metrics import floater_fraction, nearest_train, psnr, summarize


def test_nearest_distances_and_angles_belong_to_one_training_camera():
    def frame(name, x, turn=False, held=False):
        camera = np.eye(4)
        camera[0, 3] = x
        if turn:
            camera[0, 0] = camera[2, 2] = -1
        return dict(name=name, c2w=camera.tolist(), holdout=held)

    frames = [
        frame("backwards", 0, True),
        frame("aligned", 1),
        frame("test", 0, held=True),
        frame("near", 0.01, held=True),
    ]
    scores = nearest_train(frames)
    assert set(scores) == {"test", "near"}
    assert scores["test"] == {"nearest_distance": 1.0, "nearest_angle_deg": 0.0}
    assert scores["near"]["nearest_distance"] == pytest.approx(0.99)


def test_depth_metric_counts_only_opaque_geometry_in_front_of_known_surfaces():
    measured = np.array([0.0, 2.0, 2.0, 2.0, 2.0, np.nan])
    rendered = np.array([0.0, 1.5, 1.7, 1.0, 2.0, 0.0])
    opacity = np.array([1.0, 1.0, 1.0, 0.4, 1.0, 1.0])
    assert floater_fraction(rendered, opacity, measured) == pytest.approx(0.25)
    assert floater_fraction(rendered, opacity, np.zeros_like(measured)) is None
    stats = summarize([dict(psnr=15, ssim=0.8, floaters=0.25), dict(psnr=25, ssim=0.9, floaters=None)])
    assert stats["depth_views"] == 1 and stats["floaters"] == 0.25
    assert stats["psnr"] == 20 and stats["ssim"] == pytest.approx(0.85)


def test_psnr_measures_srgb_error_before_display_encoding():
    image = np.zeros((16, 16, 3), dtype=np.float32)
    assert psnr(image, image + 0.1) == pytest.approx(20)
    assert psnr(image, image) == 120.0
