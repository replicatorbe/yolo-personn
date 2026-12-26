import av
import cv2
import numpy as np
import pytest

from yolo_personn.services.motion import SIZE
from yolo_personn.services.video import Frame

SCENE = cv2.resize(
    np.random.default_rng(2).integers(0, 255, (9, 16, 3), np.uint8),
    (1280, 720),
    interpolation=cv2.INTER_CUBIC,
)


@pytest.mark.parametrize("pixels", ["yuv420p", "yuvj420p", "yuv444p", "nv12"])
def test_luma_of_a_stream_matches_its_colors(pixels):
    picture = av.VideoFrame.from_ndarray(SCENE, format="bgr24").reformat(format=pixels)
    colors = Frame(picture.to_ndarray(format="bgr24"), 0).luma(SIZE)
    direct = Frame(None, 0, picture).luma(SIZE)
    assert direct.shape == colors.shape == SIZE[::-1]
    assert np.abs(direct.astype(int) - colors).mean() < 3


def test_colors_are_computed_once_and_only_on_demand():
    class Picture:
        calls = 0
        real = av.VideoFrame.from_ndarray(SCENE, format="bgr24").reformat(format="yuv420p")
        format, planes, color_range = real.format, real.planes, real.color_range

        def to_ndarray(self, format):
            self.calls += 1
            return self.real.to_ndarray(format=format)

    picture = Picture()
    frame = Frame(None, 5, picture)
    frame.luma(SIZE)
    assert picture.calls == 0
    assert frame.image.shape == SCENE.shape and frame.image is frame.image
    assert picture.calls == 1
