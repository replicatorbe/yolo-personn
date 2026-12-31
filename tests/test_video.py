import time
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from yolo_personn.services.motion import SIZE
from yolo_personn.services.video import Frame, LiveSource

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


def test_unexpected_error_takes_the_camera_offline_then_it_comes_back(monkeypatch):
    opened = []

    class Container:
        streams = SimpleNamespace(video=[SimpleNamespace(codec_context=SimpleNamespace(thread_count=0))])

        def __enter__(self):
            return self

        def __exit__(self, *_): ...

        def decode(self, stream):
            yield object()
            if len(opened) == 1:
                raise RuntimeError("imprévu")
            time.sleep(5)

    monkeypatch.setattr(av, "open", lambda *a, **k: opened.append(1) or Container())
    source = LiveSource("cam", "rtsp://x", reconnect_s=1.2)
    source.start()
    seen = []
    for frame in source.frames(20):
        seen.append(frame is not None)
        if seen[-1] and False in seen:
            break
    source.stop()
    assert len(opened) == 2
