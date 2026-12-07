# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SeedVR2 input decoding honours the display rotation of portrait clips.

Phones store portrait video landscape with a display matrix, so ``read_video``
must rotate decoded frames to display orientation; otherwise the restored
clip comes out sideways (vllm-project/vllm-omni#11795).
"""

from __future__ import annotations

import math
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm_omni.diffusion.models.seedvr2.pipeline_seedvr2 import read_video

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# Coded 8x4 marker: R identifies the column, G the row, so a rotation is
# visible in both the shape and the pixel positions.
WIDTH, HEIGHT = 8, 4
FPS = 24


def _marker_frame() -> np.ndarray:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            frame[y, x] = [x * 32, y * 64, 0]
    return frame


def _write_source(path: Path, frames: int) -> None:
    """A constant-rate lossless source, written with the repo's ffmpeg."""
    import imageio_ffmpeg

    frame = _marker_frame()
    raw = np.stack([frame] * frames).tobytes()
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-frames:v",
            str(frames),
            "-c:v",
            "png",
            str(path),
        ],
        input=raw,
        check=True,
    )


def _set_display_rotation(path: Path, angle: int) -> None:
    """Patch the QuickTime track-header matrix to a display rotation.

    ffmpeg's CLI cannot write a rotation matrix, so the test writes it the
    way libavutil's ``av_display_rotation_set`` builds one: a pure rotation
    in 16.16 fixed point. The matrix offset depends on the tkhd version.
    """
    data = bytearray(path.read_bytes())
    atom = data.find(b"tkhd")
    assert atom > 0, "test source has no tkhd atom"
    start = atom - 4
    version = data[start + 8]
    matrix_at = start + 48 if version == 0 else start + 56
    assert len(data) >= matrix_at + 36, "tkhd atom is too short for a matrix"
    radians = math.radians(angle)
    cosine = round(math.cos(radians) * 65536)
    sine = round(math.sin(radians) * 65536)
    data[matrix_at : matrix_at + 36] = struct.pack(">9i", cosine, -sine, 0, sine, cosine, 0, 0, 0, 65536)
    path.write_bytes(bytes(data))


@pytest.mark.parametrize("rotation", [-90, 90, 180, 0])
def test_read_video_applies_display_rotation(tmp_path: Path, rotation: int) -> None:
    source = tmp_path / "portrait.mov"
    _write_source(source, frames=2)
    if rotation:
        _set_display_rotation(source, rotation)
    frames, video = read_video(source)
    expected = np.rot90(_marker_frame(), k=rotation // 90) if rotation else _marker_frame()
    assert video.fps == FPS
    assert frames.shape == (2, *expected.shape)
    assert frames.dtype == torch.uint8
    torch.testing.assert_close(frames, torch.from_numpy(np.stack([expected, expected])))
