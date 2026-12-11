"""Tests for the PyAV rotation shim (PyAV >= 13 dropped VideoFrame.rotation)."""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lightx2v.utils.pyav_compat import frame_rotation

ONE = 65536  # 16.16 fixed point


def matrix_bytes(entries):
    return np.array(entries, dtype="<i4").tobytes()


class FakeSideData:
    def __init__(self, payload=None, raises=False):
        self.payload = payload
        self.raises = raises

    def get(self, _type):
        if self.raises:
            raise RuntimeError("no such side data")
        return self.payload


class Entry:
    def __init__(self, payload):
        self.payload = payload

    def __bytes__(self):
        return self.payload


class FakeFrame:
    def __init__(self, rotation=None, side_data=None):
        if rotation is not None:
            self.rotation = rotation
        if side_data is not None:
            self.side_data = side_data


class FrameRotationTest(unittest.TestCase):
    def test_old_pyav_attribute_wins(self):
        frame = FakeFrame(rotation=90, side_data=FakeSideData(Entry(matrix_bytes([0, -ONE, 0, ONE, 0, 0, 0, 0, ONE]))))
        self.assertEqual(frame_rotation(frame), 90.0)

    def test_zero_rotation_attribute(self):
        self.assertEqual(frame_rotation(FakeFrame(rotation=0)), 0.0)

    def test_no_attributes_is_upright(self):
        self.assertEqual(frame_rotation(object()), 0.0)

    def test_display_matrix_90_clockwise(self):
        # What ffmpeg writes for -display_rotation 90 / "rotate=90".
        frame = FakeFrame(side_data=FakeSideData(Entry(matrix_bytes([0, -ONE, 0, ONE, 0, 0, 0, 0, ONE]))))
        self.assertEqual(frame_rotation(frame), 90.0)

    def test_display_matrix_270(self):
        frame = FakeFrame(side_data=FakeSideData(Entry(matrix_bytes([0, ONE, 0, -ONE, 0, 0, 0, 0, ONE]))))
        self.assertEqual(frame_rotation(frame), -90.0)

    def test_display_matrix_180_turns_by_half_turn(self):
        frame = FakeFrame(side_data=FakeSideData(Entry(matrix_bytes([-ONE, 0, 0, 0, -ONE, 0, 0, 0, ONE]))))
        turns = round(frame_rotation(frame) / 90.0) % 4
        self.assertEqual(turns, 2)

    def test_display_matrix_identity(self):
        frame = FakeFrame(side_data=FakeSideData(Entry(matrix_bytes([ONE, 0, 0, 0, ONE, 0, 0, 0, ONE]))))
        self.assertEqual(frame_rotation(frame), 0.0)

    def test_missing_side_data(self):
        self.assertEqual(frame_rotation(FakeFrame(side_data=FakeSideData(None))), 0.0)

    def test_side_data_lookup_failure(self):
        self.assertEqual(frame_rotation(FakeFrame(side_data=FakeSideData(raises=True))), 0.0)

    def test_short_payload_is_ignored(self):
        frame = FakeFrame(side_data=FakeSideData(Entry(matrix_bytes([ONE, 0, 0]))))
        self.assertEqual(frame_rotation(frame), 0.0)

    def test_turns_drive_a_clockwise_rotation(self):
        # The call sites rotate with np.rot90(k=-turns); 90 must be one clockwise turn.
        frame = FakeFrame(side_data=FakeSideData(Entry(matrix_bytes([0, -ONE, 0, ONE, 0, 0, 0, 0, ONE]))))
        turns = round(frame_rotation(frame) / 90.0) % 4
        self.assertEqual(turns, 1)
        image = np.arange(6).reshape(2, 3)
        rotated = np.rot90(image, k=-turns, axes=(0, 1))
        self.assertEqual(rotated.shape, (3, 2))
        self.assertEqual(rotated[0].tolist(), [3, 0])


if __name__ == "__main__":
    unittest.main()
