"""PyAV compatibility shims.

PyAV 13 removed ``VideoFrame.rotation``. The display transform now lives in the
frame's ``DISPLAYMATRIX`` side data, stored as a 3x3 matrix in 16.16 fixed point.
Older wheels expose ``frame.rotation`` directly and do not always attach the side
data to every frame, so read whichever the installed PyAV provides.

The returned angle follows the old attribute's convention: degrees, positive
clockwise. Callers apply it as ``np.rot90(frames, k=-round(rotation / 90))``.
"""

# AV_DISPLAY_MATRIX entries are 16.16 fixed point.
_DISPLAY_MATRIX_ONE = 65536.0


def _display_matrix_degrees(side_data):
    import numpy as np

    matrix = np.frombuffer(bytes(side_data), dtype="<i4", count=9)
    if matrix.size != 9:
        return None
    m = matrix.astype("float64") / _DISPLAY_MATRIX_ONE
    # ffmpeg's av_display_rotation_get returns a counter-clockwise angle; the
    # frame.rotation attribute this replaces reported it clockwise.
    return float(-np.degrees(np.arctan2(m[1], m[0])))


def frame_rotation(frame):
    """Clockwise display rotation of a decoded frame in degrees, 0.0 if untagged."""
    rotation = getattr(frame, "rotation", None)
    if rotation is not None:
        return float(rotation)

    side_data = getattr(frame, "side_data", None)
    if side_data is None:
        return 0.0
    try:
        from av.sidedata.sidedata import Type
    except ImportError:
        return 0.0
    try:
        entry = side_data.get(Type.DISPLAYMATRIX)
    except Exception:
        return 0.0
    if entry is None:
        return 0.0
    try:
        degrees = _display_matrix_degrees(entry)
    except Exception:
        return 0.0
    return 0.0 if degrees is None else degrees


__all__ = ["frame_rotation"]
