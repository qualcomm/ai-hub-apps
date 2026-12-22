# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Read the dimensions of model input tensors from their shapes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TensorLayout:
    """The dimensions of a 4-D ``(N, H, W, C)`` or ``(N, C, H, W)`` tensor.

    Attributes
    ----------
    channels_first
        Whether the tensor is NCHW rather than NHWC.
    batch
        Batch size.
    height
        Height.
    width
        Width.
    channels
        Number of channels.
    """

    channels_first: bool
    batch: int
    height: int
    width: int
    channels: int


@dataclass(frozen=True)
class ClipLayout:
    """The dimensions of a 5-D ``(N, T, H, W, C)`` or ``(N, C, T, H, W)`` tensor.

    Attributes
    ----------
    channels_first
        Whether the channel axis precedes the frame axis (NCTHW).
    batch
        Batch size.
    num_frames
        Frames per clip.
    height
        Frame height.
    width
        Frame width.
    channels
        Number of channels.
    """

    channels_first: bool
    batch: int
    num_frames: int
    height: int
    width: int
    channels: int


def _channels_first(shape: Sequence[int], channels: int | None) -> bool:
    """Whether the channel axis of *shape* is axis 1 rather than the last axis.

    Parameters
    ----------
    shape
        Tensor shape.
    channels
        Expected number of channels; the axis of that size is the channel axis.
        If None, the smaller of axis 1 and the last axis is taken to be it.

    Returns
    -------
    bool
        True if the channel axis is axis 1.

    Raises
    ------
    ValueError
        If the channel axis cannot be determined.
    """
    first, last = shape[1], shape[-1]
    if channels is None:
        if first == last:
            raise ValueError(
                f"Cannot tell the channel axis of {list(shape)}; pass channels."
            )
        return first < last
    if first == channels and last == channels:
        raise ValueError(
            f"Both axis 1 and the last axis of {list(shape)} have {channels} "
            "channels; cannot tell the layout."
        )
    if first == channels:
        return True
    if last == channels:
        return False
    raise ValueError(
        f"Expected axis 1 or the last axis of {list(shape)} to have {channels} "
        "channels."
    )


def parse_nhwc_nchw(shape: Sequence[int], channels: int | None = None) -> TensorLayout:
    """Read a 4-D NHWC or NCHW tensor shape.

    Parameters
    ----------
    shape
        Tensor shape, ``(N, H, W, C)`` or ``(N, C, H, W)``.
    channels
        Expected number of channels; locates the channel axis. If None, the
        smaller of axis 1 and the last axis is taken to be the channel axis.

    Returns
    -------
    TensorLayout
        The tensor's layout and dimensions.

    Raises
    ------
    ValueError
        If *shape* is not 4-D or its channel axis cannot be determined.
    """
    if len(shape) != 4:
        raise ValueError(f"Expected a 4-D NHWC or NCHW shape; got {list(shape)}.")
    if _channels_first(shape, channels):
        n, c, h, w = shape
        return TensorLayout(True, n, h, w, c)
    n, h, w, c = shape
    return TensorLayout(False, n, h, w, c)


def parse_nthwc_ncthw(shape: Sequence[int], channels: int | None = None) -> ClipLayout:
    """Read a 5-D NTHWC or NCTHW clip (video) tensor shape.

    Parameters
    ----------
    shape
        Tensor shape, ``(N, T, H, W, C)`` or ``(N, C, T, H, W)``.
    channels
        Expected number of channels; locates the channel axis. If None, the
        smaller of axis 1 and the last axis is taken to be the channel axis.

    Returns
    -------
    ClipLayout
        The clip's layout and dimensions.

    Raises
    ------
    ValueError
        If *shape* is not 5-D or its channel axis cannot be determined.
    """
    if len(shape) != 5:
        raise ValueError(f"Expected a 5-D NTHWC or NCTHW shape; got {list(shape)}.")
    if _channels_first(shape, channels):
        n, c, t, h, w = shape
        return ClipLayout(True, n, t, h, w, c)
    n, t, h, w, c = shape
    return ClipLayout(False, n, t, h, w, c)
