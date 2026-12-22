# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
import numpy as np

import utils.constants as C


def preprocess(
    qpos: np.ndarray, rgb_image: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize the robot state and convert the camera image to the model inputs.

    Parameters
    ----------
    qpos
        Current joint positions [left_arm(6) + gripper | right_arm(6) + gripper],
        shape [14].
    rgb_image
        Top camera image, shape [480, 640, 3], dtype uint8.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The ``qpos`` input, float32 [1, 14], and the ``image`` input, float32
        [1, 3, 480, 640] scaled to 0-1.
    """
    qpos_in = ((qpos - C.QPOS_MEAN) / C.QPOS_STD).astype(np.float32)[None]
    image_in = np.ascontiguousarray(
        rgb_image.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    )
    return qpos_in, image_in


def postprocess(actions: np.ndarray) -> np.ndarray:
    """Undo the action normalization.

    Parameters
    ----------
    actions
        Model output, shape [1, 100, 14].

    Returns
    -------
    np.ndarray
        Absolute joint targets, shape [100, 14], in the units the sim takes.
    """
    return actions[0] * C.ACTION_STD + C.ACTION_MEAN
