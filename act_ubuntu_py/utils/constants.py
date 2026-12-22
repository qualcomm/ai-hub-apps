# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
import numpy as np

# Actions the model emits per query.
NUM_QUERIES = 100
STATE_DIM = 14
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640
# The model was trained on 400-step episodes.
EPISODE_LEN = 400

# Normalization statistics of the sim_transfer_cube_scripted dataset the
# checkpoint was trained on (from qai_hub_models/models/act/app.py).
QPOS_MEAN = np.array(
    [
        -0.00537633,
        -0.48886874,
        1.0137362,
        -0.00614296,
        -0.5179885,
        1.1218411,
        0.6895667,
        -0.01392809,
        -0.32401496,
        0.48143452,
        0.01457404,
        0.7713909,
        -0.0268569,
        0.70872617,
    ],
    dtype=np.float32,
)
QPOS_STD = np.array(
    [
        0.01,
        0.52801144,
        0.19804354,
        0.01640159,
        0.3591711,
        0.5998051,
        0.25531325,
        0.11724292,
        0.5045925,
        0.44841644,
        0.15253916,
        0.30429485,
        0.2432673,
        0.2474613,
    ],
    dtype=np.float32,
)
ACTION_MEAN = np.array(
    [
        -0.00541835,
        -0.4803254,
        1.0102423,
        -0.00421979,
        -0.5297607,
        1.1214392,
        0.5875,
        -0.01391168,
        -0.3181911,
        0.47349554,
        0.01695838,
        0.7741717,
        -0.02683119,
        0.59625,
    ],
    dtype=np.float32,
)
ACTION_STD = np.array(
    [
        0.01,
        0.51985204,
        0.19778018,
        0.01628644,
        0.3604608,
        0.59961,
        0.42410523,
        0.11886074,
        0.4958926,
        0.44617707,
        0.15482497,
        0.29403326,
        0.2432429,
        0.38613003,
    ],
    dtype=np.float32,
)

# Cube positions (metres on the table) the user may pick: the middle of the trained
# range (x 0-0.2, y 0.4-0.6), since the policy often fails near its edges.
PLACEMENT_X = (0.05, 0.19)
PLACEMENT_Y = (0.45, 0.55)
