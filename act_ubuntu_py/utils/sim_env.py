# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
# Portions adapted from https://github.com/tonyzhaozh/act (sim_env.py,
# constants.py, utils.py at commit 742c753):
# Copyright (c) 2023 Tony Z. Zhao
# SPDX-License-Identifier: MIT
# Drives MuJoCo directly instead of through dm_control.
from pathlib import Path

import mujoco
import numpy as np

import utils.constants as C

SCENE_FILENAME = "bimanual_viperx_transfer_cube.xml"

# 0.02 s control step over the model's 0.002 s physics step.
_PHYSICS_STEPS_PER_CONTROL = 10

_START_ARM_POSE = np.tile([0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239], 2)

_GRIPPER_OPEN = 0.05800
_GRIPPER_CLOSE = 0.01844


def _normalize_gripper(position: float) -> float:
    return (position - _GRIPPER_CLOSE) / (_GRIPPER_OPEN - _GRIPPER_CLOSE)


def _unnormalize_gripper(normalized: float) -> float:
    return normalized * (_GRIPPER_OPEN - _GRIPPER_CLOSE) + _GRIPPER_CLOSE


_CUBE_Z = 0.05
# A click within this many metres outside the placement area snaps to its edge.
_SNAP_MARGIN_M = 0.01
# Where the cube waits, far below the table and outside every camera, until placed.
_HIDDEN_CUBE_POSE = np.array([0.0, 0.5, -10.0, 1, 0, 0, 0])
_TOP_CAMERA = "top"


def cube_full_pos(x: float, y: float) -> np.ndarray:
    """Build the cube's free-joint pose for a position on the table.

    Parameters
    ----------
    x
        Table x position in metres.
    y
        Table y position in metres.

    Returns
    -------
    np.ndarray
        Free-joint pose [x, y, z, qw, qx, qy, qz], shape [7].
    """
    return np.array([x, y, _CUBE_Z, 1, 0, 0, 0])


class TransferCubeSim:
    """Two ViperX arms and a cube on a table; the policy has to hand the cube over."""

    def __init__(self, assets_dir: Path) -> None:
        """Load the MuJoCo scene and create the camera renderer.

        Parameters
        ----------
        assets_dir
            Directory holding the scene XML (``SCENE_FILENAME``) and its meshes.
        """
        self.model = mujoco.MjModel.from_xml_path(str(assets_dir / SCENE_FILENAME))
        self.data = mujoco.MjData(self.model)
        self._renderer = mujoco.Renderer(self.model, C.IMAGE_HEIGHT, C.IMAGE_WIDTH)
        mujoco.mj_forward(self.model, self.data)
        self._camera_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, _TOP_CAMERA
        )
        self._focal_px = (C.IMAGE_HEIGHT / 2) / np.tan(
            np.radians(self.model.cam_fovy[self._camera_id]) / 2
        )

    def table_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        """Project a point on the table into the top camera image.

        Parameters
        ----------
        x
            Table x position in metres.
        y
            Table y position in metres.

        Returns
        -------
        tuple[float, float]
            Pixel (u, v) in the 640x480 top image, u to the right, v down.
        """
        position = self.data.cam_xpos[self._camera_id]
        rotation = self.data.cam_xmat[self._camera_id].reshape(3, 3)
        local = rotation.T @ (np.array([x, y, _CUBE_Z]) - position)
        return (
            C.IMAGE_WIDTH / 2 + self._focal_px * local[0] / -local[2],
            C.IMAGE_HEIGHT / 2 - self._focal_px * local[1] / -local[2],
        )

    def placement_area_pixels(self) -> tuple[int, int, int, int]:
        """Return the cube placement area as a pixel box in the top camera image.

        Returns
        -------
        tuple[int, int, int, int]
            (left, top, right, bottom) pixel coordinates.
        """
        left, top = self.table_to_pixel(C.PLACEMENT_X[0], C.PLACEMENT_Y[1])
        right, bottom = self.table_to_pixel(C.PLACEMENT_X[1], C.PLACEMENT_Y[0])
        return round(left), round(top), round(right), round(bottom)

    def click_to_table(self, fx: float, fy: float) -> tuple[float, float] | None:
        """Turn a click on the top camera image into a cube position.

        Parameters
        ----------
        fx
            Click position across the image, 0.0 (left) to 1.0 (right).
        fy
            Click position down the image, 0.0 (top) to 1.0 (bottom).

        Returns
        -------
        tuple[float, float] | None
            Table (x, y) in metres under the click, snapped onto the placement area if
            within a few pixels of it, or None if the click is further outside.
        """
        u, v = fx * C.IMAGE_WIDTH, fy * C.IMAGE_HEIGHT
        position = self.data.cam_xpos[self._camera_id]
        rotation = self.data.cam_xmat[self._camera_id].reshape(3, 3)
        ray = rotation @ np.array(
            [
                (u - C.IMAGE_WIDTH / 2) / self._focal_px,
                -(v - C.IMAGE_HEIGHT / 2) / self._focal_px,
                -1.0,
            ]
        )
        if ray[2] >= 0:
            return None
        point = position + (_CUBE_Z - position[2]) / ray[2] * ray
        x = min(max(point[0], C.PLACEMENT_X[0]), C.PLACEMENT_X[1])
        y = min(max(point[1], C.PLACEMENT_Y[0]), C.PLACEMENT_Y[1])
        if abs(point[0] - x) > _SNAP_MARGIN_M or abs(point[1] - y) > _SNAP_MARGIN_M:
            return None
        return float(x), float(y)

    def reset(self, box_pose: np.ndarray | None = None) -> None:
        """Put the arms in their start pose and the cube at `box_pose`.

        Parameters
        ----------
        box_pose
            Cube free-joint pose, shape [7] (see `cube_full_pos`). If None the cube is
            moved out of sight, for the scene shown before the user places it.
        """
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:16] = _START_ARM_POSE
        self.data.ctrl[:] = _START_ARM_POSE
        self.data.qpos[-7:] = _HIDDEN_CUBE_POSE if box_pose is None else box_pose
        mujoco.mj_forward(self.model, self.data)

    def qpos(self) -> np.ndarray:
        """Return the robot state the policy sees.

        Returns
        -------
        np.ndarray
            [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)] as
            float32, shape [14]; gripper positions are normalized to 0 (closed) - 1
            (open).
        """
        raw = self.data.qpos
        return np.concatenate(
            [
                raw[:6],
                [_normalize_gripper(raw[6])],
                raw[8:14],
                [_normalize_gripper(raw[14])],
            ]
        ).astype(np.float32)

    def render(self, camera: str = _TOP_CAMERA) -> np.ndarray:
        """Render a camera view.

        Parameters
        ----------
        camera
            Name of a camera in the scene, e.g. ``top`` or ``angle``.

        Returns
        -------
        np.ndarray
            RGB image, shape [480, 640, 3], dtype uint8.
        """
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def step(self, action: np.ndarray) -> None:
        """Advance one 0.02 s control step with absolute joint targets.

        Parameters
        ----------
        action
            Target [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)],
            shape [14], gripper normalized as in `qpos`.
        """
        left_gripper = _unnormalize_gripper(action[6])
        right_gripper = _unnormalize_gripper(action[13])
        self.data.ctrl[:] = np.concatenate(
            [
                action[:6],
                [left_gripper, -left_gripper],
                action[7:13],
                [right_gripper, -right_gripper],
            ]
        )
        mujoco.mj_step(self.model, self.data, _PHYSICS_STEPS_PER_CONTROL)

    def transferred(self) -> bool:
        """Whether the left gripper holds the cube off the table (a handover)."""
        pairs = set()
        for contact in self.data.contact[: self.data.ncon]:
            first = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1
            )
            second = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2
            )
            pairs.add((first, second))
        return ("red_box", "vx300s_left/10_left_gripper_finger") in pairs and (
            "red_box",
            "table",
        ) not in pairs

    def close(self) -> None:
        """Release the renderers' GL contexts."""
        self._renderer.close()
