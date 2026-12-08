# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
import argparse
import os
import queue
import time
from pathlib import Path

import numpy as np
import utils.constants as C
from ai_edge_litert.interpreter import Delegate, Interpreter
from qai_hub_apps_utils.config import AppInfo, ModelMetadata
from qai_hub_apps_utils.draw import draw_box_from_xyxy
from qai_hub_apps_utils.fps import FpsCounter
from qai_hub_apps_utils.platform import get_current_device
from qai_hub_apps_utils.webui import WebUI
from utils.model_io_processing import postprocess, preprocess

MESA_EGL_VENDOR_FILE = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"


def build_interpreter(
    model_path: str, args: argparse.Namespace
) -> tuple[Interpreter, str]:
    """Create a TFLite interpreter, preferring the QNN HTP delegate.

    Parameters
    ----------
    model_path
        Path to the ``.tflite`` model file.
    args
        Parsed CLI arguments (uses ``qairt_path`` and ``hexagon_version``).

    Returns
    -------
    tuple[Interpreter, str]
        An allocated interpreter, and the backend it runs on ("NPU" when
        delegated to the HTP, else "CPU").
    """
    lib_dir = args.qairt_path / "lib"
    try:
        delegate = Delegate(
            lib_dir / "aarch64-oe-linux-gcc11.2" / "libQnnTFLiteDelegate.so",
            {
                "backend_type": "htp",
                "htp_performance_mode": "2",
                "library_path": str(
                    lib_dir / "aarch64-oe-linux-gcc11.2" / "libQnnHtp.so"
                ),
                "skel_library_dir": str(
                    lib_dir / f"hexagon-{args.hexagon_version}" / "unsigned"
                ),
            },
        )
        interpreter = Interpreter(model_path, experimental_delegates=[delegate])
        interpreter.allocate_tensors()
        print("Using QNN HTP delegate for inference.", flush=True)
        return interpreter, "NPU"
    except (RuntimeError, ValueError, OSError) as exc:
        print(
            "WARNING: could not run the model on the HTP "
            f"({type(exc).__name__}: {exc}).\n"
            "         Falling back to CPU execution, which is significantly slower.",
            flush=True,
        )

    interpreter = Interpreter(model_path)
    interpreter.allocate_tensors()
    print("Using CPU for inference.", flush=True)
    return interpreter, "CPU"


def main(args: argparse.Namespace) -> None:
    if not args.hexagon_version:
        raise SystemExit(
            "Unknown Hexagon version for this device. "
            "Pass it with --hexagon-version <e.g. v73>."
        )

    # MuJoCo reads MUJOCO_GL when it is first imported.
    os.environ.setdefault("MUJOCO_GL", "egl")
    # MuJoCo needs desktop OpenGL; the proprietary Adreno EGL driver is GLES-only
    # and, when it initializes, is picked before Mesa. Restrict EGL to Mesa.
    if Path(MESA_EGL_VENDOR_FILE).is_file():
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", MESA_EGL_VENDOR_FILE)
    from utils.sim_env import TransferCubeSim, cube_full_pos

    models_dir = Path("models")
    metadata = ModelMetadata.load(models_dir)
    interpreter, backend = build_interpreter(
        str(models_dir / metadata.model_filename), args
    )
    inputs = {d["name"]: d["index"] for d in interpreter.get_input_details()}
    outputs = {d["name"]: d["index"] for d in interpreter.get_output_details()}
    sim = TransferCubeSim(Path("sim_assets"))

    info = AppInfo.load()
    ui = WebUI()
    ui.set_windows(1, 2, titles=["Top view (model input)", "Angle view"])
    ui.set_title(info.name)
    cube_pos: tuple[float, float] | None = args.cube_pos
    ui.start_thread()

    model_section = {
        "title": "Model",
        "rows": [
            ("Model", metadata.model_id),
            ("Use case", info.use_case),
            ("Precision", ", ".join(info.precisions)),
            ("Backend", f"{info.runtime.upper()} ({backend})"),
        ],
    }

    def show(
        top: np.ndarray,
        angle: np.ndarray,
        status: str,
        inference: str = "-",
        fps: str = "-",
        caption: str = "",
    ) -> None:
        """Update both views, the top view's caption and the info panel."""
        ui.set_frame(top[..., ::-1], window=0)
        ui.set_frame(angle[..., ::-1], window=1)
        ui.set_text(caption, window=0)
        ui.set_sections(
            [
                model_section,
                {
                    "title": "Policy",
                    "rows": [
                        ("Task", "Transfer a cube"),
                        ("Status", status),
                        ("Inference", inference),
                        ("FPS", fps),
                    ],
                },
            ]
        )

    sim.reset()
    top, angle = sim.render("top"), sim.render("angle")
    left, upper, right, lower = sim.placement_area_pixels()
    draw_box_from_xyxy(top, (left, upper), (right, lower), size=2)

    try:
        if cube_pos is None:
            clicks: queue.Queue[tuple[float, float]] = queue.Queue()
            ui.on_click(0, lambda fx, fy: clicks.put((fx, fy)))
            print(
                "Ready: click inside the box in the web UI to place the cube.",
                flush=True,
            )
            while cube_pos is None:
                show(
                    top,
                    angle,
                    "-",
                    caption="Click inside the box to place the cube",
                )
                # A live window only paints a frame once the next one arrives.
                try:
                    fx, fy = clicks.get(timeout=0.5)
                except queue.Empty:
                    continue
                cube_pos = sim.click_to_table(fx, fy)
        print(f"Cube at x={cube_pos[0]:.3f} m, y={cube_pos[1]:.3f} m", flush=True)

        sim.reset(cube_full_pos(*cube_pos))
        fps_counter = FpsCounter()
        inference_ms = 0.0
        status = "-"
        chunk = np.zeros((C.NUM_QUERIES, C.STATE_DIM), dtype=np.float32)
        for step in range(C.EPISODE_LEN):
            started = time.perf_counter()
            if step % C.NUM_QUERIES == 0:
                model_image = sim.render("top")
                t0 = time.perf_counter()
                qpos_in, image_in = preprocess(sim.qpos(), model_image)
                interpreter.set_tensor(inputs["qpos"], qpos_in)
                interpreter.set_tensor(inputs["image"], image_in)
                interpreter.invoke()
                chunk = postprocess(interpreter.get_tensor(outputs["actions"]))
                inference_ms = (time.perf_counter() - t0) * 1000
            sim.step(chunk[step % C.NUM_QUERIES])

            last_step = step == C.EPISODE_LEN - 1
            if step % 5 == 0 or last_step:
                transferred = sim.transferred()
                if transferred:
                    status = "Transfer passed"
                elif last_step:
                    status = "Transfer failed"
                fps_counter.tick()
                show(
                    sim.render("top"),
                    sim.render("angle"),
                    status,
                    f"{inference_ms:.1f} ms",
                    f"{fps_counter.fps():.1f}",
                )
            time.sleep(max(0.0, 0.02 - (time.perf_counter() - started)))

        print(f"Done: {status}, last inference {inference_ms:.1f} ms", flush=True)
        # Linger so the page (polls every 500 ms) shows the final frames before exit.
        time.sleep(1.5)
        if not transferred:
            raise SystemExit("Transfer failed.")
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ACT robot policy (bimanual sim)")
    parser.add_argument(
        "--qairt-path", type=Path, required=True, help="Path to QAIRT SDK root"
    )
    device = get_current_device()
    parser.add_argument(
        "--hexagon-version",
        type=str,
        default=device.htp_version if device and device.htp_version else None,
        help="Hexagon version of the device, e.g. v73. Defaults to the "
        "configured target device.",
    )
    parser.add_argument(
        "--cube",
        dest="cube_pos",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="Table position of the cube in metres, X in 0.05-0.19 and Y in 0.45-0.55. "
        "The app places the cube there and runs without waiting for a click. If not "
        "given, the cube is placed by a click in the web UI.",
    )

    args = parser.parse_args()
    if args.cube_pos and not (
        C.PLACEMENT_X[0] <= args.cube_pos[0] <= C.PLACEMENT_X[1]
        and C.PLACEMENT_Y[0] <= args.cube_pos[1] <= C.PLACEMENT_Y[1]
    ):
        parser.error(f"--cube is outside x {C.PLACEMENT_X}, y {C.PLACEMENT_Y} metres")
    main(args)
