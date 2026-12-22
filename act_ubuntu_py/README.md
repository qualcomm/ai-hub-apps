# ACT Robot Policy app

A Python app that runs the [ACT](https://aihub.qualcomm.com/iot/models/act) (Action
Chunking with Transformers) robot policy on the NPU with LiteRT. A simulated bimanual
ViperX robot ([MuJoCo](https://mujoco.org/)) gives the model its 14 joint positions and a
640x480 top-camera image; the model predicts the next 100 joint targets, and the robot
hands a cube from one arm to the other. The simulation is streamed to a web page.

ACT is a policy, not a vision model: it was trained only on this simulated scene, so it
needs the simulation as its input. A real camera would give meaningless actions.

> [!WARNING]
> The container runs `--privileged` for DSP access and serves the web UI on
> `0.0.0.0:8080` with **no authentication**. Only run this on a trusted network.

## Requirements

- ARM64 Ubuntu 22.04+ or compatible Linux
- Docker

## Setup

### Option A: Using the CLI (Recommended)

```bash
pip install qai-hub-apps
qai-hub-apps fetch act_ubuntu_py --model act --output-dir ~
cd ~/act_ubuntu_py
```

### Option B: Cloning the Repo

The app directory is self-contained, but **model weights are not included**. Download the
float TFLite ACT bundle from [AI Hub Models](https://aihub.qualcomm.com/iot/models/act),
unzip it and copy both files into `models/`:
- `models/act.tflite` — the model weights
- `models/metadata.json` — the model I/O metadata that ships in the bundle

## Build

### Install Docker

Follow [these instructions](https://docs.docker.com/engine/install/ubuntu/#install-using-the-repository) to install Docker.

> [!IMPORTANT]
> To use the Docker path, you currently need to build the base image that carries the
> toolchain, then point the app at it. From this app directory:
>
> ```bash
> docker build -f base.Dockerfile -t qai-hub-apps-ubuntu-base:local .
> export QAIHA_BASE_IMAGE=qai-hub-apps-ubuntu-base:local
> ```
>
> The image is reused by every later build, and the same one works for every Ubuntu app
> on the same CLI version. If the CLI is upgraded (or downgraded), make sure to rebuild
> the base. Alternatively, run the app natively on the host with `--no-docker` and skip
> Docker entirely.

## Run

`./launch.sh` installs the Qualcomm host packages (Adreno, FastRPC, QNN) if they are
missing, builds the app's Docker image on first use, installs the app's dependencies
inside the container, then runs the app. App arguments go after `--`; add `--no-docker` to
run natively on the host instead.

Start with the app's self-test:

```bash
./launch.sh --test -- --hexagon-version <HEX_VER>
```

`test.sh` runs the simulation once, headless, with the cube at a fixed position
(`--cube 0.1 0.5`) and prints the result (`Transfer passed` when the left gripper
ends up holding the cube, `Transfer failed` otherwise). The self-test fails if the
transfer fails or if the model fell back from the NPU to the CPU.

Run the live demo:

```bash
./launch.sh -- --hexagon-version <HEX_VER>
```

Open `http://<device-ip>:8080`. The left view is the camera the model sees, the right view
is a second angle. The robot waits with no cube on the table, and the app runs one
handover and then exits:

1. Click inside the box in the left view to place the cube there. The box is the
   middle of the cube positions the model was trained on, where it reliably completes the
   handover. A click just outside it snaps to the edge, and a click further away is
   ignored.
2. The robot runs the handover (up to 400 control steps, about 8 s, and it stops as soon
   as the handover is done). The Status row reads `-` until the result: `Transfer passed`
   once the left gripper holds the cube, or `Transfer failed` if the run ends without that.
3. The final frames and result stay on screen for a moment, then the app exits. Start it
   again for another run.

The info panel also shows the task, the model latency and the FPS of the rendered
simulation (a frame is published every 5th control step, up to 10 FPS).

> [!NOTE]
> The model was trained on cube positions with x 0-0.2 m and y 0.4-0.6 m, but near the
> edges and corners of that range it often fails. The box (x 0.05-0.19 m, y
> 0.45-0.55 m) leaves those out. `Transfer failed` inside the box would be unexpected.

Useful option: `--cube X Y` places the cube there and runs without waiting for a click
(X in 0.05-0.19 m and Y in 0.45-0.55 m; a position outside that box is rejected).

> [!IMPORTANT]
> `--hexagon-version` must match your device's Hexagon DSP version unless it can be
> detected from the configured target device. To find it, visit the
> [AI Hub device catalogue](https://workbench.aihub.qualcomm.com/devices/).

## Licenses

`utils/sim_env.py` is adapted from [tonyzhaozh/act](https://github.com/tonyzhaozh/act)
(MIT). The simulation scene and meshes are not stored in this repo: `install_runtime.sh`
downloads them into `sim_assets/` (checksum verified). They are the unmodified files of the
[`gym-aloha`](https://pypi.org/project/gym-aloha/) package (Apache-2.0, adapted from the
same ACT/ALOHA sources), and its `LICENSE` is included in the download.
