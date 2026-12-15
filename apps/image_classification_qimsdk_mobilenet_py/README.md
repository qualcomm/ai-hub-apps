# Image Classification with QIM SDK

A sample application using QIM SDK Python app builder for image classification
via TFLite Runtime. It combines hardware-accelerated video decoding and encoding,
GPU preprocessing, and AI inference on the NPU with native `qtimlpostprocess`
(module `mobilenet-softmax` for all models). File or
USB camera input can be saved as annotated MP4 or served over RTSP with browser
preview.

## Requirements

- ARM64 Ubuntu 24.04; Arduino VENTUNO Q (Monza/IQ8275) is the configured CI target.
- Docker with CDI (Container Device Interface) support. Repository-packaged
  IMSDK apps run in Docker; the launcher does not support `--no-docker`.

## Setup

### Option A: Using the CLI (Recommended)

Install the CLI and fetch the app with a compatible model:

```bash
pip install qai-hub-apps
qai-hub-apps fetch image_classification_qimsdk_mobilenet_py --model efficientnet_b0 --output-dir ~
cd ~/image_classification_qimsdk_mobilenet_py
```

> [!NOTE]
> To use your own AI Hub export, pass its directory instead of a model ID:
>
> ```bash
> qai-hub-apps fetch image_classification_qimsdk_mobilenet_py --model <path/to/exported_model>
> ```

### Option B: Cloning the Repo

If you cloned the `release` branch of the [AI Hub Apps repository](https://github.com/qualcomm/ai-hub-apps/tree/release),
the app directory is already self-contained—but **model weights are not included**.
Download a compatible TFLite model (for example, EfficientNet-B0, ConvNext-Tiny,
or GPUNet) from [AI Hub Models](https://aihub.qualcomm.com/iot/models), unzip the
bundle, and copy these files into the app before running:

- `models/classifier.tflite` — the model file, renamed.
- `models/labels.txt` — the labels from the same model export.

See **Model Compatibility** below for the supported model/precision combinations.

## Build

### Install Docker

Follow the [Docker installation instructions for Ubuntu](https://docs.docker.com/engine/install/ubuntu/#install-using-the-repository).

### IMSDK device files

On first use, `./launch.sh` asks for consent and downloads the device's pinned
CDI and environment files to `/etc/cdi/qimsdk.json` and
`/etc/docker/env/qimsdk.env`. These expose the GPU, NPU, and video hardware.

## Model Compatibility

Native `qtimlpostprocess` handles the classification head using
`mobilenet-softmax` for **all supported models and precisions**. All supported
classifiers emit raw logits, so softmax is required to convert them into
probabilities and report correct confidence values. Reading logits directly as
probabilities can preserve the top-1 label while producing incorrect confidence
values. There is no per-model module selection or custom Python tensor
postprocessing, ONNX runtime, or local display sink.

The existing downloader uses the app's first precision (Float32) for model IDs.
To use W8A8, supply a matching local TFLite export through the existing local-model
fetch path. Both precisions use the same `mobilenet-softmax` module.

The table below lists 32 supported model families and 51 TFLite model/precision
combinations. The original 11 families (through Mobile-VIT) were visually
validated at the indicated precisions on the configured CI target (see
**Requirements**). The remaining 21 families are configured for the listed
precisions but have not been individually validated on-device. Their TFLite
exports emit raw logits and their listed precisions have release assets in
AI Hub Models 0.68.0; this does not establish native QIM SDK inference correctness.
No new device validation is claimed for them. Float32-only families do not imply
W8A8 availability.

| Model | TFLite precision | Postprocess module |
|---|---|---|
| EfficientNet-B0 | Float32 | `mobilenet-softmax` |
| ConvNext-Base | Float32 | `mobilenet-softmax` |
| ConvNext-Tiny | Float32 | `mobilenet-softmax` |
| ConvNext-Tiny | W8A8 | `mobilenet-softmax` |
| EfficientNet-V2-s | Float32 | `mobilenet-softmax` |
| Beit | Float32 | `mobilenet-softmax` |
| MNASNet05 | Float32 | `mobilenet-softmax` |
| EfficientNet-B4 | Float32 | `mobilenet-softmax` |
| GPUNet | Float32 | `mobilenet-softmax` |
| GPUNet | W8A8 | `mobilenet-softmax` |
| Sequencer2D | Float32 | `mobilenet-softmax` |
| Sequencer2D | W8A8 | `mobilenet-softmax` |
| LeViT | Float32 | `mobilenet-softmax` |
| Mobile-VIT | Float32 | `mobilenet-softmax` |
| GoogLeNet | Float32 | `mobilenet-softmax` |
| GoogLeNet | W8A8 | `mobilenet-softmax` |
| ResNet101 | Float32 | `mobilenet-softmax` |
| ResNet101 | W8A8 | `mobilenet-softmax` |
| ResNet50 | Float32 | `mobilenet-softmax` |
| ResNet50 | W8A8 | `mobilenet-softmax` |
| Inception-V3 | Float32 | `mobilenet-softmax` |
| Inception-V3 | W8A8 | `mobilenet-softmax` |
| MobileNet-V2 | Float32 | `mobilenet-softmax` |
| MobileNet-V2 | W8A8 | `mobilenet-softmax` |
| RegNet | Float32 | `mobilenet-softmax` |
| RegNet | W8A8 | `mobilenet-softmax` |
| ResNet18 | Float32 | `mobilenet-softmax` |
| ResNet18 | W8A8 | `mobilenet-softmax` |
| ResNeXt50 | Float32 | `mobilenet-softmax` |
| ResNeXt50 | W8A8 | `mobilenet-softmax` |
| ShuffleNet-V2 | Float32 | `mobilenet-softmax` |
| ShuffleNet-V2 | W8A8 | `mobilenet-softmax` |
| SqueezeNet-1.1 | Float32 | `mobilenet-softmax` |
| SqueezeNet-1.1 | W8A8 | `mobilenet-softmax` |
| WideResNet50 | Float32 | `mobilenet-softmax` |
| WideResNet50 | W8A8 | `mobilenet-softmax` |
| DLA102x | Float32 | `mobilenet-softmax` |
| DLA102x | W8A8 | `mobilenet-softmax` |
| ResNeXt101 | Float32 | `mobilenet-softmax` |
| ResNeXt101 | W8A8 | `mobilenet-softmax` |
| ViT | Float32 | `mobilenet-softmax` |
| ViT | W8A8 | `mobilenet-softmax` |
| EfficientViT-B2-Cls | Float32 | `mobilenet-softmax` |
| EfficientViT-L2-Cls | Float32 | `mobilenet-softmax` |
| DenseNet121 | Float32 | `mobilenet-softmax` |
| DenseNet121 | W8A8 | `mobilenet-softmax` |
| MobileNet-V3-Large | Float32 | `mobilenet-softmax` |
| MobileNet-V3-Large | W8A8 | `mobilenet-softmax` |
| MobileNet-V3-Small | Float32 | `mobilenet-softmax` |
| EfficientFormer | Float32 | `mobilenet-softmax` |
| NASNet | Float32 | `mobilenet-softmax` |

## Run

`./launch.sh` builds the Docker image, installs dependencies inside the
container, then runs the app. App arguments go after `--`. The CLI supplies
device identity; when launching manually, set:

```bash
export QAI_HUB_APPS_DEVICE_NAME="Arduino VENTUNO Q"
export QAI_HUB_APPS_DEVICE_OS="Ubuntu 24.04"
```

Start with `./launch.sh --test`, then use the following examples.

### Steps to Run

For a fetched app bundle, run its generated launcher on the supported device:

```bash
# Default: USB -> classification -> RTSP/browser preview
./launch.sh

# File -> classification -> MP4
./launch.sh -- --input-type file -i ./classification_sample.mp4 \
  --output file --output-file ./output.mp4

# File -> classification -> RTSP/browser preview
./launch.sh -- --input-type file -i ./classification_sample.mp4 --output rtsp
```

The existing model-ID fetch downloads Float32 for this app. No postprocessing
argument is needed. For example:

```bash
qai-hub-apps fetch image_classification_qimsdk_mobilenet_py \
  --model googlenet --output-dir ~
cd ~/image_classification_qimsdk_mobilenet_py
./launch.sh
./launch.sh --test
```

For a GoogLeNet W8A8 export, supply a directory containing the matching TFLite
model and labels using the existing local-model path:

```bash
qai-hub-apps fetch image_classification_qimsdk_mobilenet_py \
  --model-path /absolute/path/to/googlenet_w8a8_export --output-dir ~/w8a8-demo
cd ~/w8a8-demo/image_classification_qimsdk_mobilenet_py
./launch.sh
./launch.sh --test
```

All families use `mobilenet-softmax` automatically, including existing Float32
and W8A8 exports. Shared CLI precision selection and exhaustive model/precision
CI coverage are unchanged.

For troubleshooting, enable verbose SDK logs:

```bash
./launch.sh -- --log-level debug
```

The default `info` level avoids Debug performance output during normal demos.
This controls IMSDK logging, not independently configured GStreamer/QNN logging.

View RTSP at `rtsp://<device-ip>:8900/live`, or browser preview at
`http://<device-ip>:8080`. USB cameras must support the documented YUY2 path and
be exposed to the container. The launcher handles platform-specific CDI/env
assets; consult the Qualcomm container documentation for device prerequisites.

## Configurable Options

| Option | Default | Description |
|---|---|---|
| `-m`, `--model-base-path` | `./models` | Directory containing classifier.tflite and labels.txt |
| `--input-type` | `file` | file or usb-camera |
| `-i`, `--input-config` | File: ./classification_sample.mp4; USB: detected device | H.264 MP4 or USB V4L2 node |
| `--output` | `file` | file or rtsp |
| `--output-file` | `./output.mp4` | Annotated MP4 path |
| `--rtsp-port` | `8900` | RTSP server port |
| `--rtsp-mount` | `/live` | RTSP mount point |
| `--log-level` | `info` | IMSDK verbosity: error, warning, info, or debug |
| `--log-classifications` | Disabled | Print the native module's emitted labels and confidences |

The launcher/run script defaults to USB input and RTSP output; arguments passed
to the app override these defaults. The generated launcher exposes ports 8080
and 8900. Using a different RTSP port requires matching container port mapping.

## Pipeline Flow

### Text Summary

File input uses filesrc, qtdemux, h264parse, hardware H.264 decode, a decoder
queue, and NV12 normalization. USB input uses v4l2src, YUY2 caps, qtivtransform,
and NV12 caps. A tee splits video from preprocessing/inference/classification.

The AI branch runs qtimlvconverter, TFLite with the QNN HTP external delegate,
and native `mobilenet-softmax` postprocessing. TextFilter carries classification metadata
into qtimetamux. The video branch includes a private NV12 buffer copy before
metadata attachment. qtivoverlay draws the labels; H.264 hardware encoding feeds
either mp4mux/filesink or qtirtspbin. RTSP uses config-interval=1 and mode=sync.

### Mermaid Diagram

```mermaid
flowchart TD
    F[filesrc] --> D[qtdemux] --> P[h264parse] --> DEC[v4l2h264dec] --> QD[queue] --> NV[NV12]
    USB[v4l2src] --> Y[YUY2] --> CONV[qtivtransform] --> NV
    NV --> SPLIT[tee]
    SPLIT --> QV[queue] --> COPY[qtivtransform] --> NV2[NV12] --> MUX[qtimetamux]
    SPLIT --> QA[queue] --> PRE[qtimlvconverter] --> QI[queue] --> INF[qtimltflite NPU] --> QP[queue] --> POST[qtimlpostprocess mobilenet-softmax] --> TEXT[TextFilter] --> MUX
    MUX --> QO[queue] --> OVERLAY[qtivoverlay] --> ENC[v4l2h264enc] --> PARSE[h264parse]
    PARSE --> MP4[mp4mux] --> FILE[filesink]
    PARSE --> RTSP[qtirtspbin]
```

## Tests and shutdown

```bash
./launch.sh --test
```

The test uses `assets/classification_sample_video.mp4`, enables
`--log-classifications`, and checks the captured prediction lines for computer/display
(`monitor`, `screen`, or `desktop.computer`), mouse (`mouse`), and cup/mug
(`cup` or `coffee.mug`) labels somewhere in the video. It also rejects missing/empty
output and checks MP4 readability with gst-discoverer-1.0. Logging is disabled
for normal runs and does not change native result count or thresholds.

`test.sh` forwards any extra arguments to `main.py`. All model families use
`mobilenet-softmax` automatically; no module flag is needed. The label and MP4
assertions above are unchanged.

Set QAI_HUB_APPS_TEST_VIDEO only for an input containing the same expected objects;
the fixture's label assertions still apply. Visual review remains complementary
to this label-presence check.

Ctrl+C requests graceful stop/EOS. The app waits for output finalization and
propagates worker errors. A hung plugin can delay shutdown; SIGKILL or power loss
cannot guarantee a playable file. A finite file RTSP source stops at natural EOS;
USB capture continues until stopped. Only one output is selected per run.
