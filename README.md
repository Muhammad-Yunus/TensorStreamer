<div align="center">

# TensorStreamer

**Node-Based Visual IDE for NVIDIA CUDA, TensorRT, and DeepStream Pipelines**

[![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19-0078D4?style=flat-square&logo=react&logoColor=white)](https://react.dev/)
[![Express](https://img.shields.io/badge/Express-4.21-1E293B?style=flat-square&logo=express&logoColor=white)](https://expressjs.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Drizzle%20ORM-336791?style=flat-square&logo=postgresql&logoColor=white)](https://orm.drizzle.team/)
[![RustFS S3](https://img.shields.io/badge/RustFS-S3%20Object%20Storage-B7410E?style=flat-square&logo=rust&logoColor=white)](https://rustfs.com/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA-CUDA%2012%20%7C%20TensorRT%2010%20%7C%20DeepStream-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![Nsight Systems](https://img.shields.io/badge/Profiler-Nsight%20nsys-107C41?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/nsight-systems)

</div>

---

**TensorStreamer** is a full-stack GPU engineering IDE built to design, validate, inspect, compile, execute, and profile real-time computer vision and inference pipelines. It pairs a Fluent UI Light React Flow canvas (with live per-node debug previews) and Netron-style DAG model inspector with a Node/Express control plane, PostgreSQL + **RustFS** S3 object storage, and an internal Python GPU worker (`NVML`, `CuPy`/`NVRTC`, `TensorRT 10.x`/`trtexec`, `ONNXRuntime GPU`, `DeepStream`/`FFmpeg`/`MediaMTX`, `PyTorch`, and `Nsight Systems`).

---

## Screenshots

### Main Workspace — Live RTSP + TensorRT Detection + NvOSD Pipeline
Compose, validate, and execute multi-stage NVIDIA CUDA, TensorRT, and DeepStream DAGs on a Fluent UI Light engineering grid-line canvas (`#F8FAFC` / `#E2E8F0`) with **42 typed nodes**, live per-node GPU debug previews & bounding-box overlays, strict port-type interconnect validation (`NVMM Stream`, `CUDA Memory`, `Tensor NCHW`, `JSON Metadata`), per-node parameter drawers, and a real **Nsight Systems (`nsys`)** GPU timeline dock.

![TensorStreamer Main Canvas — Live RTSP TensorRT Detection and NvOSD Overlay](./docs/00_hero_live_rtsp_yolo_nvosd.png)

### Feature & Pipeline Preset Gallery

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/01_preset_video_transcode_nvosd.png" alt="01 Video Transcode and NvOSD Passthrough" width="100%" />
      <br />
      <strong>01 · Video Transcode &amp; NvOSD Passthrough</strong>
    </td>
    <td width="50%" align="center">
      <img src="./docs/02_preset_rtsp_json_detections.png" alt="02 Live RTSP Stream to JSON Detections" width="100%" />
      <br />
      <strong>02 · Live RTSP Stream to JSON Detections</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/03_preset_cuda_color_bilateral.png" alt="03 CUDA Color Convert and Bilateral Filter" width="100%" />
      <br />
      <strong>03 · CUDA Color Convert &amp; Bilateral Filter</strong>
    </td>
    <td width="50%" align="center">
      <img src="./docs/04_preset_tensorrt_fp16_nms.png" alt="04 TensorRT FP16 Object Detection and NMS with Node Inspector" width="100%" />
      <br />
      <strong>04 · TensorRT FP16 Object Detection + NMS (Node Inspector)</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/05_preset_zerocopy_v4l2_cuda_bridge.png" alt="05 Zero-Copy V4L2 and Custom CUDA Kernel Bridge" width="100%" />
      <br />
      <strong>05 · Zero-Copy V4L2 + Custom CUDA Kernel Bridge</strong>
    </td>
    <td width="50%" align="center">
      <img src="./docs/06_preset_int8_entropy_calibration.png" alt="06 INT8 Entropy Calibration and Quantized Inference" width="100%" />
      <br />
      <strong>06 · INT8 Entropy Calibration &amp; Quantized Inference</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/07_preset_smart_city_tracking_roi.png" alt="07 Smart City Tracking and ROI Line-Crossing" width="100%" />
      <br />
      <strong>07 · Smart City Tracking &amp; ROI Line-Crossing</strong>
    </td>
    <td width="50%" align="center">
      <img src="./docs/08_preset_optical_flow_canny.png" alt="08 Optical Flow NVOF and Canny Dual-Branch CUDA" width="100%" />
      <br />
      <strong>08 · Optical Flow (NVOF) + Canny Dual-Branch CUDA</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/00_hero_cascaded_pgie_sgie_reid.png" alt="09 Cascaded PGIE + SGIE + TensorRT ReID Pipeline" width="100%" />
      <br />
      <strong>09 · Cascaded PGIE + SGIE + TensorRT ReID</strong>
    </td>
    <td width="50%" align="center">
      <img src="./docs/09_preset_autonomous_perception_ensemble.png" alt="10 Autonomous Perception Multi-Stream Ensemble" width="100%" />
      <br />
      <strong>10 · Autonomous Perception Multi-Stream Ensemble</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/10_model_inspector_netron_trt.png" alt="Netron-Style ONNX and PyTorch Model Inspector and TensorRT Converter" width="100%" />
      <br />
      <strong>Netron-Style Model Inspector &amp; TensorRT Converter</strong>
    </td>
    <td width="50%" align="center">
      <img src="./docs/11_resource_monitor_nsight_telemetry.png" alt="Resource Monitoring Nsight Timeline and Host Capability Matrix" width="100%" />
      <br />
      <strong>Resource Monitoring, Nsight Systems Timeline &amp; Host Runtime Capabilities</strong>
    </td>
  </tr>
</table>

---

## Key Capabilities

- **Mandatory Account Auth & Workspace Isolation:** PBKDF2-HMAC-SHA256 user registration & session authentication guarding all control-plane endpoints and WebSocket streams.
- **42 Typed Pipeline Nodes:**
  - **Sources (`7`):** RTSP Stream, V4L2 Camera, Video File (NVDEC/OpenCV), GStreamer AppSrc, CUDA H2D Upload, CUDA IPC Shared Memory, Tensor Calibration Batch.
  - **DeepStream (`11`):** `NvStreamMux`, `NvDsVideoConvert`, CUDA-to-NVMM Surface Bridge, `nvinfer` (PGIE), Secondary Classifier (SGIE), `NvTracker` (`ByteTrack`/IoU), `NvDsAnalytics` (ROI & Line Crossing), `NvMultiStreamTiler`, `NvOSD`, `NvDsMeta` JSON Extractor, Metadata JSON Aggregator.
  - **CUDA Kernels (`11`):** NV12->RGB Color Convert, Bilateral Spatial Filter, Canny/Sobel Edge, Perspective Warp/Dewarp, Hardware Optical Flow (`NVOF`), ROI Crop & Batch Split, Bilinear Resize & Tensor Pack, FP32<->FP16 Cast, Warp Softmax/Argmax, Inline `.cu` Kernel (`nvcc`/`NVRTC`), Tensor Unpack/D2H.
  - **TensorRT (`7`):** `execute_async_v3` Engine Inference, Multi-Stream Ensemble, `IInt8EntropyCalibrator2`, `EfficientNMS`, Pose/Segmentation Decoder, ReID Feature Embedding, Metric Depth Postproc.
  - **Sinks & Outputs (`6`):** `NvENC` H.264/H.265 Writer, RTSP/WebRTC Egress, JSON/Kafka Sink, REST Webhook Dispatcher, CUDA D2H Host Sink, `.npy` Tensor Checkpoint Sink.
- **Topological GPU DAG Execution (`worker/pipeline_runner.py` & `worker/cuda_ops.py`):** Executes all 42 node types end-to-end on GPU via header-free CuPy NVRTC CUDA kernels (`tv_*`), TensorRT 10.x `execute_async_v3` (with dynamic batch/shape binding), ONNXRuntime `CUDAExecutionProvider` (`.onnx`), and OpenCV/FFmpeg/Pillow fallbacks.
- **Live Per-Node Debug Previews (`Node Previews`):** Optional debug snapshot streamer showing live frame outputs, NVOF flow heatmaps, Canny edges, NvOSD bounding boxes, tensor shapes, and live JSON payloads directly on each node card and inside the inspector drawer.
- **Real RTSP Egress, MP4 Recording & HTTP MJPEG Stream:** Publishes outbound RTSP streams (`GstRtspServer` / `MediaMTX` + FFmpeg), encodes `.mp4` recordings via `NvENC`/FFmpeg, and exposes an authenticated HTTP MJPEG preview endpoint (`/api/workspaces/:id/stream.mjpeg`) for cloud/tunnel environments.
- **Netron-Style Model Inspector & TensorRT 10.x Builder:** Binary ONNX & PyTorch `.pt`/`.pth` DAG parser, Dagre hierarchical visualizer, and live `FP16`/`INT8`/`FP32` TensorRT engine compiler (`trtexec` or TensorRT 10.x Python Builder API with dynamic optimization profiles).
- **Real Nsight Systems (`nsys`) Hardware Profiling:** Generates per-node multi-stream CUDA/TensorRT/ONNX workloads, captures real `CUPTI_ACTIVITY_KIND_KERNEL`, `MEMCPY`, and `NVTX_EVENTS` via `nsys profile --export=sqlite` with live progress tracking, swimlane inspection, and `.nsys-rep` downloads.
- **RustFS S3-Compatible Artifact Storage:** Automatic object-storage upload/sync and built-in bucket explorer (`server/rustfs.ts`) for `.onnx`/`.pt` models, `.engine` builds, `.nsys-rep` profiling traces, and workspace snapshots.
- **10 Progressive Starter Presets (`Simple` -> `Intermediate` -> `Advanced`) & Strict Graph Validator:** Pre-validated zero-error graphs with real-time port-type enforcement (`video_stream`, `cuda_memory`, `tensor`, `metadata_json`) and cycle detection via Kahn's topological sort.

---

## Project Structure

```text
tensorstreamer/
├── deploy/
│   └── TensorStreamer_Colab_Runner.ipynb   # Google Colab GPU setup & tunnel runner
├── docs/                                 # README screenshots & gallery assets (13 PNGs)
│   ├── 00_hero_live_rtsp_yolo_nvosd.png
│   ├── 00_hero_cascaded_pgie_sgie_reid.png
│   ├── 01_preset_video_transcode_nvosd.png
│   ├── ...
│   └── 11_resource_monitor_nsight_telemetry.png
├── data/
│   ├── models/                           # Uploaded/local .onnx, .pt, and compiled .engine files
│   ├── profiles/                         # Captured Nsight Systems (.nsys-rep / .sqlite) traces
│   └── recordings/                       # Recorded NvENC / FFmpeg .mp4 pipeline outputs
├── server/
│   ├── auth.ts                           # PBKDF2 password hashing & Bearer token auth
│   ├── onnxParser.ts                     # Zero-dependency binary ONNX protobuf DAG parser
│   ├── ptParser.ts                       # PyTorch (.pt/.pth) ZIP/pickle structure parser
│   ├── rustfs.ts                         # S3-compatible RustFS client for models/engines/traces
│   ├── store.ts                          # PostgreSQL (Drizzle) + memory-fallback persistence
│   └── workerManager.ts                  # Internal NDJSON stdin/stdout IPC to Python worker
├── src/
│   ├── components/
│   │   ├── AuthScreen.tsx                # Login & registration gate (min 8-char password)
│   │   ├── ModelInspectorView.tsx        # Netron-style Dagre DAG viewer & TRT converter
│   │   ├── NodeEditorView.tsx            # React Flow canvas, live Node Previews & .cu editor
│   │   ├── NodeLibraryCatalog.tsx        # 42 typed CUDA/TRT/DeepStream nodes + icons
│   │   ├── StudioShell.tsx               # Persistent 52px header, 48px rail & Ctrl+K search
│   │   ├── TelemetryMonitorView.tsx      # NVML KPIs, Nsight swimlanes & RustFS explorer
│   │   └── WorkspacesView.tsx            # Workspace hub, JSON import/export & 10 presets modal
│   ├── db/
│   │   ├── drizzle.config.ts             # Drizzle Kit schema migration config
│   │   ├── index.ts                      # PostgreSQL pg.Pool initialization
│   │   └── schema.ts                     # tensorstreamer schema tables
│   ├── hooks/
│   │   └── useStudioSocket.ts            # Authenticated WebSocket telemetry & log subscriber
│   ├── types/
│   │   └── studio.ts                     # Shared full-stack TypeScript domain contracts
│   ├── utils/
│   │   ├── cudaTemplates.ts              # Per-node CUDA C++ (.cu) NVRTC kernel templates
│   │   ├── graphValidation.ts            # Port type compatibility & topological DAG validator
│   │   ├── netronLayout.ts               # @dagrejs/dagre hierarchical Netron graph layout
│   │   └── presetCatalog.ts              # 10 progressive starter pipeline presets
│   ├── App.tsx                           # Authenticated client router & state orchestration
│   ├── index.css                         # Fluent UI Light & Azure Studio design tokens
│   └── main.tsx
├── worker/
│   ├── cuda_ops.py                       # NVRTC CUDA kernel registry & GPU image/tensor ops
│   ├── gpu_worker.py                     # Internal Python GPU runtime (NVML, TRT 10, nsys, RTSP)
│   ├── pipeline_runner.py                # Topological DAG pipeline runner for all 42 nodes
│   └── requirements.txt                  # Python CUDA/TensorRT/ONNXRuntime/NVML dependencies
├── server.ts                             # Unified Express + Vite/static + WS + IPC server
├── package.json
├── tsconfig.json
├── vite.config.ts
└── .env.example
```

---

## System Architecture

```mermaid
flowchart LR
    UI["React 19 SPA<br/>React Flow · Live Node Previews<br/>Dagre Netron · WS Client"]
    API["Express Control Plane (server.ts)<br/>REST API · Bearer Auth · MJPEG<br/>WebSocket /ws/client"]
    DB[("PostgreSQL<br/>Drizzle ORM<br/>(tensorstreamer schema)")]
    S3[("RustFS (S3 API)<br/>Models · .engine · .nsys-rep")]
    PY["Internal Python GPU Worker<br/>gpu_worker.py · pipeline_runner.py · cuda_ops.py<br/>(stdin/stdout NDJSON IPC)"]
    HW["NVIDIA & Media Runtime Stack<br/>NVML · NVRTC/nvcc · TensorRT 10 · ORT GPU<br/>DeepStream / FFmpeg / MediaMTX · nsys"]

    UI <-->|"HTTP + WS (Authenticated)"| API
    API <-->|"pg Pool / Drizzle"| DB
    API <-->|"AWS SDK S3"| S3
    API <-->|"Internal Child Process IPC"| PY
    PY <-->|"Native C++/Python Bindings & CLI"| HW
```

1. **Frontend Client (`src/`):** Serves a unified Fluent UI Light workspace shell on port `3000`, streaming live telemetry, Nsight trace lanes, TensorRT build progress, per-node live debug previews, and worker logs over an authenticated WebSocket (`/ws/client`).
2. **Control Plane (`server.ts` & `server/`):** Express server hosting REST APIs (`/api/auth/*`, `/api/workspaces/*`, `/api/models/*`, `/api/cuda/compile`, `/api/telemetry/*`, `/api/storage/*`), binary ONNX/PyTorch model parsing, graph validation, RustFS S3 synchronization, and Vite middleware in dev (or `dist/` static serving in production).
3. **Database & Object Storage (`src/db/` & `server/rustfs.ts`):** PostgreSQL persistence via Drizzle ORM (`users`, `workers`, `workspaces`, `models`, `profiling_runs`, `system_logs`) with automatic in-memory fallback when `DB_HOST` is unconfigured, paired with **RustFS** S3-compatible storage for persistent binary artifacts.
4. **Internal Python GPU Worker (`worker/`):** Spawned directly by the Node process over local `stdin`/`stdout` NDJSON IPC—no remote HTTP worker hops—running `pipeline_runner.py` and `cuda_ops.py` for topological 42-node execution, TensorRT 10.x / ONNXRuntime GPU inference, MediaMTX/GstRtspServer RTSP egress, and real `nsys` hardware profiling.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, TypeScript 7, Tailwind CSS v4, `@xyflow/react` v13, `@dagrejs/dagre`, `lucide-react` |
| **Backend & IPC** | Node.js 22, Express 4, `ws` WebSockets, `@aws-sdk/client-s3` (RustFS), `tsx`, NDJSON Child-Process IPC |
| **Database & Storage** | PostgreSQL (`pg`), Drizzle ORM & Drizzle Kit, **RustFS** (S3-compatible object storage) |
| **GPU / AI Worker** | Python 3, `pynvml`, `cuda-python` / `cupy-cuda12x`, `nvcc` / `NVRTC`, `tensorrt>=10` / `trtexec`, `onnxruntime-gpu`, `DeepStream` / `GStreamer`, `FFmpeg` / `MediaMTX`, `torch`, `nsys` |
| **Tooling** | Vite 8, TypeScript (`tsc --noEmit`), ESBuild |

---

## How to Build & Run Locally

### 1. Prerequisites
- **Node.js** `>= 20.x` and **npm**
- **Python** `>= 3.10`
- **PostgreSQL** `>= 15` (optional for local UI preview; required for persistent storage)
- *(Optional)* **RustFS** S3-compatible object storage for persistent `.onnx`/`.pt`, `.engine`, `.nsys-rep`, and workspace snapshot artifacts
- *(Optional for live GPU execution)* NVIDIA Driver + CUDA Toolkit (`nvcc`), TensorRT 10.x (`tensorrt` / `trtexec`), `ffmpeg` (and `mediamtx` or `GstRtspServer-1.0` for RTSP egress), DeepStream SDK, and Nsight Systems (`nsys`).

### 2. Configure Environment
```bash
cp .env.example .env
```
Edit `.env` with your PostgreSQL credentials (`DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`), optional RustFS S3 storage credentials (`RUSTFS_BUCKET`, `RUSTFS_REGION`, `RUSTFS_ENDPOINT`, `RUSTFS_ACCESS_KEY`, `RUSTFS_SECRET_KEY`), and `PORT=3000`.

### 3. Install Dependencies
```bash
# Node.js / Frontend / Express dependencies
npm install

# Python worker dependencies (on GPU / Linux host)
pip install -r worker/requirements.txt
```

### 4. Push Database Schema
```bash
npm run db:push
```

### 5. Run in Development or Production Build
```bash
# Development (Express + Vite HMR-disabled middleware on port 3000)
npm run dev

# Type-check & Production Frontend Build
npm run lint
npm run build

# Start Production Server
npm start
```
Open `http://localhost:3000`, register an account (password minimum 8 characters), and choose **Starter Presets (10)** or upload a `.onnx`/`.pt` model.

---

## How to Deploy

### Option A: Self-Hosted GPU Server / Workstation / VM (Docker-ready Linux + NVIDIA)
1. Provision Ubuntu 22.04/24.04 with NVIDIA Container Toolkit or native CUDA 12.x, TensorRT 10.x, FFmpeg/MediaMTX (or DeepStream), Nsight Systems, Node.js 22, Python 3.10+, and PostgreSQL (plus optional RustFS S3 storage).
2. Clone the repository and configure `.env` with production PostgreSQL and RustFS settings (`DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`, `RUSTFS_*`, `PORT=3000`).
3. Run:
   ```bash
   npm ci
   pip install -r worker/requirements.txt
   npm run db:push
   npm run build
   npm start
   ```
4. Place behind a reverse proxy (Nginx / Caddy / Cloud Run) with WebSocket upgrade forwarding enabled for `/ws/client`. Expose TCP port `8554` if external RTSP clients will connect directly to `RTSP / WebRTC Egress Sink`.

### Option B: Google Colab GPU Runtime (`T4` / `L4` / `A100`)
Use the included notebook **`deploy/TensorStreamer_Colab_Runner.ipynb`**:
1. Open `deploy/TensorStreamer_Colab_Runner.ipynb` in Google Colab and attach a GPU runtime (`T4`, `L4`, or `A100`).
2. Run the setup cells to install PostgreSQL, Node.js, Python CUDA/TensorRT 10.x/ONNXRuntime dependencies, build the app, and launch TensorStreamer on port `3000` with live internal GPU worker telemetry, **Node Previews**, and authenticated HTTP MJPEG preview (`/api/workspaces/:id/stream.mjpeg`) over the notebook's HTTP tunnel (since standard free HTTP tunnels only forward port `3000` rather than raw RTSP TCP port `8554`).
