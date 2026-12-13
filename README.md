<div align="center">

# TensorStreamer

**Node-Based Visual IDE for NVIDIA CUDA, TensorRT, and DeepStream Pipelines**

[![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19-0078D4?style=flat-square&logo=react&logoColor=white)](https://react.dev/)
[![Express](https://img.shields.io/badge/Express-4.21-1E293B?style=flat-square&logo=express&logoColor=white)](https://expressjs.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Drizzle%20ORM-336791?style=flat-square&logo=postgresql&logoColor=white)](https://orm.drizzle.team/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA-CUDA%2012%20%7C%20TensorRT%20%7C%20DeepStream-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![Nsight Systems](https://img.shields.io/badge/Profiler-Nsight%20nsys-107C41?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/nsight-systems)

</div>

---

**TensorStreamer** is a full-stack GPU engineering IDE built to design, validate, inspect, compile, and profile real-time computer vision and inference pipelines. It pairs a Fluent UI Light React Flow canvas (engineering grid-line backdrop) and Netron-style dot-grid DAG model inspector with an internal Node/Express control plane and an in-process Python GPU worker (`NVML`, `nvcc`/`NVRTC`, `TensorRT`/`trtexec`, `DeepStream`, `PyTorch`, and `Nsight Systems`).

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
  - **Sources (`7`):** RTSP Stream, V4L2 Camera, Video File (NVDEC), GStreamer AppSrc, CUDA H2D Upload, CUDA IPC Shared Memory, Tensor Calibration Batch.
  - **DeepStream (`11`):** `NvStreamMux`, `NvDsVideoConvert`, CUDA-to-NVMM Surface Bridge, `nvinfer` (PGIE), Secondary Classifier (SGIE), `NvTracker` (`ByteTrack`/`NvDCF`), `NvDsAnalytics` (ROI & Line Crossing), `NvMultiStreamTiler`, `NvOSD`, `NvDsMeta` JSON Extractor, Metadata JSON Aggregator.
  - **CUDA Kernels (`11`):** NV12->RGB Color Convert, Bilateral Spatial Filter, Canny/Sobel Edge, Perspective Warp/Dewarp, Hardware Optical Flow (`NVOF`), ROI Crop & Batch Split, Bilinear Resize & Tensor Pack, FP32<->FP16 Cast, Warp Softmax/Argmax, Inline `.cu` Kernel (`nvcc`/`NVRTC`), Tensor Unpack/D2H.
  - **TensorRT (`7`):** `execute_async_v3` Engine Inference, Multi-Stream Ensemble, `IInt8EntropyCalibrator2`, `EfficientNMS`, Pose/Segmentation Decoder, ReID Feature Embedding, Metric Depth Postproc.
  - **Sinks & Outputs (`6`):** `NvENC` H.264/H.265 Writer, RTSP/WebRTC Egress, JSON/Kafka Sink, REST Webhook Dispatcher, CUDA D2H Host Sink, `.npy` Tensor Checkpoint Sink.
- **10 Progressive Starter Presets (`Simple` -> `Intermediate` -> `Advanced`):** Pre-validated zero-error execution graphs ready to launch directly onto the canvas.
- **Strict Graph Interconnect Validator:** Real-time edge compatibility enforcement (`video_stream` vs `cuda_memory` vs `tensor` vs `metadata_json`), cycle detection via Kahn's topological sort, and required-input verification.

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
│   └── profiles/                         # Captured Nsight Systems (.nsys-rep) traces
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
│   │   ├── NodeEditorView.tsx            # React Flow execution canvas & CUDA .cu modal
│   │   ├── NodeLibraryCatalog.tsx        # 42 typed CUDA/TRT/DeepStream nodes + icons
│   │   ├── StudioShell.tsx               # Persistent 52px header, 48px rail & Ctrl+K search
│   │   ├── TelemetryMonitorView.tsx      # NVML KPIs, Nsight swimlanes & capability matrix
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
│   │   ├── graphValidation.ts            # Port type compatibility & topological DAG validator
│   │   ├── netronLayout.ts               # @dagrejs/dagre hierarchical Netron graph layout
│   │   └── presetCatalog.ts              # 10 progressive starter pipeline presets
│   ├── App.tsx                           # Authenticated client router & state orchestration
│   ├── index.css                         # Fluent UI Light & Azure Studio design tokens
│   └── main.tsx
├── worker/
│   ├── gpu_worker.py                     # Internal Python GPU runtime (NVML, CUDA, TRT, nsys)
│   └── requirements.txt                  # Python CUDA/TensorRT/ONNX/NVML dependencies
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
    UI["React 19 SPA<br/>React Flow · Dagre Netron · WS Client"]
    API["Express Control Plane (server.ts)<br/>REST API · Bearer Auth · WebSocket /ws/client"]
    DB[("PostgreSQL<br/>Drizzle ORM<br/>(tensorstreamer schema)")]
    PY["Internal Python GPU Worker<br/>worker/gpu_worker.py<br/>(stdin/stdout NDJSON IPC)"]
    HW["NVIDIA Runtime Stack<br/>NVML · nvcc/NVRTC · TensorRT/trtexec<br/>DeepStream/GStreamer · PyTorch · nsys"]

    UI <-->|"HTTP + WS (Authenticated)"| API
    API <-->|"pg Pool / Drizzle"| DB
    API <-->|"Internal Child Process IPC"| PY
    PY <-->|"Native C++/Python Bindings & CLI"| HW
```

1. **Frontend Client (`src/`):** Serves a unified Fluent UI Light workspace shell on port `3000`, streaming live telemetry, Nsight trace lanes, TensorRT build progress, and worker logs over an authenticated WebSocket (`/ws/client`).
2. **Control Plane (`server.ts` & `server/`):** Express server hosting REST APIs (`/api/auth/*`, `/api/workspaces/*`, `/api/models/*`, `/api/cuda/compile`, `/api/telemetry/*`), binary ONNX/PyTorch model parsing, graph validation, and Vite middleware in dev (or `dist/` static serving in production).
3. **Database Layer (`src/db/`):** PostgreSQL persistence via Drizzle ORM (`users`, `workers`, `workspaces`, `models`, `profiling_runs`, `system_logs`) with automatic in-memory fallback when `DB_HOST` is unconfigured.
4. **Internal Python GPU Worker (`worker/gpu_worker.py`):** Spawned directly by the Node process over local `stdin`/`stdout` NDJSON IPC—no remote HTTP worker hops—probing real host GPU capabilities and executing CUDA compilation, TensorRT engine builds, DeepStream pipelines, and `nsys` captures.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, TypeScript 7, Tailwind CSS v4, `@xyflow/react` v13, `@dagrejs/dagre`, `lucide-react` |
| **Backend & IPC** | Node.js 22, Express 4, `ws` WebSockets, `@aws-sdk/client-s3` (RustFS), `tsx`, NDJSON Child-Process IPC |
| **Database & Storage** | PostgreSQL (`pg`), Drizzle ORM & Drizzle Kit, RustFS (S3-compatible object storage) |
| **GPU / AI Worker** | Python 3, `pynvml`, `cuda-python` / `cupy`, `nvcc` / `NVRTC`, `tensorrt` / `trtexec`, `DeepStream` / `GStreamer`, `onnx`, `torch`, `nsys` |
| **Tooling** | Vite 8, TypeScript (`tsc --noEmit`), ESBuild |

---

## How to Build & Run Locally

### 1. Prerequisites
- **Node.js** `>= 20.x` and **npm**
- **Python** `>= 3.10`
- **PostgreSQL** `>= 15` (optional for local UI preview; required for persistent storage)
- *(Optional)* **RustFS** S3-compatible object storage for persistent `.onnx`/`.pt`, `.engine`, `.nsys-rep`, and workspace snapshot artifacts
- *(Optional for live GPU execution)* NVIDIA Driver + CUDA Toolkit (`nvcc`), TensorRT (`trtexec`), DeepStream SDK (`gst-inspect-1.0`), and Nsight Systems (`nsys`).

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
1. Provision Ubuntu 22.04/24.04 with NVIDIA Container Toolkit or native CUDA 12.x, TensorRT 10.x, DeepStream, Nsight Systems, Node.js 22, Python 3.10+, and PostgreSQL.
2. Clone the repository and configure `.env` with production PostgreSQL settings (`DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`, `PORT=3000`).
3. Run:
   ```bash
   npm ci
   pip install -r worker/requirements.txt
   npm run db:push
   npm run build
   NODE_ENV=production npm start
   ```
4. Place behind a reverse proxy (Nginx / Caddy / Cloud Run) with WebSocket upgrade forwarding enabled for `/ws/client`.

### Option B: Google Colab GPU Runtime (`T4` / `L4` / `A100`)
Use the included notebook **`deploy/TensorStreamer_Colab_Runner.ipynb`**:
1. Open `deploy/TensorStreamer_Colab_Runner.ipynb` in Google Colab and attach a GPU runtime (`T4`, `L4`, or `A100`).
2. Run the setup cells to install PostgreSQL, Node.js, Python CUDA/TensorRT dependencies, build the app, and launch TensorStreamer on port `3000` with live internal GPU worker telemetry.
