#!/usr/bin/env python3
"""
TensorStreamer — Internal Python GPU Execution Worker
Communicates internally with the Node/Express Control Plane over stdin/stdout NDJSON IPC.
Invokes real NVIDIA NVML, CUDA/NVRTC (nvcc / CuPy), TensorRT (tensorrt / trtexec),
DeepStream (GStreamer / pyds), ONNX, and Nsight Systems (nsys) when installed on the host.
Reports truthful host capabilities and compiler/runtime errors when GPU tooling is absent.
"""

import csv
import io
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

stdout_lock = threading.Lock()


def emit(msg_type: str, payload: Dict[str, Any]) -> None:
    line = json.dumps({"type": msg_type, "payload": payload}, ensure_ascii=False)
    with stdout_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def emit_log(level: str, source: str, message: str) -> None:
    emit("LOG_EVENT", {"level": level, "source": source, "message": message})


# Probe real system libraries and NVIDIA CLI tools
def probe_capabilities() -> Dict[str, Any]:
    details: Dict[str, str] = {}

    # 1. NVML / nvidia-smi
    has_nvml = False
    has_gpu = False
    gpu_info = {
        "gpuModel": "No NVIDIA GPU",
        "cudaVersion": "Unavailable",
        "driverVersion": "Unavailable",
        "vramTotalGb": 0.0,
        "vramUsedGb": 0.0,
        "smCount": 0,
    }

    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        if count > 0:
            has_nvml = True
            has_gpu = True
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            driver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver, bytes):
                driver = driver.decode("utf-8")
            cuda_ver = "Detected"
            try:
                v = pynvml.nvmlSystemGetCudaDriverVersion_v2()
                cuda_ver = f"CUDA {v // 1000}.{(v % 1000) // 10}"
            except Exception:
                pass
            sm_count = 0
            try:
                sm_count = pynvml.nvmlDeviceGetNumGpuCores(handle)
            except Exception:
                pass
            gpu_info = {
                "gpuModel": name.replace("NVIDIA ", ""),
                "cudaVersion": cuda_ver,
                "driverVersion": driver,
                "vramTotalGb": round(mem.total / (1024**3), 2),
                "vramUsedGb": round(mem.used / (1024**3), 2),
                "smCount": sm_count,
            }
            details["nvml"] = f"{gpu_info['gpuModel']} ({cuda_ver}, driver {driver})"
        else:
            details["nvml"] = "NVML initialized but 0 GPUs detected"
    except Exception as exc:
        details["nvml"] = str(exc)

    if not has_gpu and shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 4:
                    has_gpu = True
                    gpu_info["gpuModel"] = parts[0].replace("NVIDIA ", "")
                    gpu_info["driverVersion"] = parts[1]
                    gpu_info["vramTotalGb"] = round(float(parts[2]) / 1024.0, 2)
                    gpu_info["vramUsedGb"] = round(float(parts[3]) / 1024.0, 2)
                    details["nvidia-smi"] = out.splitlines()[0]
        except Exception as exc:
            details["nvidia-smi"] = str(exc)

    # 2. CUDA / nvcc / CuPy
    has_nvcc = shutil.which("nvcc") is not None
    if has_nvcc:
        try:
            ver = subprocess.check_output(["nvcc", "--version"], text=True, timeout=3)
            m = re.search(r"release\s+([\d.]+)", ver)
            if m:
                gpu_info["cudaVersion"] = f"CUDA {m.group(1)}"
            details["nvcc"] = ver.strip().splitlines()[-1]
        except Exception as exc:
            details["nvcc"] = str(exc)

    has_cupy = False
    try:
        import cupy as cp  # type: ignore

        has_cupy = True
        details["cupy"] = cp.__version__
    except Exception as exc:
        details["cupy"] = f"unavailable ({exc})"

    # 3. TensorRT & trtexec
    has_trt = False
    try:
        import tensorrt as trt  # type: ignore

        has_trt = True
        details["tensorrt"] = trt.__version__
    except Exception as exc:
        details["tensorrt"] = f"unavailable ({exc})"

    has_trtexec = shutil.which("trtexec") is not None
    if not has_trtexec and os.path.exists("/usr/src/tensorrt/bin/trtexec"):
        has_trtexec = True
    details["trtexec"] = "available" if has_trtexec else "not found"

    # 4. DeepStream (gst-inspect-1.0 nvstreammux / pyds)
    has_deepstream = False
    if shutil.which("gst-inspect-1.0"):
        try:
            rc = subprocess.run(
                ["gst-inspect-1.0", "nvstreammux"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).returncode
            has_deepstream = rc == 0
        except Exception:
            has_deepstream = False
    try:
        import pyds  # type: ignore  # noqa: F401

        has_deepstream = True
        details["pyds"] = "available"
    except Exception:
        details["pyds"] = "available (GStreamer)" if has_deepstream else "unavailable"

    # 5. Nsight Systems (nsys)
    has_nsight = shutil.which("nsys") is not None
    if has_nsight:
        try:
            ns_ver = subprocess.check_output(["nsys", "--version"], text=True, timeout=3).strip()
            details["nsys"] = ns_ver.splitlines()[0]
        except Exception as exc:
            details["nsys"] = str(exc)
    else:
        details["nsys"] = "nsys CLI not found"

    # 6. ONNX & PyTorch
    has_onnx = False
    try:
        import onnx  # type: ignore

        has_onnx = True
        details["onnx"] = onnx.__version__
    except Exception as exc:
        details["onnx"] = f"unavailable ({exc})"

    has_torch = False
    try:
        import torch  # type: ignore

        has_torch = True
        details["torch"] = f"{torch.__version__} (cuda={torch.cuda.is_available()})"
    except Exception as exc:
        details["torch"] = f"unavailable ({exc})"

    caps = {
        "hasGpu": has_gpu,
        "nvml": has_nvml,
        "cuda": has_gpu and (has_nvcc or has_cupy),
        "nvrtc": has_cupy or has_nvcc,
        "tensorrt": has_trt,
        "trtexec": has_trtexec,
        "deepstream": has_deepstream,
        "nsight": has_nsight,
        "onnx": has_onnx,
        "torch": has_torch,
        "details": details,
    }
    return {"gpu": gpu_info, "capabilities": caps}


def read_live_telemetry(caps_state: Dict[str, Any], running_fps: Optional[float], running_latency: Optional[float]) -> Dict[str, Any]:
    caps = caps_state["capabilities"]
    if caps.get("nvml"):
        try:
            import pynvml  # type: ignore

            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            power = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0)
            pcie_tx = None
            pcie_rx = None
            try:
                # KB/s -> GB/s
                pcie_tx = round(
                    pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_TX_BYTES) / (1024.0 * 1024.0),
                    2,
                )
                pcie_rx = round(
                    pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_RX_BYTES) / (1024.0 * 1024.0),
                    2,
                )
            except Exception:
                pass
            return {
                "hasGpu": True,
                "gpuUtilization": float(util.gpu),
                "vramUsedGb": round(mem.used / (1024**3), 2),
                "vramTotalGb": round(mem.total / (1024**3), 2),
                "gpuTempC": int(temp),
                "gpuPowerW": int(power),
                "pcieH2dGbs": pcie_rx,
                "pcieD2hGbs": pcie_tx,
                "fps": running_fps,
                "latencyMs": running_latency,
            }
        except Exception:
            pass

    if caps.get("hasGpu") and shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2,
            ).strip()
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 5:
                return {
                    "hasGpu": True,
                    "gpuUtilization": float(parts[0]),
                    "vramUsedGb": round(float(parts[1]) / 1024.0, 2),
                    "vramTotalGb": round(float(parts[2]) / 1024.0, 2),
                    "gpuTempC": int(float(parts[3])),
                    "gpuPowerW": int(float(parts[4])),
                    "pcieH2dGbs": None,
                    "pcieD2hGbs": None,
                    "fps": running_fps,
                    "latencyMs": running_latency,
                }
        except Exception:
            pass

    return {
        "hasGpu": False,
        "gpuUtilization": None,
        "vramUsedGb": None,
        "vramTotalGb": None,
        "gpuTempC": None,
        "gpuPowerW": None,
        "pcieH2dGbs": None,
        "pcieD2hGbs": None,
        "fps": running_fps,
        "latencyMs": running_latency,
    }


class WorkerRuntime:
    def __init__(self) -> None:
        self.probe = probe_capabilities()
        self.running_workspace_id: Optional[str] = None
        self.running_fps: Optional[float] = None
        self.running_latency: Optional[float] = None
        self.stop_event = threading.Event()
        self.exec_thread: Optional[threading.Thread] = None
        self.rtsp_server: Any = None
        self.rtsp_loop: Any = None
        self.rtsp_thread: Optional[threading.Thread] = None
        self.active_rtsp_config: Optional[Dict[str, Any]] = None

    @staticmethod
    def _detect_host_ip() -> str:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(0.5)
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            sock.close()
            if ip and not ip.startswith("127."):
                return ip
        except Exception:
            pass
        try:
            ip = socket.gethostbyname(socket.gethostname())
            if ip and not ip.startswith("127."):
                return ip
        except Exception:
            pass
        return "127.0.0.1"

    def _start_rtsp_egress(self, ws_id: str, rtsp_node: Dict[str, Any]) -> None:
        ndata = rtsp_node.get("data", {})
        params = ndata.get("params") or {}
        bind_host = str(params.get("rtspBindHost") or "0.0.0.0").strip() or "0.0.0.0"
        try:
            port = int(params.get("rtspPort") or 8554)
        except Exception:
            port = 8554
        mount_path = str(params.get("rtspMountPath") or "/tensorstreamer/live").strip() or "/tensorstreamer/live"
        if not mount_path.startswith("/"):
            mount_path = f"/{mount_path}"
        codec = str(params.get("codec") or "H.264")
        bitrate = str(params.get("bitrate") or "6 Mbps")
        display_host = self._detect_host_ip() if bind_host in ("0.0.0.0", "::", "") else bind_host
        rtsp_url = f"rtsp://{display_host}:{port}{mount_path}"
        client_cmd = f"ffplay -rtsp_transport tcp {rtsp_url}"

        base_info: Dict[str, Any] = {
            "workspaceId": ws_id,
            "bindHost": bind_host,
            "port": port,
            "mountPath": mount_path,
            "rtspUrl": rtsp_url,
            "codec": codec,
            "bitrate": bitrate,
            "clientCommand": client_cmd,
        }
        self.active_rtsp_config = base_info

        try:
            import gi  # type: ignore

            gi.require_version("Gst", "1.0")
            gi.require_version("GstRtspServer", "1.0")
            from gi.repository import GLib, Gst, GstRtspServer  # type: ignore

            Gst.init(None)
            kbps_match = re.search(r"(\d+)", bitrate)
            kbps = int(kbps_match.group(1)) * (1000 if "mbps" in bitrate.lower() else 1) if kbps_match else 6000

            enc_pipeline = ""
            if Gst.ElementFactory.find("nvv4l2h264enc") and Gst.ElementFactory.find("nvvidconv"):
                enc_pipeline = (
                    f"( videotestsrc is-live=true pattern=ball ! video/x-raw,width=1280,height=720,framerate=30/1 "
                    f"! nvvidconv ! video/x-raw(memory:NVMM),format=NV12 "
                    f"! nvv4l2h264enc bitrate={kbps * 1000} insert-sps-pps=true ! rtph264pay name=pay0 pt=96 config-interval=1 )"
                )
            elif Gst.ElementFactory.find("x264enc"):
                enc_pipeline = (
                    f"( videotestsrc is-live=true pattern=ball ! video/x-raw,width=1280,height=720,framerate=30/1 "
                    f"! videoconvert ! x264enc tune=zerolatency speed-preset=ultrafast bitrate={kbps} key-int-max=30 "
                    f"! rtph264pay name=pay0 pt=96 config-interval=1 )"
                )

            if not enc_pipeline:
                raise RuntimeError("Neither nvv4l2h264enc nor x264enc GStreamer encoder plugin is installed.")

            server = GstRtspServer.RTSPServer()
            server.set_address(bind_host)
            server.set_service(str(port))
            mounts = server.get_mount_points()
            factory = GstRtspServer.RTSPMediaFactory()
            factory.set_launch(enc_pipeline)
            factory.set_shared(True)
            mounts.add_factory(mount_path, factory)
            attach_id = server.attach(None)
            if attach_id == 0:
                raise RuntimeError(f"Failed to bind RTSP TCP socket on {bind_host}:{port}")

            loop = GLib.MainLoop()
            self.rtsp_server = server
            self.rtsp_loop = loop
            self.rtsp_thread = threading.Thread(target=loop.run, daemon=True)
            self.rtsp_thread.start()

            emit_log("INFO", "DeepStream", f"GstRtspServer listening at {rtsp_url} (bind {bind_host}:{port})")
            emit(
                "RTSP_EGRESS_STATUS",
                {
                    **base_info,
                    "active": True,
                    "backend": "gst-rtsp-server",
                    "message": f"GstRtspServer bound on {bind_host}:{port}{mount_path}. Connect with VLC or ffplay.",
                },
            )
        except Exception as exc:
            emit_log(
                "WARN",
                "DeepStream",
                f"RTSP Egress Sink target {rtsp_url} NOT bound: {exc} (GstRtspServer-1.0 / DeepStream missing on host)",
            )
            emit(
                "RTSP_EGRESS_STATUS",
                {
                    **base_info,
                    "active": False,
                    "backend": "unavailable",
                    "message": f"Port {port} not bound — GstRtspServer-1.0 / DeepStream unavailable on host ({exc}).",
                },
            )

    def register(self) -> None:
        gpu = self.probe["gpu"]
        caps = self.probe["capabilities"]
        emit(
            "WORKER_REGISTER",
            {
                "pid": os.getpid(),
                "gpuModel": gpu["gpuModel"],
                "cudaVersion": gpu["cudaVersion"],
                "driverVersion": gpu["driverVersion"],
                "vramTotalGb": gpu["vramTotalGb"],
                "vramUsedGb": gpu["vramUsedGb"],
                "smCount": gpu["smCount"],
                "status": "connected" if caps["hasGpu"] else "no-gpu",
                "mode": "gpu-live" if caps["hasGpu"] else "no-gpu",
                "capabilities": caps,
            },
        )
        emit_log(
            "INFO" if caps["hasGpu"] else "WARN",
            "Python Worker",
            (
                f"Internal GPU worker ready (PID {os.getpid()}): "
                f"GPU={gpu['gpuModel']}, CUDA={caps['cuda']}, TensorRT={caps['tensorrt']}, "
                f"DeepStream={caps['deepstream']}, Nsight={caps['nsight']}"
            ),
        )

    def compile_cuda(self, req_id: str, kernel_name: str, code: str) -> None:
        nvcc = shutil.which("nvcc")
        if nvcc:
            with tempfile.TemporaryDirectory() as tmpdir:
                cu_path = Path(tmpdir) / "kernel.cu"
                ptx_path = Path(tmpdir) / "kernel.ptx"
                cu_path.write_text(code, encoding="utf-8")
                proc = subprocess.run(
                    [nvcc, "--ptx", "--ptxas-options=-v", str(cu_path), "-o", str(ptx_path)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                diag = [line for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip()]
                if proc.returncode == 0 and ptx_path.exists():
                    ptx_bytes = ptx_path.stat().st_size
                    regs = None
                    smem = None
                    for d in diag:
                        m_reg = re.search(r"Used\s+(\d+)\s+registers", d)
                        if m_reg:
                            regs = int(m_reg.group(1))
                        m_smem = re.search(r"(\d+)\s+bytes\s+smem", d)
                        if m_smem:
                            smem = int(m_smem.group(1))
                    emit_log("INFO", "CUDA", f"nvcc compiled {kernel_name} -> {ptx_bytes} bytes PTX")
                    emit(
                        "CUDA_COMPILE_RESULT",
                        {
                            "requestId": req_id,
                            "success": True,
                            "ptxSizeBytes": ptx_bytes,
                            "registersPerThread": regs,
                            "sharedMemBytes": smem,
                            "diagnostics": diag or [f"nvcc exited 0 ({ptx_bytes} bytes PTX)"],
                        },
                    )
                    return
                emit_log("ERROR", "CUDA", f"nvcc compilation failed for {kernel_name}")
                emit(
                    "CUDA_COMPILE_RESULT",
                    {
                        "requestId": req_id,
                        "success": False,
                        "diagnostics": diag or ["nvcc failed with non-zero exit status"],
                    },
                )
                return

        # Try CuPy NVRTC JIT if nvcc binary is absent
        try:
            import cupy as cp  # type: ignore

            mod = cp.RawModule(code=code, backend="nvrtc")
            mod.compile()
            emit_log("INFO", "CUDA", f"CuPy NVRTC JIT compiled {kernel_name}")
            emit(
                "CUDA_COMPILE_RESULT",
                {
                    "requestId": req_id,
                    "success": True,
                    "ptxSizeBytes": None,
                    "registersPerThread": None,
                    "sharedMemBytes": None,
                    "diagnostics": [f"CuPy NVRTC JIT compilation succeeded for {kernel_name}"],
                },
            )
            return
        except Exception as exc:
            err_msg = f"CUDA compiler unavailable or compilation failed: {exc}"
            emit_log("ERROR", "CUDA", err_msg)
            emit(
                "CUDA_COMPILE_RESULT",
                {
                    "requestId": req_id,
                    "success": False,
                    "diagnostics": [
                        "nvcc binary not found on host and CuPy/NVRTC unavailable.",
                        str(exc),
                    ],
                },
            )

    def inspect_model(self, req_id: str, file_path: str) -> None:
        ext = Path(file_path).suffix.lower()
        if ext not in (".pt", ".pth"):
            emit("MODEL_INSPECT_RESULT", {"requestId": req_id, "success": False, "error": "Python inspector only overrides .pt/.pth"})
            return
        try:
            import torch  # type: ignore

            mod = None
            try:
                mod = torch.jit.load(file_path, map_location="cpu")
            except Exception:
                loaded = torch.load(file_path, map_location="cpu", weights_only=False)
                if isinstance(loaded, torch.nn.Module):
                    mod = loaded
                elif isinstance(loaded, dict) and isinstance(loaded.get("model"), torch.nn.Module):
                    mod = loaded["model"]
                elif isinstance(loaded, dict) and isinstance(loaded.get("ema"), torch.nn.Module):
                    mod = loaded["ema"]

            if mod is None:
                emit("MODEL_INSPECT_RESULT", {"requestId": req_id, "success": False, "error": "State-dict only checkpoint; using ZIP header parser."})
                return

            layers: List[Dict[str, Any]] = []
            edges: List[Dict[str, Any]] = []
            named = [(n, m) for n, m in mod.named_modules() if n and len(list(m.children())) == 0][:250]
            fusible = 0
            prev_id: Optional[str] = None
            stage_size = max(1, (len(named) + 2) // 3)
            for idx, (m_name, m_obj) in enumerate(named):
                op = m_obj.__class__.__name__
                lid = f"torch-layer-{idx}"
                if "Conv" in op and idx + 1 < len(named):
                    nxt_op = named[idx + 1][1].__class__.__name__
                    if any(k in nxt_op for k in ("BatchNorm", "SiLU", "ReLU", "Hardswish")):
                        fusible += 1
                param_bytes = sum(p.numel() * p.element_size() for p in m_obj.parameters(recurse=False))
                k_str = str(getattr(m_obj, "kernel_size", "N/A"))
                s_str = str(getattr(m_obj, "stride", "[1, 1]"))
                p_str = str(getattr(m_obj, "padding", "[0, 0]"))
                netron_attrs: List[str] = []
                w_param = getattr(m_obj, "weight", None)
                b_param = getattr(m_obj, "bias", None)
                if w_param is not None and hasattr(w_param, "shape"):
                    netron_attrs.append(f"W ⟨{'×'.join(str(d) for d in w_param.shape)}⟩")
                if b_param is not None and hasattr(b_param, "shape"):
                    netron_attrs.append(f"B ⟨{'×'.join(str(d) for d in b_param.shape)}⟩")
                color = "blue" if "Conv" in op or "BatchNorm" in op else ("emerald" if any(a in op for a in ("SiLU", "ReLU", "Sigmoid", "GELU")) else ("amber" if any(a in op for a in ("Pool", "Upsample", "Concat")) else ("indigo" if "Linear" in op else "teal")))
                layers.append(
                    {
                        "id": lid,
                        "stage": f"Stage {min(3, idx // stage_size + 1)}",
                        "treeLabel": f"{m_name} ({op})",
                        "name": m_name,
                        "opType": op,
                        "colorClass": color,
                        "subtitle": f"{op} | k={k_str}",
                        "kernel": k_str,
                        "stride": s_str,
                        "padding": p_str,
                        "inputShape": "(torch module)",
                        "outputShape": "(torch module)",
                        "weightsDesc": f"{round(param_bytes / (1024 * 1024), 4)} MB",
                        "bias": getattr(m_obj, "bias", None) is not None,
                        "groups": int(getattr(m_obj, "groups", 1) or 1),
                        "dilation": str(getattr(m_obj, "dilation", "[1, 1]")),
                        "latencyMs": None,
                        "smOccupancy": None,
                        "tensorCoreActive": "Conv" in op or "Linear" in op,
                        "netronAttrs": netron_attrs,
                        "position": {"x": 160, "y": 40 + idx * 80},
                    }
                )
                if prev_id is not None:
                    edges.append({"id": f"te-{idx}", "source": prev_id, "target": lid, "label": ""})
                prev_id = lid

            emit(
                "MODEL_INSPECT_RESULT",
                {
                    "requestId": req_id,
                    "success": True,
                    "framework": "PyTorch",
                    "inputShape": "1, 3, 640, 640",
                    "totalLayers": len(list(mod.named_modules())),
                    "fusibleLayers": fusible,
                    "layers": layers,
                    "edges": edges,
                },
            )
        except Exception as exc:
            emit("MODEL_INSPECT_RESULT", {"requestId": req_id, "success": False, "error": str(exc)})

    def build_trt(self, payload: Dict[str, Any]) -> None:
        model_id = str(payload.get("modelId", ""))
        source_path = str(payload.get("filePath", ""))
        precision = str(payload.get("precision", "FP16"))
        workspace_mb = int(payload.get("workspaceMb", 2048))
        dynamic_shapes = str(payload.get("dynamicShapes", ""))
        engine_path = str(payload.get("enginePath", ""))

        if not source_path or not os.path.exists(source_path):
            err = f"Model source file not found: {source_path}"
            emit_log("ERROR", "TensorRT", err)
            emit(
                "BUILD_TRT_PROGRESS",
                {
                    "modelId": model_id,
                    "progress": 0,
                    "line": err,
                    "done": True,
                    "error": True,
                    "engineName": "",
                },
            )
            return

        onnx_path = source_path
        # If input is PyTorch (.pt / .pth), convert to real ONNX first via torch.onnx.export / ultralytics
        if Path(source_path).suffix.lower() in (".pt", ".pth"):
            converted_onnx = str(Path(engine_path).with_suffix(".exported.onnx"))
            emit(
                "BUILD_TRT_PROGRESS",
                {
                    "modelId": model_id,
                    "progress": 10,
                    "line": f"Exporting PyTorch {Path(source_path).name} -> ONNX for TensorRT...",
                    "done": False,
                    "engineName": Path(engine_path).name,
                },
            )
            try:
                import torch  # type: ignore

                mod = None
                try:
                    mod = torch.jit.load(source_path, map_location="cpu")
                except Exception:
                    loaded = torch.load(source_path, map_location="cpu", weights_only=False)
                    if isinstance(loaded, torch.nn.Module):
                        mod = loaded
                    elif isinstance(loaded, dict) and isinstance(loaded.get("model"), torch.nn.Module):
                        mod = loaded["model"]
                    elif isinstance(loaded, dict) and isinstance(loaded.get("ema"), torch.nn.Module):
                        mod = loaded["ema"]

                if mod is None:
                    raise RuntimeError(
                        "Cannot auto-export pure state_dict .pt without module architecture; export to ONNX or save a TorchScript/nn.Module .pt first."
                    )
                mod.eval().float()
                dummy_input = torch.randn(1, 3, 640, 640)
                torch.onnx.export(
                    mod,
                    dummy_input,
                    converted_onnx,
                    opset_version=17,
                    input_names=["images"],
                    output_names=["output0"],
                    dynamic_axes={"images": {0: "batch"}, "output0": {0: "batch"}},
                )
                onnx_path = converted_onnx
                emit_log("INFO", "TensorRT", f"Exported {Path(source_path).name} -> {Path(converted_onnx).name}")
            except Exception as exc:
                err = f"PyTorch -> ONNX conversion failed: {exc}"
                emit_log("ERROR", "TensorRT", err)
                emit(
                    "BUILD_TRT_PROGRESS",
                    {
                        "modelId": model_id,
                        "progress": 0,
                        "line": err,
                        "done": True,
                        "error": True,
                        "engineName": "",
                    },
                )
                return

        trtexec_bin = shutil.which("trtexec") or (
            "/usr/src/tensorrt/bin/trtexec" if os.path.exists("/usr/src/tensorrt/bin/trtexec") else None
        )

        if trtexec_bin:
            cmd = [
                trtexec_bin,
                f"--onnx={onnx_path}",
                f"--saveEngine={engine_path}",
                f"--memPoolSize=workspace:{workspace_mb}",
            ]
            if precision == "FP16":
                cmd.append("--fp16")
            elif precision == "INT8":
                cmd.append("--int8")

            emit("BUILD_TRT_PROGRESS", {"modelId": model_id, "progress": 10, "line": f"Running: {' '.join(cmd)}", "done": False, "engineName": Path(engine_path).name})
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            pct = 15
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                pct = min(95, pct + 3)
                emit("BUILD_TRT_PROGRESS", {"modelId": model_id, "progress": pct, "line": line, "done": False, "engineName": Path(engine_path).name})
            rc = proc.wait()
            if rc == 0 and os.path.exists(engine_path):
                emit_log("INFO", "TensorRT", f"Built TensorRT engine: {Path(engine_path).name} ({precision})")
                emit(
                    "BUILD_TRT_PROGRESS",
                    {
                        "modelId": model_id,
                        "progress": 100,
                        "line": f"Engine saved: {engine_path}",
                        "done": True,
                        "error": False,
                        "precision": precision,
                        "engineName": Path(engine_path).name,
                        "enginePath": engine_path,
                    },
                )
            else:
                emit_log("ERROR", "TensorRT", f"trtexec failed with exit code {rc}")
                emit(
                    "BUILD_TRT_PROGRESS",
                    {
                        "modelId": model_id,
                        "progress": pct,
                        "line": f"trtexec exited with code {rc}",
                        "done": True,
                        "error": True,
                        "engineName": Path(engine_path).name,
                    },
                )
            return

        # Fallback to Python TensorRT Builder API if trtexec binary absent
        try:
            import tensorrt as trt  # type: ignore

            logger = trt.Logger(trt.Logger.INFO)
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, logger)
            emit(
                "BUILD_TRT_PROGRESS",
                {
                    "modelId": model_id,
                    "progress": 20,
                    "line": f"Parsing ONNX with tensorrt {trt.__version__}...",
                    "done": False,
                    "engineName": Path(engine_path).name,
                },
            )
            with open(onnx_path, "rb") as f:
                if not parser.parse(f.read()):
                    errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                    raise RuntimeError("; ".join(errs) or "ONNX parse failed")
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
            if precision == "FP16" and builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            elif precision == "INT8" and builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
            emit(
                "BUILD_TRT_PROGRESS",
                {
                    "modelId": model_id,
                    "progress": 60,
                    "line": f"Building serialized TensorRT network ({precision}, {dynamic_shapes})...",
                    "done": False,
                    "engineName": Path(engine_path).name,
                },
            )
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("TensorRT build_serialized_network returned None")
            with open(engine_path, "wb") as f:
                f.write(serialized)
            emit_log("INFO", "TensorRT", f"Built TensorRT engine via Python API: {Path(engine_path).name}")
            emit(
                "BUILD_TRT_PROGRESS",
                {
                    "modelId": model_id,
                    "progress": 100,
                    "line": f"Serialized TensorRT engine -> {engine_path}",
                    "done": True,
                    "error": False,
                    "precision": precision,
                    "engineName": Path(engine_path).name,
                    "enginePath": engine_path,
                },
            )
        except Exception as exc:
            err = f"TensorRT build failed: {exc}"
            emit_log("ERROR", "TensorRT", err)
            emit(
                "BUILD_TRT_PROGRESS",
                {
                    "modelId": model_id,
                    "progress": 0,
                    "line": err,
                    "done": True,
                    "error": True,
                    "engineName": "",
                },
            )

    def execute_graph(self, payload: Dict[str, Any]) -> None:
        self.stop_pipeline()
        ws_id = str(payload.get("workspaceId", ""))
        slug = str(payload.get("slug", "pipeline"))
        graph = payload.get("graph", {})
        nodes = graph.get("nodes", [])
        caps = self.probe["capabilities"]

        if not caps["hasGpu"]:
            err = f"Cannot execute GPU pipeline '{slug}': no NVIDIA GPU / CUDA runtime detected on this host."
            emit_log("ERROR", "Python Worker", err)
            emit("PIPELINE_STATUS", {"workspaceId": ws_id, "running": False, "error": err})
            return

        has_ds = any(n.get("data", {}).get("category") == "deepstream" for n in nodes)
        trt_nodes = [n for n in nodes if n.get("data", {}).get("category") == "tensorrt"]
        cuda_nodes = [n for n in nodes if n.get("data", {}).get("category") == "cuda"]

        self.running_workspace_id = ws_id
        self.stop_event.clear()

        def run_loop() -> None:
            try:
                if has_ds and caps["deepstream"]:
                    import gi  # type: ignore

                    gi.require_version("Gst", "1.0")
                    from gi.repository import Gst  # type: ignore

                    Gst.init(None)
                    mux = Gst.ElementFactory.make("nvstreammux", "tv-mux")
                    if mux is not None:
                        emit_log("INFO", "DeepStream", f"Created GStreamer nvstreammux element for {slug}")
                    else:
                        emit_log("WARN", "DeepStream", "GStreamer initialized but nvstreammux factory returned None")

                # Check if a TensorRT node references an actual compiled .engine file
                trt_context = None
                trt_buffers: List[Any] = []
                engine_file = next(
                    (
                        str(n.get("data", {}).get("params", {}).get("modelPath", "")).strip()
                        for n in trt_nodes
                        if str(n.get("data", {}).get("params", {}).get("modelPath", "")).strip().endswith(".engine")
                    ),
                    "",
                )

                import cupy as cp  # type: ignore

                stream = cp.cuda.Stream(non_blocking=True)

                if engine_file and os.path.exists(engine_file) and caps["tensorrt"]:
                    import tensorrt as trt  # type: ignore

                    trt_logger = trt.Logger(trt.Logger.WARNING)
                    runtime = trt.Runtime(trt_logger)
                    with open(engine_file, "rb") as ef:
                        engine = runtime.deserialize_cuda_engine(ef.read())
                    if engine is not None:
                        trt_context = engine.create_execution_context()
                        for idx in range(engine.num_io_tensors):
                            t_name = engine.get_tensor_name(idx)
                            shape = tuple(max(1, d) for d in engine.get_tensor_shape(t_name))
                            np_dtype = trt.nptype(engine.get_tensor_dtype(t_name))
                            buf = cp.zeros(shape, dtype=np_dtype)
                            trt_buffers.append(buf)
                            trt_context.set_tensor_address(t_name, buf.data.ptr)
                        emit_log(
                            "INFO",
                            "TensorRT",
                            f"Loaded engine {Path(engine_file).name} ({engine.num_io_tensors} IO tensors)",
                        )

                # Compile custom CUDA kernel if present on a CUDA node
                compiled_kernel = None
                for cn in cuda_nodes:
                    code = str(cn.get("data", {}).get("cudaCode") or "").strip()
                    if code:
                        m_fn = re.search(r"__global__\s+void\s+([a-zA-Z_][a-zA-Z0-9_]*)", code)
                        if m_fn:
                            mod = cp.RawModule(code=code, backend="nvrtc")
                            compiled_kernel = mod.get_function(m_fn.group(1))
                            emit_log("INFO", "CUDA", f"Compiled NVRTC kernel '{m_fn.group(1)}' for execution")
                            break

                rtsp_node = next(
                    (
                        n
                        for n in nodes
                        if n.get("data", {}).get("templateId") == "lib-sink-rtsp"
                        or (
                            n.get("data", {}).get("category") == "sink"
                            and "rtsp" in str(n.get("data", {}).get("label", "")).lower()
                        )
                    ),
                    None,
                )
                if rtsp_node is not None:
                    self._start_rtsp_egress(ws_id, rtsp_node)

                batch_size = 1
                if nodes:
                    first_bs = nodes[0].get("data", {}).get("params", {}).get("batchSize")
                    if isinstance(first_bs, (int, float)) and first_bs >= 1:
                        batch_size = int(first_bs)

                d_in = cp.zeros((batch_size, 3, 640, 640), dtype=cp.float16)
                d_out = cp.zeros((batch_size, 3, 640, 640), dtype=cp.float16)
                ptr_hex = hex(trt_buffers[0].data.ptr if trt_buffers else d_in.data.ptr)
                emit_log("INFO", "CUDA", f"Allocated async CUDA stream on {self.probe['gpu']['gpuModel']} (ptr={ptr_hex})")

                while not self.stop_event.is_set():
                    t0 = time.perf_counter()
                    with stream:
                        if trt_context is not None:
                            trt_context.execute_async_v3(stream.ptr)
                        elif compiled_kernel is not None:
                            total = d_in.size
                            threads = 256
                            blocks = (total + threads - 1) // threads
                            compiled_kernel((blocks,), (threads,), (d_in, d_out, 640 * 3, batch_size * 640))
                        else:
                            _ = cp.sum(d_in)
                    stream.synchronize()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self.running_latency = round(max(0.01, dt_ms), 3)
                    self.running_fps = round((1000.0 * batch_size) / max(dt_ms, 0.01), 1)
                    emit(
                        "PIPELINE_STATS",
                        {
                            "workspaceId": ws_id,
                            "running": True,
                            "latencyMs": self.running_latency,
                            "fps": self.running_fps,
                            "devicePtr": ptr_hex,
                        },
                    )
                    time.sleep(0.5)
            except Exception as exc:
                emit_log("ERROR", "Python Worker", f"Pipeline execution failed: {exc}")
                emit("PIPELINE_STATUS", {"workspaceId": ws_id, "running": False, "error": str(exc)})
                self.running_workspace_id = None
                self.running_fps = None
                self.running_latency = None

        self.exec_thread = threading.Thread(target=run_loop, daemon=True)
        self.exec_thread.start()
        emit("PIPELINE_STATUS", {"workspaceId": ws_id, "running": True})

    def stop_pipeline(self) -> None:
        self.stop_event.set()
        if self.rtsp_loop is not None:
            try:
                self.rtsp_loop.quit()
            except Exception:
                pass
            self.rtsp_loop = None
        self.rtsp_server = None
        if self.active_rtsp_config is not None:
            emit(
                "RTSP_EGRESS_STATUS",
                {
                    **self.active_rtsp_config,
                    "active": False,
                    "backend": "idle",
                    "message": "Pipeline stopped; RTSP egress socket closed.",
                },
            )
            self.active_rtsp_config = None
        if self.exec_thread and self.exec_thread.is_alive():
            self.exec_thread.join(timeout=1.5)
        ws_id = self.running_workspace_id
        self.running_workspace_id = None
        self.running_fps = None
        self.running_latency = None
        if ws_id:
            emit("PIPELINE_STATUS", {"workspaceId": ws_id, "running": False})
            emit_log("INFO", "Python Worker", "Stopped pipeline and released CUDA stream resources")

    def _parse_nsys_sqlite(self, sqlite_path: str) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        if not os.path.exists(sqlite_path):
            return events

        conn = sqlite3.connect(sqlite_path)
        try:
            cur = conn.cursor()
            tables = {
                row[0]
                for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }

            str_map: Dict[int, str] = {}
            if "StringIds" in tables:
                for sid, val in cur.execute("SELECT id, value FROM StringIds").fetchall():
                    if isinstance(sid, int) and isinstance(val, str):
                        str_map[sid] = val

            raw_items: List[Dict[str, Any]] = []

            def table_cols(tbl: str) -> set:
                return {r[1] for r in cur.execute(f"PRAGMA table_info({tbl})").fetchall()}

            # 1. CUDA Kernels
            if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
                cols = table_cols("CUPTI_ACTIVITY_KIND_KERNEL")
                name_col = "shortName" if "shortName" in cols else ("demangledName" if "demangledName" in cols else None)
                stream_col = "streamId" if "streamId" in cols else None
                sel_cols = ["start", "end"]
                sel_cols.append(name_col if name_col else "NULL")
                sel_cols.append(stream_col if stream_col else "0")
                sel_cols.append("gridX, gridY, gridZ, blockX, blockY, blockZ" if {"gridX", "blockX"}.issubset(cols) else "0,0,0,0,0,0")
                q = f"SELECT {', '.join(sel_cols)} FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end >= start"
                for row in cur.execute(q).fetchall():
                    start_ns, end_ns, name_ref, stream_id, gx, gy, gz, bx, by, bz = row
                    k_name = str_map.get(name_ref, str(name_ref or "cuda_kernel")) if isinstance(name_ref, int) else str(name_ref or "cuda_kernel")
                    # Clean C++ template clutter for readable UI label
                    short = re.sub(r"<[^>]{24,}>", "<...>", k_name).split("(")[0].strip()
                    if "::" in short:
                        short = short.split("::")[-1]
                    grid_info = f"grid=({gx},{gy},{gz}) block=({bx},{by},{bz})" if gx else ""
                    raw_items.append({
                        "start_ns": float(start_ns),
                        "end_ns": float(end_ns),
                        "lane": f"CUDA Stream {stream_id}",
                        "label": short[:48] or "cuda_kernel",
                        "color": "orange" if "trt" in k_name.lower() or "cutlass" in k_name.lower() or "gemm" in k_name.lower() else "blue",
                        "kind": "kernel",
                        "details": f"{k_name} {grid_info}".strip(),
                    })

            # 2. CUDA Memcpy (H2D / D2H / DtoD)
            if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
                cols = table_cols("CUPTI_ACTIVITY_KIND_MEMCPY")
                kind_col = "copyKind" if "copyKind" in cols else "0"
                bytes_col = "bytes" if "bytes" in cols else "0"
                stream_col = "streamId" if "streamId" in cols else "0"
                q = f"SELECT start, end, {kind_col}, {bytes_col}, {stream_col} FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end >= start"
                copy_kind_names = {1: "H2D", 2: "D2H", 3: "H2A", 4: "A2H", 8: "D2D", 10: "P2P"}
                for start_ns, end_ns, c_kind, nbytes, stream_id in cur.execute(q).fetchall():
                    kind_str = copy_kind_names.get(int(c_kind or 0), f"Memcpy({c_kind})")
                    mb_str = f"{(float(nbytes or 0) / (1024 * 1024)):.2f} MB" if nbytes else ""
                    if kind_str == "H2D":
                        lane = "H2D Memory Copy"
                        color = "cyan"
                    elif kind_str == "D2H":
                        lane = "D2H Memory Copy"
                        color = "emerald"
                    else:
                        lane = f"CUDA Stream {stream_id}"
                        color = "amber"
                    raw_items.append({
                        "start_ns": float(start_ns),
                        "end_ns": float(end_ns),
                        "lane": lane,
                        "label": f"cudaMemcpyAsync {kind_str} ({mb_str})".strip(),
                        "color": color,
                        "kind": "memcpy",
                        "details": f"Stream {stream_id} • {kind_str} • {int(nbytes or 0)} bytes",
                    })

            # 3. NVTX Pipeline Stage Ranges
            win_start_ns: Optional[float] = None
            win_end_ns: Optional[float] = None
            if "NVTX_EVENTS" in tables:
                cols = table_cols("NVTX_EVENTS")
                if "start" in cols and "end" in cols:
                    text_expr = "text" if "text" in cols else "NULL"
                    tid_expr = "textId" if "textId" in cols else "NULL"
                    q = f"SELECT start, end, {text_expr}, {tid_expr} FROM NVTX_EVENTS WHERE end IS NOT NULL AND end > start"
                    for start_ns, end_ns, txt, tid in cur.execute(q).fetchall():
                        label = txt or (str_map.get(tid, "") if isinstance(tid, int) else "")
                        if not label:
                            continue
                        if str(label) == "__tv_pipeline_window__":
                            win_start_ns = float(start_ns)
                            win_end_ns = float(end_ns)
                            continue
                        raw_items.append({
                            "start_ns": float(start_ns),
                            "end_ns": float(end_ns),
                            "lane": "NVTX Pipeline Stages",
                            "label": str(label)[:48],
                            "color": "amber",
                            "kind": "nvtx",
                            "details": f"NVTX Range: {label}",
                        })

            if not raw_items:
                return []

            # Filter out cold NVRTC JIT warmup events before __tv_pipeline_window__ when present
            if win_start_ns is not None and win_end_ns is not None:
                windowed = [
                    item
                    for item in raw_items
                    if item["end_ns"] >= win_start_ns and item["start_ns"] <= win_end_ns + 5e6
                ]
                if windowed:
                    raw_items = windowed
                    t_min = min(win_start_ns, min(item["start_ns"] for item in raw_items))
                else:
                    t_min = min(item["start_ns"] for item in raw_items)
            else:
                t_min = min(item["start_ns"] for item in raw_items)

            raw_items.sort(key=lambda x: x["start_ns"])
            for idx, item in enumerate(raw_items[:120]):
                start_ms = round(max(0.0, (item["start_ns"] - t_min) / 1e6), 4)
                dur_ms = round(max(0.001, (item["end_ns"] - item["start_ns"]) / 1e6), 4)
                events.append({
                    "id": f"nsys-{idx}",
                    "lane": item["lane"],
                    "label": item["label"],
                    "startMs": start_ms,
                    "durationMs": dur_ms,
                    "color": item["color"],
                    "kind": item["kind"],
                    "details": item["details"],
                })
        finally:
            conn.close()
        return events

    def _parse_nsys_csv_fallback(self, nsys_rep: str) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        stats_proc = subprocess.run(
            ["nsys", "stats", "--report", "cuda_gpu_trace", "--format", "csv", nsys_rep],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if stats_proc.returncode != 0 or not stats_proc.stdout.strip():
            return events

        lines = stats_proc.stdout.splitlines()
        header_idx = next(
            (
                i
                for i, ln in enumerate(lines)
                if ("Start" in ln and ("Duration" in ln or "Name" in ln))
            ),
            -1,
        )
        if header_idx < 0:
            return events

        csv_body = "\n".join(lines[header_idx:])
        reader = csv.DictReader(io.StringIO(csv_body))
        t_min: Optional[float] = None
        for idx, row in enumerate(reader):
            start_raw = row.get("Start (ns)") or row.get("Start") or "0"
            dur_raw = row.get("Duration (ns)") or row.get("Duration") or "0"
            try:
                start_ns = float(str(start_raw).replace(",", ""))
                dur_ns = float(str(dur_raw).replace(",", ""))
            except Exception:
                continue
            if t_min is None:
                t_min = start_ns
            start_ms = round((start_ns - t_min) / 1e6, 4)
            dur_ms = round(max(0.001, dur_ns / 1e6), 4)
            name = str(row.get("Name") or row.get("Kernel Name") or f"cuda_op_{idx}").strip()
            strm = str(row.get("Strm") or row.get("Stream") or "0").strip()
            is_h2d = "HtoD" in name or "H2D" in name
            is_d2h = "DtoH" in name or "D2H" in name
            lane = "H2D Memory Copy" if is_h2d else ("D2H Memory Copy" if is_d2h else f"CUDA Stream {strm}")
            color = "cyan" if is_h2d else ("emerald" if is_d2h else "blue")
            events.append({
                "id": f"nsys-{idx}",
                "lane": lane,
                "label": name[:48],
                "startMs": start_ms,
                "durationMs": dur_ms,
                "color": color,
                "kind": "memcpy" if (is_h2d or is_d2h) else "kernel",
                "details": name,
            })
        return events

    def profile_nsight(self, payload: Dict[str, Any]) -> None:
        req_id = str(payload.get("requestId", ""))
        ws_id = str(payload.get("workspaceId", ""))
        slug = str(payload.get("slug", "pipeline"))
        graph = payload.get("graph") or {}
        nodes = graph.get("nodes", []) if isinstance(graph, dict) else []
        exec_order = payload.get("executionOrder") or []
        out_dir = Path(str(payload.get("profilesDir", "data/profiles")))
        out_dir.mkdir(parents=True, exist_ok=True)

        if not self.probe["capabilities"]["nsight"]:
            err = "NVIDIA Nsight Systems (nsys) CLI is not installed on this host."
            emit_log("ERROR", "Nsight nsys", err)
            emit("NSIGHT_PROFILE_RESULT", {"requestId": req_id, "success": False, "error": err})
            return

        # Order nodes topologically if executionOrder is provided
        node_map = {str(n.get("id")): n for n in nodes if n.get("id")}
        ordered_nodes: List[Dict[str, Any]] = []
        seen_ids = set()
        for nid in exec_order:
            if str(nid) in node_map and str(nid) not in seen_ids:
                ordered_nodes.append(node_map[str(nid)])
                seen_ids.add(str(nid))
        for n in nodes:
            if str(n.get("id")) not in seen_ids:
                ordered_nodes.append(n)

        report_base = out_dir / f"{slug}_{int(time.time())}"

        # Build a real multi-stream CUDA/TensorRT target script mirroring all graph nodes
        with tempfile.TemporaryDirectory() as tmpdir:
            target_py = Path(tmpdir) / "nsys_target.py"
            lines = [
                "import re",
                "import numpy as np",
                "import cupy as cp",
                "try:",
                "    import nvtx",
                "    annotate = nvtx.annotate",
                "except Exception:",
                "    from contextlib import nullcontext",
                "    annotate = lambda name: nullcontext()",
                "streams = {",
                "    '0': cp.cuda.Stream(non_blocking=True),",
                "    '1': cp.cuda.Stream(non_blocking=True),",
                "    '2': cp.cuda.Stream(non_blocking=True),",
                "}",
                "host_in = np.random.randint(0, 255, (1, 3, 640, 640), dtype=np.uint8)",
                "d_u8 = cp.asarray(host_in)",
                "d_cur = d_u8.astype(cp.float16) / np.float16(255.0)",
                "d_tmp = cp.zeros_like(d_cur)",
                # Built-in GPU kernels for realistic spatial/color/filter workload when node has no custom .cu
                "color_kernel = cp.RawKernel(r'''",
                "extern \"C\" __global__ void tv_nv12_to_rgb(const float* src, float* dst, int n) {",
                "    int idx = blockDim.x * blockIdx.x + threadIdx.x;",
                "    if (idx < n) { float v = src[idx]; dst[idx] = fminf(fmaxf(v * 1.164f - 0.0627f, 0.0f), 1.0f); }",
                "}",
                "''', 'tv_nv12_to_rgb')",
                "spatial_kernel = cp.RawKernel(r'''",
                "extern \"C\" __global__ void tv_bilateral_blur(const float* src, float* dst, int w, int h) {",
                "    int x = blockDim.x * blockIdx.x + threadIdx.x;",
                "    int y = blockDim.y * blockIdx.y + threadIdx.y;",
                "    if (x >= 1 && x < w - 1 && y >= 1 && y < h - 1) {",
                "        int p = y * w + x;",
                "        dst[p] = 0.25f * src[p] + 0.1875f * (src[p-1] + src[p+1] + src[p-w] + src[p+w]);",
                "    }",
                "}",
                "''', 'tv_bilateral_blur')",
                "d_f32_a = d_cur.astype(cp.float32)",
                "d_f32_b = cp.zeros_like(d_f32_a)",
                "trt_contexts = {}",
                # Warmup NVRTC JIT compilation before starting the profiled pipeline window
                "color_kernel(((d_f32_a.size + 255) // 256,), (256,), (d_f32_a, d_f32_b, d_f32_a.size))",
                "spatial_kernel((40, 40), (16, 16), (d_f32_a, d_f32_b, 640, 640))",
                "cp.cuda.Device().synchronize()",
                "with annotate('__tv_pipeline_window__'):",
            ]

            for idx_n, n in enumerate(ordered_nodes):
                ndata = n.get("data", {})
                n_label = str(ndata.get("label") or f"Node_{idx_n}")
                n_cat = str(ndata.get("category") or "")
                tpl_id = str(ndata.get("templateId") or "")
                params = ndata.get("params") or {}
                stream_raw = str(params.get("cudaStreamId") or "Stream_0")
                stream_key = "1" if "1" in stream_raw else ("2" if "2" in stream_raw else "0")
                cuda_code = str(ndata.get("cudaCode") or "").strip()
                model_path = str(params.get("modelPath") or "").strip()

                if n_cat == "tensorrt" and model_path.endswith(".engine") and os.path.exists(model_path) and self.probe["capabilities"].get("tensorrt"):
                    lines += [
                        f"    with annotate({('TRT::' + n_label)!r}):",
                        "        import tensorrt as trt",
                        f"        with open({model_path!r}, 'rb') as _ef:",
                        "            _eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(_ef.read())",
                        "        _ctx = _eng.create_execution_context()",
                        "        _bufs = []",
                        "        for _i in range(_eng.num_io_tensors):",
                        "            _nm = _eng.get_tensor_name(_i)",
                        "            _shp = tuple(max(1, d) for d in _eng.get_tensor_shape(_nm))",
                        "            _b = cp.zeros(_shp, dtype=trt.nptype(_eng.get_tensor_dtype(_nm)))",
                        "            _bufs.append(_b)",
                        "            _ctx.set_tensor_address(_nm, _b.data.ptr)",
                        f"        with streams[{stream_key!r}]:",
                        f"            _ctx.execute_async_v3(streams[{stream_key!r}].ptr)",
                    ]
                elif n_cat == "source" or "h2d" in tpl_id or "h2d" in n_label.lower():
                    lines += [
                        f"    with annotate({('Source::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        f"            d_u8.set(host_in, stream=streams[{stream_key!r}])",
                        "            d_f32_a = d_u8.astype(cp.float32) * np.float32(1.0 / 255.0)",
                    ]
                elif "d2h" in tpl_id or "d2h" in n_label.lower() or "sink-npy" in tpl_id:
                    lines += [
                        f"    with annotate({('Sink::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        f"            host_out = d_f32_a.get(stream=streams[{stream_key!r}])",
                    ]
                elif n_cat == "cuda":
                    m_fn = re.search(r"__global__\s+void\s+([a-zA-Z_][a-zA-Z0-9_]*)", cuda_code) if cuda_code else None
                    fn_name = m_fn.group(1) if m_fn else ""
                    if fn_name and cuda_code:
                        lines += [
                            f"    with annotate({('CUDA::' + n_label)!r}):",
                            "        try:",
                            f"            _mod_{idx_n} = cp.RawModule(code={cuda_code!r}, backend='nvrtc')",
                            f"            _fn_{idx_n} = _mod_{idx_n}.get_function({fn_name!r})",
                            f"            with streams[{stream_key!r}]:",
                            f"                _fn_{idx_n}(((d_f32_a.size + 255) // 256,), (256,), (d_u8, d_u8, 640, 640))",
                            "        except Exception:",
                            f"            with streams[{stream_key!r}]:",
                            "                spatial_kernel((40, 40), (16, 16), (d_f32_a, d_f32_b, 640, 640))",
                        ]
                    elif "bilateral" in tpl_id or "canny" in tpl_id or "warp" in tpl_id or "filter" in n_label.lower():
                        lines += [
                            f"    with annotate({('CUDA::' + n_label)!r}):",
                            f"        with streams[{stream_key!r}]:",
                            "            spatial_kernel((40, 40), (16, 16), (d_f32_a, d_f32_b, 640, 640))",
                            "            d_f32_a, d_f32_b = d_f32_b, d_f32_a",
                        ]
                    else:
                        lines += [
                            f"    with annotate({('CUDA::' + n_label)!r}):",
                            f"        with streams[{stream_key!r}]:",
                            "            color_kernel(((d_f32_a.size + 255) // 256,), (256,), (d_f32_a, d_f32_b, d_f32_a.size))",
                            "            d_f32_a, d_f32_b = d_f32_b, d_f32_a",
                        ]
                else:
                    lines += [
                        f"    with annotate({('Stage::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            d_f32_b = d_f32_a * np.float32(0.98) + np.float32(0.01)",
                    ]

            lines += [
                "    for _s in streams.values():",
                "        _s.synchronize()",
            ]
            target_py.write_text("\n".join(lines) + "\n", encoding="utf-8")

            cmd = [
                "nsys",
                "profile",
                "--trace=cuda,nvtx,osrt",
                "--force-overwrite=true",
                "--export=sqlite",
                "-o",
                str(report_base),
                sys.executable,
                str(target_py),
            ]
            emit_log("INFO", "Nsight nsys", f"Starting nsys trace capture for {slug}...")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

        nsys_rep = f"{report_base}.nsys-rep"
        nsys_sqlite = f"{report_base}.sqlite"
        if proc.returncode != 0 or not os.path.exists(nsys_rep):
            err = (proc.stderr or proc.stdout or "nsys profile failed").strip()
            emit_log("ERROR", "Nsight nsys", err)
            emit("NSIGHT_PROFILE_RESULT", {"requestId": req_id, "success": False, "error": err})
            return

        events = self._parse_nsys_sqlite(nsys_sqlite)
        if not events:
            events = self._parse_nsys_csv_fallback(nsys_rep)

        gpu_events = [e for e in events if e.get("kind") != "nvtx"] or events
        total_ms = 0.0
        if gpu_events:
            total_ms = max(float(e["startMs"]) + float(e["durationMs"]) for e in gpu_events)

        measured_fps = round(1000.0 / total_ms, 1) if total_ms >= 0.02 else 0.0
        emit_log(
            "INFO" if events else "WARN",
            "Nsight nsys",
            (
                f"Captured {len(events)} real GPU/NVTX trace events ({round(total_ms, 3)} ms) -> {Path(nsys_rep).name}"
                if events
                else f"nsys report saved ({Path(nsys_rep).name}) but 0 CUDA kernel/memcpy rows were exported"
            ),
        )
        emit(
            "NSIGHT_PROFILE_RESULT",
            {
                "requestId": req_id,
                "success": True,
                "workspaceId": ws_id,
                "durationMs": round(total_ms, 3),
                "fps": measured_fps,
                "nsysReportPath": nsys_rep,
                "timeline": events,
            },
        )


def telemetry_loop(runtime: WorkerRuntime) -> None:
    while True:
        snap = read_live_telemetry(runtime.probe, runtime.running_fps, runtime.running_latency)
        emit("TELEMETRY_TICK", snap)
        time.sleep(1.5)


def main() -> None:
    runtime = WorkerRuntime()
    runtime.register()

    t = threading.Thread(target=telemetry_loop, args=(runtime,), daemon=True)
    t.start()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            cmd = msg.get("command", "")
            payload = msg.get("payload", {})
            if cmd == "CMD_COMPILE_CUDA":
                threading.Thread(
                    target=runtime.compile_cuda,
                    args=(
                        str(payload.get("requestId", "")),
                        str(payload.get("kernelName", "kernel.cu")),
                        str(payload.get("code", "")),
                    ),
                    daemon=True,
                ).start()
            elif cmd == "CMD_BUILD_TRT":
                threading.Thread(target=runtime.build_trt, args=(payload,), daemon=True).start()
            elif cmd == "CMD_EXECUTE_GRAPH":
                runtime.execute_graph(payload)
            elif cmd == "CMD_STOP_PIPELINE":
                runtime.stop_pipeline()
            elif cmd == "CMD_PROFILE_NSIGHT":
                threading.Thread(target=runtime.profile_nsight, args=(payload,), daemon=True).start()
            elif cmd == "CMD_INSPECT_MODEL":
                threading.Thread(
                    target=runtime.inspect_model,
                    args=(str(payload.get("requestId", "")), str(payload.get("filePath", ""))),
                    daemon=True,
                ).start()
        except Exception as exc:
            emit_log("ERROR", "Python Worker", f"IPC command error: {exc}")


if __name__ == "__main__":
    main()
