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
        if self.exec_thread and self.exec_thread.is_alive():
            self.exec_thread.join(timeout=1.5)
        ws_id = self.running_workspace_id
        self.running_workspace_id = None
        self.running_fps = None
        self.running_latency = None
        if ws_id:
            emit("PIPELINE_STATUS", {"workspaceId": ws_id, "running": False})
            emit_log("INFO", "Python Worker", "Stopped pipeline and released CUDA stream resources")

    def profile_nsight(self, payload: Dict[str, Any]) -> None:
        req_id = str(payload.get("requestId", ""))
        ws_id = str(payload.get("workspaceId", ""))
        slug = str(payload.get("slug", "pipeline"))
        graph = payload.get("graph") or {}
        nodes = graph.get("nodes", []) if isinstance(graph, dict) else []
        out_dir = Path(str(payload.get("profilesDir", "data/profiles")))
        out_dir.mkdir(parents=True, exist_ok=True)

        if not self.probe["capabilities"]["nsight"]:
            err = "NVIDIA Nsight Systems (nsys) CLI is not installed on this host."
            emit_log("ERROR", "Nsight nsys", err)
            emit("NSIGHT_PROFILE_RESULT", {"requestId": req_id, "success": False, "error": err})
            return

        report_base = out_dir / f"{slug}_{int(time.time())}"
        cuda_code = next(
            (str(n.get("data", {}).get("cudaCode") or "").strip() for n in nodes if n.get("data", {}).get("cudaCode")),
            "",
        )
        engine_file = next(
            (
                str(n.get("data", {}).get("params", {}).get("modelPath") or "").strip()
                for n in nodes
                if str(n.get("data", {}).get("params", {}).get("modelPath") or "").strip().endswith(".engine")
            ),
            "",
        )

        # Build a real target script representing the workspace's configured CUDA / TensorRT workload
        with tempfile.TemporaryDirectory() as tmpdir:
            target_py = Path(tmpdir) / "nsys_target.py"
            lines = [
                "import cupy as cp",
                "try:",
                "    import nvtx",
                "    annotate = nvtx.annotate",
                "except Exception:",
                "    from contextlib import nullcontext",
                "    annotate = lambda name: nullcontext()",
                "stream = cp.cuda.Stream(non_blocking=True)",
                "with annotate('h2d_alloc'):",
                "    d_in = cp.ones((1, 3, 640, 640), dtype=cp.float16)",
                "    d_out = cp.zeros_like(d_in)",
            ]
            if engine_file and os.path.exists(engine_file) and self.probe["capabilities"].get("tensorrt"):
                lines += [
                    "import tensorrt as trt",
                    f"with open({engine_file!r}, 'rb') as f:",
                    "    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())",
                    "ctx = engine.create_execution_context()",
                    "bufs = []",
                    "for i in range(engine.num_io_tensors):",
                    "    nm = engine.get_tensor_name(i)",
                    "    shp = tuple(max(1, d) for d in engine.get_tensor_shape(nm))",
                    "    b = cp.zeros(shp, dtype=trt.nptype(engine.get_tensor_dtype(nm)))",
                    "    bufs.append(b)",
                    "    ctx.set_tensor_address(nm, b.data.ptr)",
                    "with annotate('tensorrt_execute_async_v3'):",
                    "    for _ in range(5):",
                    "        ctx.execute_async_v3(stream.ptr)",
                ]
            elif cuda_code:
                m_fn = re.search(r"__global__\s+void\s+([a-zA-Z_][a-zA-Z0-9_]*)", cuda_code)
                fn_name = m_fn.group(1) if m_fn else ""
                if fn_name:
                    lines += [
                        f"mod = cp.RawModule(code={cuda_code!r}, backend='nvrtc')",
                        f"fn = mod.get_function({fn_name!r})",
                        "threads = 256",
                        "blocks = (d_in.size + threads - 1) // threads",
                        f"with annotate('cuda_kernel_{fn_name}'):",
                        "    with stream:",
                        "        fn((blocks,), (threads,), (d_in, d_out, 1920, 640))",
                    ]
            else:
                lines += [
                    "with annotate('cuda_pipeline_compute'):",
                    "    with stream:",
                    "        d_out = d_in * 2.0 + 1.0",
                ]
            lines.append("stream.synchronize()")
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
        if proc.returncode != 0 or not os.path.exists(nsys_rep):
            err = (proc.stderr or proc.stdout or "nsys profile failed").strip()
            emit_log("ERROR", "Nsight nsys", err)
            emit("NSIGHT_PROFILE_RESULT", {"requestId": req_id, "success": False, "error": err})
            return

        events: List[Dict[str, Any]] = []
        total_ms = 0.0
        stats_proc = subprocess.run(
            ["nsys", "stats", "--report", "cuda_gpu_trace", "--format", "csv", nsys_rep],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if stats_proc.returncode == 0 and stats_proc.stdout.strip():
            reader = csv.DictReader(io.StringIO(stats_proc.stdout))
            t_min: Optional[float] = None
            for idx, row in enumerate(reader):
                start_ns = float(row.get("Start (ns)", 0) or 0)
                dur_ns = float(row.get("Duration (ns)", 0) or 0)
                if t_min is None:
                    t_min = start_ns
                start_ms = round((start_ns - t_min) / 1e6, 3)
                dur_ms = round(max(0.01, dur_ns / 1e6), 3)
                total_ms = max(total_ms, start_ms + dur_ms)
                name = str(row.get("Name", f"cuda_op_{idx}"))
                lane = (
                    "H2D Memory Copy"
                    if "HtoD" in name
                    else ("D2H Memory Copy" if "DtoH" in name else f"CUDA Stream {row.get('Strm', '0')}")
                )
                color = "blue" if "HtoD" in name else ("emerald" if "DtoH" in name else "orange")
                events.append(
                    {
                        "id": f"nsys-{idx}",
                        "lane": lane,
                        "label": name[:32],
                        "startMs": start_ms,
                        "durationMs": dur_ms,
                        "color": color,
                    }
                )

        measured_fps = round(1000.0 / total_ms, 1) if total_ms > 0 else 0.0
        emit_log("INFO", "Nsight nsys", f"Captured {len(events)} real GPU trace events -> {Path(nsys_rep).name}")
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
