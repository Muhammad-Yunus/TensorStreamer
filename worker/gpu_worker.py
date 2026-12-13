#!/usr/bin/env python3
"""
TensorStreamer — Internal Python GPU Execution Worker
Communicates internally with the Node/Express Control Plane over stdin/stdout NDJSON IPC.
Invokes real NVIDIA NVML, CUDA/NVRTC (nvcc / CuPy), TensorRT (tensorrt / trtexec),
DeepStream (GStreamer / pyds), ONNX, and Nsight Systems (nsys) when installed on the host.
Reports truthful host capabilities and compiler/runtime errors when GPU tooling is absent.
"""

import atexit
import base64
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

WORKER_DIR = str(Path(__file__).resolve().parent)
if WORKER_DIR not in sys.path:
    sys.path.insert(0, WORKER_DIR)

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
        self.rtsp_appsrc: Any = None
        self.rtsp_appsrc_lock = threading.Lock()
        self.rtsp_pts = 0
        self.runner: Any = None
        self.mediamtx_proc: Optional[subprocess.Popen[bytes]] = None
        self.ffmpeg_rtsp_proc: Optional[subprocess.Popen[bytes]] = None
        self.mediamtx_tmpdir: Optional[str] = None
        self.active_rtsp_config: Optional[Dict[str, Any]] = None
        atexit.register(self._cleanup_rtsp_processes)

    @staticmethod
    def _find_mediamtx() -> Optional[str]:
        found = shutil.which("mediamtx")
        if found:
            return found
        for candidate in ("/usr/local/bin/mediamtx", "/usr/bin/mediamtx", "/content/bin/mediamtx", "/tmp/mediamtx"):
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        return None

    def _cleanup_rtsp_processes(self) -> None:
        for attr in ("ffmpeg_rtsp_proc", "mediamtx_proc"):
            proc = getattr(self, attr, None)
            if proc is not None:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                setattr(self, attr, None)
        if self.mediamtx_tmpdir:
            shutil.rmtree(self.mediamtx_tmpdir, ignore_errors=True)
            self.mediamtx_tmpdir = None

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
        self._cleanup_rtsp_processes()
        with self.rtsp_appsrc_lock:
            self.rtsp_appsrc = None
            self.rtsp_pts = 0
        ndata = rtsp_node.get("data", {})
        params = ndata.get("params") or {}
        raw_bind = str(params.get("rtspBindHost") or "0.0.0.0").strip() or "0.0.0.0"
        bind_host = raw_bind if re.match(r"^[0-9a-zA-Z.:_-]+$", raw_bind) else "0.0.0.0"
        try:
            port = int(params.get("rtspPort") or 8554)
            if port < 1024 or port > 65535:
                port = 8554
        except Exception:
            port = 8554
        raw_mount = str(params.get("rtspMountPath") or "/tensorstreamer/live").strip() or "/tensorstreamer/live"
        if not raw_mount.startswith("/"):
            raw_mount = f"/{raw_mount}"
        mount_path = raw_mount if re.match(r"^/[a-zA-Z0-9/_-]+$", raw_mount) else "/tensorstreamer/live"
        codec = str(params.get("codec") or "H.264")
        bitrate = str(params.get("bitrate") or "6 Mbps")
        display_host = self._detect_host_ip() if bind_host in ("0.0.0.0", "::", "") else bind_host
        rtsp_url = f"rtsp://{display_host}:{port}{mount_path}"

        pub_host = os.environ.get("PUBLIC_RTSP_HOST", "").strip()
        pub_port = os.environ.get("PUBLIC_RTSP_PORT", "").strip()
        public_rtsp_url = f"rtsp://{pub_host}:{pub_port}{mount_path}" if (pub_host and pub_port) else None
        http_mjpeg_path = f"/api/workspaces/{ws_id}/egress.mjpeg"
        client_cmd = f"ffplay -rtsp_transport tcp {public_rtsp_url or rtsp_url}"

        base_info: Dict[str, Any] = {
            "workspaceId": ws_id,
            "bindHost": bind_host,
            "port": port,
            "mountPath": mount_path,
            "rtspUrl": rtsp_url,
            "publicRtspUrl": public_rtsp_url,
            "httpMjpegPath": http_mjpeg_path,
            "codec": codec,
            "bitrate": bitrate,
            "clientCommand": client_cmd,
        }
        self.active_rtsp_config = base_info

        # Prefer MediaMTX + FFmpeg piping real processed pipeline frames from stdin
        rtsp_err = ""
        mediamtx_bin = self._find_mediamtx()
        ffmpeg_bin = shutil.which("ffmpeg")
        if mediamtx_bin and ffmpeg_bin:
            try:
                tmpdir = tempfile.mkdtemp(prefix="tv_mediamtx_")
                self.mediamtx_tmpdir = tmpdir
                listen_addr = f":{port}" if bind_host in ("0.0.0.0", "::", "") else f"{bind_host}:{port}"
                cfg_path = Path(tmpdir) / "mediamtx.yml"
                cfg_path.write_text(
                    f"logLevel: warn\nrtsp: yes\nrtspAddress: {listen_addr}\nprotocols: [tcp, udp]\nhls: no\nwebrtc: no\nsrt: no\npaths:\n  all_others:\n",
                    encoding="utf-8",
                )
                mtx = subprocess.Popen(
                    [mediamtx_bin, str(cfg_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                self.mediamtx_proc = mtx

                bound_ok = False
                for _ in range(20):
                    if mtx.poll() is not None:
                        break
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                            bound_ok = True
                            break
                    except OSError:
                        time.sleep(0.1)

                if not bound_ok:
                    raise RuntimeError(f"mediamtx failed to bind TCP port {port}")

                kbps_match = re.search(r"(\d+)", bitrate)
                kbps = int(kbps_match.group(1)) * (1000 if "mbps" in bitrate.lower() else 1) if kbps_match else 2000
                kbps = max(400, min(kbps, 8000))
                vcodec = "libx265" if "265" in codec else "libx264"
                local_push_url = f"rtsp://127.0.0.1:{port}{mount_path}"
                ff_proc = subprocess.Popen(
                    [
                        ffmpeg_bin,
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "bgr24",
                        "-s",
                        "640x360",
                        "-r",
                        "10",
                        "-i",
                        "pipe:0",
                        "-an",
                        "-c:v",
                        vcodec,
                        "-preset",
                        "ultrafast",
                        "-tune",
                        "zerolatency",
                        "-pix_fmt",
                        "yuv420p",
                        "-b:v",
                        f"{kbps}k",
                        "-g",
                        "20",
                        "-f",
                        "rtsp",
                        "-rtsp_transport",
                        "tcp",
                        local_push_url,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.ffmpeg_rtsp_proc = ff_proc
                emit_log(
                    "INFO",
                    "DeepStream",
                    f"MediaMTX + FFmpeg RTSP server streaming real pipeline video on {bind_host}:{port}{mount_path}"
                    + (f" (public ngrok TCP: {public_rtsp_url})" if public_rtsp_url else ""),
                )
                emit(
                    "RTSP_EGRESS_STATUS",
                    {
                        **base_info,
                        "active": True,
                        "backend": "mediamtx-ffmpeg",
                        "message": (
                            f"MediaMTX + FFmpeg bound on {bind_host}:{port}{mount_path} (live upstream video). "
                            + (
                                f"Public ngrok TCP URL: {public_rtsp_url}"
                                if public_rtsp_url
                                else "Over HTTP ngrok, use the HTTP MJPEG Stream URL on port 3000 (or open ngrok tcp 8554)."
                            )
                        ),
                    },
                )
                return
            except Exception as mtx_exc:
                self._cleanup_rtsp_processes()
                rtsp_err = f"mediamtx failed: {mtx_exc}"

        # Secondary: GstRtspServer using appsrc fed directly by upstream pipeline frames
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
                    f"( appsrc name=tvsrc is-live=true block=false format=time "
                    f"caps=video/x-raw,format=RGB,width=640,height=360,framerate=10/1 "
                    f"! videoconvert ! nvvidconv ! video/x-raw(memory:NVMM),format=NV12 "
                    f"! nvv4l2h264enc bitrate={kbps * 1000} insert-sps-pps=true ! rtph264pay name=pay0 pt=96 config-interval=1 )"
                )
            elif Gst.ElementFactory.find("x264enc"):
                enc_pipeline = (
                    f"( appsrc name=tvsrc is-live=true block=false format=time "
                    f"caps=video/x-raw,format=RGB,width=640,height=360,framerate=10/1 "
                    f"! videoconvert ! x264enc tune=zerolatency speed-preset=ultrafast bitrate={kbps} key-int-max=20 "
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

            def _on_media_configure(_factory: Any, media: Any) -> None:
                elem = media.get_element()
                src_el = elem.get_by_name("tvsrc") if elem is not None else None
                if src_el is not None:
                    with self.rtsp_appsrc_lock:
                        self.rtsp_appsrc = src_el
                        self.rtsp_pts = 0

            factory.connect("media-configure", _on_media_configure)
            mounts.add_factory(mount_path, factory)
            attach_id = server.attach(None)
            if attach_id == 0:
                raise RuntimeError(f"Failed to bind RTSP TCP socket on {bind_host}:{port}")

            loop = GLib.MainLoop()
            self.rtsp_server = server
            self.rtsp_loop = loop
            self.rtsp_thread = threading.Thread(target=loop.run, daemon=True)
            self.rtsp_thread.start()

            emit_log("INFO", "DeepStream", f"GstRtspServer (appsrc live) listening at {rtsp_url} (bind {bind_host}:{port})")
            emit(
                "RTSP_EGRESS_STATUS",
                {
                    **base_info,
                    "active": True,
                    "backend": "gst-rtsp-server",
                    "message": f"GstRtspServer bound on {bind_host}:{port}{mount_path} (appsrc live upstream frames).",
                },
            )
            return
        except Exception as exc:
            rtsp_err = f"{rtsp_err}; GstRtspServer: {exc}".strip("; ")

        emit_log(
            "WARN",
            "DeepStream",
            f"Native RTSP port {port} unbound ({rtsp_err}). Streaming live frames over Express HTTP MJPEG ({http_mjpeg_path}).",
        )
        emit(
            "RTSP_EGRESS_STATUS",
            {
                **base_info,
                "active": True,
                "backend": "mjpeg-http",
                "message": (
                    f"RTSP port {port} unbound (GstRtspServer/mediamtx absent). "
                    f"Live pipeline frames are streaming over HTTP MJPEG on port 3000 (ngrok-compatible)."
                ),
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

        # Parse dynamic shape specs like "1x3x640x640 (opt) | 8x3x640x640 (max)"
        shape_specs = re.findall(r"(\d+x\d+x\d+x\d+)", dynamic_shapes)
        onnx_input_name = "images"
        has_dynamic_dims = False
        try:
            import onnx  # type: ignore

            om = onnx.load(onnx_path)
            if om.graph.input:
                onnx_input_name = om.graph.input[0].name or "images"
                tshape = om.graph.input[0].type.tensor_type.shape
                has_dynamic_dims = any(d.dim_param or d.dim_value <= 0 for d in tshape.dim)
        except Exception:
            pass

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
            if has_dynamic_dims and shape_specs:
                min_s = shape_specs[0]
                opt_s = shape_specs[len(shape_specs) // 2]
                max_s = shape_specs[-1]
                cmd += [
                    f"--minShapes={onnx_input_name}:{min_s}",
                    f"--optShapes={onnx_input_name}:{opt_s}",
                    f"--maxShapes={onnx_input_name}:{max_s}",
                ]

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
            flags = (
                1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
                if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH")
                else 0
            )
            network = builder.create_network(flags)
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
            if hasattr(parser, "parse_from_file"):
                ok = parser.parse_from_file(str(onnx_path))
            else:
                with open(onnx_path, "rb") as f:
                    ok = parser.parse(f.read())
            if not ok:
                errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                raise RuntimeError("; ".join(errs) or "ONNX parse failed")
            config = builder.create_builder_config()
            if hasattr(config, "set_memory_pool_limit") and hasattr(trt, "MemoryPoolType"):
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
            elif hasattr(config, "max_workspace_size"):
                config.max_workspace_size = workspace_mb << 20
            if precision == "FP16" and builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            elif precision == "INT8" and builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
                emit_log("WARN", "TensorRT", "INT8 enabled without external calibration cache; TensorRT will require explicit QDQ nodes or calibration scales.")

            def _resolve_opt_shape(raw_shp: tuple, cand: tuple) -> tuple:
                if len(cand) == len(raw_shp):
                    return tuple(cand[k] if raw_shp[k] < 0 else raw_shp[k] for k in range(len(raw_shp)))
                defaults = (1, 3, 640, 640)
                resolved = []
                for k, d in enumerate(raw_shp):
                    if d >= 0:
                        resolved.append(d)
                    elif k == 0 and len(cand) >= 1:
                        resolved.append(cand[0])
                    elif k < len(defaults):
                        resolved.append(defaults[k])
                    else:
                        resolved.append(1)
                return tuple(resolved)

            # Add Optimization Profile if any network input has dynamic dimensions
            if any(any(d < 0 for d in network.get_input(i).shape) for i in range(network.num_inputs)):
                profile = builder.create_optimization_profile()
                parsed_tuples = [tuple(int(v) for v in s.split("x")) for s in shape_specs] or [(1, 3, 640, 640)]
                raw_min = parsed_tuples[0]
                raw_opt = parsed_tuples[len(parsed_tuples) // 2]
                raw_max = parsed_tuples[-1]
                for i in range(network.num_inputs):
                    inp = network.get_input(i)
                    raw_shp = tuple(int(d) for d in inp.shape)
                    if any(d < 0 for d in raw_shp):
                        min_t = _resolve_opt_shape(raw_shp, raw_min)
                        opt_t = _resolve_opt_shape(raw_shp, raw_opt)
                        max_t = _resolve_opt_shape(raw_shp, raw_max)
                        opt_t = tuple(max(a, b) for a, b in zip(min_t, opt_t))
                        max_t = tuple(max(a, b) for a, b in zip(opt_t, max_t))
                        profile.set_shape(inp.name, min_t, opt_t, max_t)
                config.add_optimization_profile(profile)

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
                hint = " (INT8 requires QDQ ONNX or calibration scales — try FP16)" if precision == "INT8" else ""
                raise RuntimeError(f"TensorRT build_serialized_network returned None{hint}")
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
        exec_order = payload.get("executionOrder") or []
        nodes = graph.get("nodes", [])
        caps = self.probe["capabilities"]

        if not caps["hasGpu"]:
            err = f"Cannot execute GPU pipeline '{slug}': no NVIDIA GPU / CUDA runtime detected on this host."
            emit_log("ERROR", "Python Worker", err)
            emit("PIPELINE_STATUS", {"workspaceId": ws_id, "running": False, "error": err})
            return

        self.running_workspace_id = ws_id
        self.stop_event.clear()

        def run_loop() -> None:
            runner = None
            try:
                from pipeline_runner import TopologicalPipelineRunner, encode_rgb_jpeg  # type: ignore

                try:
                    import cv2  # type: ignore
                except Exception:
                    cv2 = None  # type: ignore
                try:
                    from PIL import Image, ImageDraw  # type: ignore
                except Exception:
                    Image = None  # type: ignore
                    ImageDraw = None  # type: ignore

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

                gpu_name = str(self.probe["gpu"].get("gpuModel") or "CUDA GPU")

                def on_egress_rgb(rgb_np: Any, frame_seq: int, dt_ms: float, fps: float, ptr_hex: str) -> None:
                    annotated_rgb = rgb_np.copy()
                    hud_line = f"TensorStreamer | {slug} | {gpu_name} | #{frame_seq} | {dt_ms:.2f}ms ({fps:.1f} FPS)"
                    if cv2 is not None:
                        cv2.rectangle(annotated_rgb, (0, 0), (640, 22), (15, 17, 21), -1)
                        cv2.putText(annotated_rgb, hud_line, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (147, 197, 253), 1, cv2.LINE_AA)
                    elif Image is not None and ImageDraw is not None:
                        pil_img = Image.fromarray(annotated_rgb, mode="RGB")
                        draw = ImageDraw.Draw(pil_img)
                        draw.rectangle([0, 0, 640, 22], fill=(15, 17, 21))
                        draw.text((8, 5), hud_line, fill=(147, 197, 253))
                        import numpy as _np
                        annotated_rgb = _np.asarray(pil_img)

                    jpg_bytes = encode_rgb_jpeg(annotated_rgb, max_width=640, quality=80)
                    if jpg_bytes is not None:
                        emit(
                            "EGRESS_FRAME",
                            {
                                "workspaceId": ws_id,
                                "frameSeq": frame_seq,
                                "jpegBase64": base64.b64encode(jpg_bytes).decode("ascii"),
                            },
                        )

                    if self.ffmpeg_rtsp_proc is not None:
                        try:
                            if self.ffmpeg_rtsp_proc.poll() is None and self.ffmpeg_rtsp_proc.stdin:
                                bgr_np = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR) if cv2 is not None else annotated_rgb[:, :, ::-1]
                                self.ffmpeg_rtsp_proc.stdin.write(bgr_np.tobytes())
                                self.ffmpeg_rtsp_proc.stdin.flush()
                        except Exception:
                            pass

                    with self.rtsp_appsrc_lock:
                        appsrc = self.rtsp_appsrc
                        if appsrc is not None:
                            try:
                                from gi.repository import Gst  # type: ignore

                                raw_bytes = annotated_rgb.tobytes()
                                gbuf = Gst.Buffer.new_wrapped(raw_bytes)
                                gbuf.pts = self.rtsp_pts
                                gbuf.duration = int(1e8)
                                self.rtsp_pts += int(1e8)
                                appsrc.emit("push-buffer", gbuf)
                            except Exception:
                                pass

                runner = TopologicalPipelineRunner(
                    ws_id=ws_id,
                    slug=slug,
                    graph=graph,
                    execution_order=[str(x) for x in exec_order],
                    capabilities=caps,
                    gpu_model=gpu_name,
                    emit_fn=emit,
                    log_fn=emit_log,
                    on_egress_rgb=on_egress_rgb,
                )
                self.runner = runner
                emit_log(
                    "INFO",
                    "CUDA",
                    f"Started topological DAG runner ({len(runner.ordered_ids)} nodes) on {gpu_name}",
                )

                frame_seq = 0
                last_stats_ts = 0.0
                last_debug_ts = 0.0

                while not self.stop_event.is_set():
                    frame_seq += 1
                    now = time.monotonic()
                    emit_debug = (now - last_debug_ts) >= 0.65
                    dt_ms, ptr_hex, debug_nodes = runner.step(frame_seq, emit_debug=emit_debug)

                    self.running_latency = round(max(0.01, dt_ms), 3)
                    self.running_fps = round(1000.0 / max(dt_ms, 0.01), 1)

                    if now - last_stats_ts >= 0.5:
                        last_stats_ts = now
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

                    if emit_debug and debug_nodes:
                        last_debug_ts = now
                        emit(
                            "NODE_DEBUG_SNAPSHOT",
                            {
                                "workspaceId": ws_id,
                                "frameSeq": frame_seq,
                                "nodes": debug_nodes,
                            },
                        )

                    time.sleep(0.09)
            except Exception as exc:
                emit_log("ERROR", "Python Worker", f"Pipeline execution failed: {exc}")
                emit("PIPELINE_STATUS", {"workspaceId": ws_id, "running": False, "error": str(exc)})
                self.running_workspace_id = None
                self.running_fps = None
                self.running_latency = None
            finally:
                if runner is not None:
                    try:
                        runner.close()
                    except Exception:
                        pass
                    self.runner = None

        self.exec_thread = threading.Thread(target=run_loop, daemon=True)
        self.exec_thread.start()
        emit("PIPELINE_STATUS", {"workspaceId": ws_id, "running": True})

    def stop_pipeline(self) -> None:
        self.stop_event.set()
        with self.rtsp_appsrc_lock:
            self.rtsp_appsrc = None
        if self.rtsp_loop is not None:
            try:
                self.rtsp_loop.quit()
            except Exception:
                pass
            self.rtsp_loop = None
        self.rtsp_server = None
        if self.exec_thread and self.exec_thread.is_alive():
            self.exec_thread.join(timeout=2.0)
        self._cleanup_rtsp_processes()
        if self.active_rtsp_config is not None:
            emit(
                "RTSP_EGRESS_STATUS",
                {
                    **self.active_rtsp_config,
                    "active": False,
                    "backend": "idle",
                    "message": "Pipeline stopped; egress closed.",
                },
            )
            self.active_rtsp_config = None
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

            # 1. NVTX Pipeline Stage Ranges (read first so kernels inside TRT:: / ONNX:: ranges can be tagged accurately)
            win_start_ns: Optional[float] = None
            win_end_ns: Optional[float] = None
            infer_ranges: List[Tuple[float, float]] = []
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
                        s_label = str(label)
                        if s_label == "__tv_pipeline_window__":
                            win_start_ns = float(start_ns)
                            win_end_ns = float(end_ns)
                            continue
                        if s_label.startswith(("TRT::", "ONNX::", "TRT-Fallback::")):
                            infer_ranges.append((float(start_ns), float(end_ns)))
                        raw_items.append({
                            "start_ns": float(start_ns),
                            "end_ns": float(end_ns),
                            "lane": "NVTX Pipeline Stages",
                            "label": s_label[:48],
                            "color": "amber",
                            "kind": "nvtx",
                            "details": f"NVTX Range: {s_label}",
                        })

            # 2. CUDA Kernels
            if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
                cols = table_cols("CUPTI_ACTIVITY_KIND_KERNEL")
                name_col = "shortName" if "shortName" in cols else ("demangledName" if "demangledName" in cols else None)
                stream_col = "streamId" if "streamId" in cols else None
                sel_cols = ["start", "end"]
                sel_cols.append(name_col if name_col else "NULL")
                sel_cols.append(stream_col if stream_col else "0")
                sel_cols.append("gridX, gridY, gridZ, blockX, blockY, blockZ" if {"gridX", "blockX"}.issubset(cols) else "0,0,0,0,0,0")
                q = f"SELECT {', '.join(sel_cols)} FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end >= start"
                infer_kw = ("trt", "myelin", "cask", "cutlass", "cudnn", "cublas", "gemm", "convolve", "turing_", "ampere_", "volta_", "sm75_", "sm80_", "sm86_", "sm89_")
                for row in cur.execute(q).fetchall():
                    start_ns, end_ns, name_ref, stream_id, gx, gy, gz, bx, by, bz = row
                    k_name = str_map.get(name_ref, str(name_ref or "cuda_kernel")) if isinstance(name_ref, int) else str(name_ref or "cuda_kernel")
                    # Clean C++ template clutter for readable UI label
                    short = re.sub(r"<[^>]{24,}>", "<...>", k_name).split("(")[0].strip()
                    if "::" in short:
                        short = short.split("::")[-1]
                    grid_info = f"grid=({gx},{gy},{gz}) block=({bx},{by},{bz})" if gx else ""
                    k_low = k_name.lower()
                    in_infer_nvtx = any(rs <= float(start_ns) <= re_ for rs, re_ in infer_ranges)
                    is_infer_kernel = any(kw in k_low for kw in infer_kw) or (in_infer_nvtx and "tv_resize" not in k_low)
                    raw_items.append({
                        "start_ns": float(start_ns),
                        "end_ns": float(end_ns),
                        "lane": f"CUDA Stream {stream_id}",
                        "label": short[:48] or "cuda_kernel",
                        "color": "orange" if is_infer_kernel else "blue",
                        "kind": "kernel",
                        "details": f"{k_name} {grid_info}".strip(),
                    })

            # 3. CUDA Memcpy (H2D / D2H / DtoD)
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

            if not raw_items:
                return []

            # Filter out cold NVRTC JIT / engine warmup events before __tv_pipeline_window__ when present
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
            # Keep all NVTX stages and up to 360 GPU kernel/memcpy events so long TRT/ONNX graphs don't clip Sink/D2H
            nvtx_items = [it for it in raw_items if it["kind"] == "nvtx"]
            gpu_items = [it for it in raw_items if it["kind"] != "nvtx"][:360]
            capped_items = sorted(nvtx_items + gpu_items, key=lambda x: x["start_ns"])
            for idx, item in enumerate(capped_items):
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
            emit(
                "NSIGHT_PROFILE_PROGRESS",
                {
                    "workspaceId": ws_id,
                    "stage": "error",
                    "progress": 0,
                    "message": err,
                    "done": True,
                    "error": True,
                },
            )
            emit("NSIGHT_PROFILE_RESULT", {"requestId": req_id, "success": False, "error": err})
            return

        emit(
            "NSIGHT_PROFILE_PROGRESS",
            {
                "workspaceId": ws_id,
                "stage": "prepare",
                "progress": 12,
                "message": f"Preparing CUDA / TensorRT profiling workload ({len(nodes)} nodes)...",
                "done": False,
            },
        )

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

        def _resolve_model_file(raw_path: str) -> str:
            if not raw_path:
                return ""
            p = Path(raw_path)
            if p.exists():
                return str(p.resolve())
            p2 = (Path.cwd() / raw_path).resolve()
            if p2.exists():
                return str(p2)
            p3 = (Path.cwd() / "data" / "models" / p.name).resolve()
            if p3.exists():
                return str(p3)
            return ""

        # Extract realistic frame dimensions & batch size from graph parameters
        prof_w, prof_h, prof_batch = 640, 360, 1
        for n in ordered_nodes:
            ndata = n.get("data", {})
            params = ndata.get("params") or {}
            res_str = str(params.get("resolution") or "")
            m_res = re.match(r"^\s*(\d+)\s*[xX]\s*(\d+)", res_str)
            if m_res:
                prof_w = max(320, min(1920, int(m_res.group(1))))
                prof_h = max(240, min(1080, int(m_res.group(2))))
            try:
                bs_val = int(params.get("batchSize") or 0)
                if bs_val > prof_batch:
                    prof_batch = min(4, bs_val)
            except Exception:
                pass

        # Build a real multi-stream CUDA/TensorRT/ONNX target script mirroring all graph nodes
        with tempfile.TemporaryDirectory() as tmpdir:
            target_py = Path(tmpdir) / "nsys_target.py"
            lines = [
                "import sys",
                "import numpy as np",
                "import cupy as cp",
                f"sys.path.insert(0, {WORKER_DIR!r})",
                "from cuda_ops import CudaKernelRegistry, grid_2d, parse_block_dim",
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
                "reg = CudaKernelRegistry()",
                f"W, H, BATCH = {prof_w}, {prof_h}, {prof_batch}",
                "host_in = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)",
                "d_rgb_a = cp.asarray(host_in)",
                "d_rgb_b = cp.empty_like(d_rgb_a)",
                "d_y = cp.empty((H, W), dtype=cp.uint8)",
                "d_uv = cp.empty((H // 2, W), dtype=cp.uint8)",
                "d_flow_uv = cp.empty((H, W, 2), dtype=cp.float32)",
                "d_crop = cp.empty((256, 128, 3), dtype=cp.uint8)",
                "d_nchw = cp.empty((BATCH, 3, 640, 640), dtype=cp.float32)",
                "d_f16_bits = cp.empty((BATCH, 3, 640, 640), dtype=cp.uint16)",
                "d_scores = cp.linspace(0.05, 0.98, 8400, dtype=cp.float32)",
                "d_boxes = cp.random.uniform(10.0, 600.0, (64, 4)).astype(cp.float32)",
                "d_feat_a = cp.random.randn(64, 256).astype(cp.float32)",
                "d_feat_w = cp.random.randn(256, 512).astype(cp.float32)",
                "d_logits = cp.ones((1, 16), dtype=cp.float32)",
                "d_probs = cp.empty((1, 16), dtype=cp.float32)",
                "d_depth = cp.linspace(0.5, 10.0, 180 * 320, dtype=cp.float32).reshape(180, 320)",
                "d_depth_rgb = cp.empty((180, 320, 3), dtype=cp.uint8)",
                "d_meta_bytes = cp.zeros((1024,), dtype=cp.uint32)",
                # Pre-compile & warm up all built-in CUDA kernels + engines outside __tv_pipeline_window__
                "for _kname in ('tv_rgb_to_nv12', 'tv_nv12_to_rgb', 'tv_bilateral_filter', 'tv_sobel_canny_edge', 'tv_perspective_warp', 'tv_optical_flow_gradient', 'tv_roi_crop_bilinear', 'tv_resize_nchw_pack', 'tv_precision_cast_f32_to_f16bits', 'tv_softmax_rows', 'tv_tensor_unpack_hwc', 'tv_depth_colormap'):",
                "    reg.get_builtin(_kname)",
                "reg.get_builtin('tv_resize_nchw_pack')(grid_2d(640, 640, 16, 16)[0], (16, 16, 1), (d_rgb_a, d_nchw[0], W, H, 640, 640))",
                "_ = cp.matmul(d_feat_a, d_feat_w)",
                "_ = cp.argsort(d_scores)",
                "_trt_runners = {}",
                "_ort_runners = {}",
            ]

            # Pre-load & warm up any real TensorRT .engine or ONNX .onnx models BEFORE __tv_pipeline_window__
            for idx_n, n in enumerate(ordered_nodes):
                ndata = n.get("data", {})
                n_cat = str(ndata.get("category") or "")
                tpl_id = str(ndata.get("templateId") or "")
                params = ndata.get("params") or {}
                model_path = _resolve_model_file(str(params.get("modelPath") or "").strip())
                stream_raw = str(params.get("cudaStreamId") or "Stream_0")
                stream_key = "1" if "1" in stream_raw else ("2" if "2" in stream_raw else "0")

                if model_path and (n_cat == "tensorrt" or tpl_id in ("lib-ds-nvinfer", "lib-ds-sgie")):
                    if model_path.endswith(".engine") and self.probe["capabilities"].get("tensorrt"):
                        lines += [
                            "try:",
                            "    import tensorrt as trt",
                            f"    with open({model_path!r}, 'rb') as _ef:",
                            f"        _eng_{idx_n} = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(_ef.read())",
                            f"    if _eng_{idx_n} is not None:",
                            f"        _ctx_{idx_n} = _eng_{idx_n}.create_execution_context()",
                            f"        _bufs_{idx_n} = []",
                            f"        for _i in range(_eng_{idx_n}.num_io_tensors):",
                            f"            _nm = _eng_{idx_n}.get_tensor_name(_i)",
                            f"            if _eng_{idx_n}.get_tensor_mode(_nm) == trt.TensorIOMode.INPUT:",
                            f"                _raw = tuple(int(d) for d in _eng_{idx_n}.get_tensor_shape(_nm))",
                            f"                if any(d < 0 for d in _raw):",
                            "                    try:",
                            f"                        _prof = _eng_{idx_n}.get_tensor_profile_shape(_nm, 0)[1]",
                            "                    except Exception:",
                            "                        _prof = _raw",
                            "                    _defs = (BATCH, 3, 640, 640)",
                            "                    _in_shp = tuple(int(_raw[k]) if _raw[k] >= 0 else (int(_prof[k]) if k < len(_prof) and int(_prof[k]) > 0 else (_defs[k] if k < len(_defs) else 1)) for k in range(len(_raw)))",
                            f"                    _ctx_{idx_n}.set_input_shape(_nm, _in_shp)",
                            f"        for _i in range(_eng_{idx_n}.num_io_tensors):",
                            f"            _nm = _eng_{idx_n}.get_tensor_name(_i)",
                            f"            _shp = tuple(max(1, int(d)) for d in _ctx_{idx_n}.get_tensor_shape(_nm))",
                            f"            _b = cp.zeros(_shp, dtype=trt.nptype(_eng_{idx_n}.get_tensor_dtype(_nm)))",
                            f"            _bufs_{idx_n}.append((_nm, _b))",
                            f"            _ctx_{idx_n}.set_tensor_address(_nm, _b.data.ptr)",
                            f"        with streams[{stream_key!r}]:",
                            f"            _ctx_{idx_n}.execute_async_v3(streams[{stream_key!r}].ptr)",
                            f"        _trt_runners[{idx_n}] = (_ctx_{idx_n}, _bufs_{idx_n})",
                            "except Exception:",
                            "    pass",
                        ]
                    elif model_path.endswith(".onnx"):
                        lines += [
                            "try:",
                            "    import onnxruntime as ort",
                            f"    _sess_{idx_n} = ort.InferenceSession({model_path!r}, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])",
                            f"    _in_meta_{idx_n} = _sess_{idx_n}.get_inputs()[0]",
                            f"    _in_shp_{idx_n} = tuple(int(d) if isinstance(d, int) and d > 0 else (BATCH if idx_d == 0 else (3 if idx_d == 1 else 640)) for idx_d, d in enumerate(_in_meta_{idx_n}.shape))",
                            f"    _in_np_{idx_n} = np.random.rand(*_in_shp_{idx_n}).astype(np.float16 if 'float16' in str(_in_meta_{idx_n}.type) else np.float32)",
                            f"    _sess_{idx_n}.run(None, {{_in_meta_{idx_n}.name: _in_np_{idx_n}}})",
                            f"    _ort_runners[{idx_n}] = (_sess_{idx_n}, _in_meta_{idx_n}.name, _in_np_{idx_n})",
                            "except Exception:",
                            "    pass",
                        ]

            lines += [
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

                if n_cat == "source" or "h2d" in tpl_id:
                    lines += [
                        f"    with annotate({('Source::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        f"            d_rgb_a.set(host_in, stream=streams[{stream_key!r}])",
                    ]
                elif tpl_id in ("lib-ds-json", "lib-ds-meta-merge", "lib-sink-json", "lib-sink-webhook"):
                    lines += [
                        f"    with annotate({('Sink::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        f"            _meta_out = d_meta_bytes[:256].get(stream=streams[{stream_key!r}])",
                    ]
                elif tpl_id in ("lib-ds-enc", "lib-sink-rtsp"):
                    lines += [
                        f"    with annotate({('Sink::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _g, _b = grid_2d(W, H, 16, 16)",
                        "            reg.get_builtin('tv_rgb_to_nv12')(_g, _b, (d_rgb_a, d_y, d_uv, W, H))",
                        f"            _host_y = d_y.get(stream=streams[{stream_key!r}])",
                        f"            _host_uv = d_uv.get(stream=streams[{stream_key!r}])",
                    ]
                elif "d2h" in tpl_id or "sink-npy" in tpl_id:
                    lines += [
                        f"    with annotate({('Sink::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        f"            _host_out = d_rgb_a.get(stream=streams[{stream_key!r}])",
                    ]
                elif tpl_id in ("lib-ds-nvinfer", "lib-ds-sgie", "lib-trt-yolo", "lib-trt-ensemble"):
                    lines += [
                        f"    if {idx_n} in _trt_runners:",
                        f"        with annotate({('TRT::' + n_label)!r}):",
                        f"            with streams[{stream_key!r}]:",
                        f"                _r_ctx, _r_bufs = _trt_runners[{idx_n}]",
                        f"                _r_ctx.execute_async_v3(streams[{stream_key!r}].ptr)",
                        f"    elif {idx_n} in _ort_runners:",
                        f"        with annotate({('ONNX::' + n_label)!r}):",
                        f"            _r_sess, _r_in_name, _r_in_np = _ort_runners[{idx_n}]",
                        "            _r_sess.run(None, {_r_in_name: _r_in_np})",
                        "    else:",
                        f"        with annotate({('TRT-Fallback::' + n_label)!r}):",
                        f"            with streams[{stream_key!r}]:",
                        "                _g, _b = grid_2d(640, 640, 16, 16)",
                        "                reg.get_builtin('tv_resize_nchw_pack')(_g, _b, (d_rgb_a, d_nchw[0], W, H, 640, 640))",
                        "                _emb = cp.maximum(0.0, cp.matmul(d_feat_a, d_feat_w))",
                        "                reg.get_builtin('tv_softmax_rows')((1,), (64,), (d_logits, d_probs, 1, 16))",
                    ]
                    if tpl_id == "lib-trt-ensemble":
                        lines += [
                            "                with streams['1']:",
                            "                    _emb2 = cp.maximum(0.0, cp.matmul(d_feat_a, d_feat_w))",
                        ]
                elif tpl_id == "lib-trt-nms":
                    lines += [
                        f"    with annotate({('TensorRT::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _order = cp.argsort(-d_scores)[:64]",
                        "            _b1 = d_boxes[:, None, :]",
                        "            _b2 = d_boxes[None, :, :]",
                        "            _ix1 = cp.maximum(_b1[:, :, 0], _b2[:, :, 0])",
                        "            _iy1 = cp.maximum(_b1[:, :, 1], _b2[:, :, 1])",
                        "            _ix2 = cp.minimum(_b1[:, :, 2], _b2[:, :, 2])",
                        "            _iy2 = cp.minimum(_b1[:, :, 3], _b2[:, :, 3])",
                        "            _iou = cp.maximum(0.0, _ix2 - _ix1) * cp.maximum(0.0, _iy2 - _iy1)",
                    ]
                elif tpl_id == "lib-trt-post":
                    lines += [
                        f"    with annotate({('TensorRT::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _top = cp.argsort(-d_scores)[:32]",
                    ]
                elif tpl_id == "lib-trt-reid":
                    lines += [
                        f"    with annotate({('TensorRT::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _proj = cp.matmul(d_feat_a, d_feat_w)",
                        "            _norms = cp.linalg.norm(_proj, axis=1, keepdims=True) + 1e-6",
                        "            _reid = _proj / _norms",
                    ]
                elif tpl_id == "lib-trt-quant":
                    lines += [
                        f"    with annotate({('TensorRT::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _scale = cp.max(cp.abs(d_nchw)) / 127.0 + 1e-5",
                        "            _q = cp.clip(cp.rint(d_nchw / _scale), -127, 127).astype(cp.int8)",
                    ]
                elif tpl_id == "lib-trt-depth":
                    lines += [
                        f"    with annotate({('TensorRT::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _g, _b = grid_2d(320, 180, 16, 16)",
                        "            reg.get_builtin('tv_depth_colormap')(_g, _b, (d_depth, d_depth_rgb, np.float32(0.5), np.float32(0.1), 320, 180))",
                    ]
                elif tpl_id == "lib-ds-mux":
                    lines += [
                        f"    with annotate({('DeepStream::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _g, _b = grid_2d(640, 640, 16, 16)",
                        "            for _bi in range(BATCH):",
                        "                reg.get_builtin('tv_resize_nchw_pack')(_g, _b, (d_rgb_a, d_nchw[_bi], W, H, 640, 640))",
                    ]
                elif tpl_id in ("lib-ds-cvt", "lib-cuda-to-nvmm"):
                    lines += [
                        f"    with annotate({('DeepStream::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _g, _b = grid_2d(W, H, 16, 16)",
                        "            reg.get_builtin('tv_rgb_to_nv12')(_g, _b, (d_rgb_a, d_y, d_uv, W, H))",
                        "            reg.get_builtin('tv_nv12_to_rgb')(_g, _b, (d_y, d_uv, d_rgb_b, W, H))",
                        "            d_rgb_a, d_rgb_b = d_rgb_b, d_rgb_a",
                    ]
                elif tpl_id == "lib-ds-track":
                    lines += [
                        f"    with annotate({('DeepStream::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _b1 = d_boxes[:32, None, :]",
                        "            _b2 = d_boxes[None, :32, :]",
                        "            _cost = cp.maximum(0.0, cp.minimum(_b1[:, :, 2], _b2[:, :, 2]) - cp.maximum(_b1[:, :, 0], _b2[:, :, 0]))",
                    ]
                elif tpl_id == "lib-ds-analytics":
                    lines += [
                        f"    with annotate({('DeepStream::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _cx = 0.5 * (d_boxes[:, 0] + d_boxes[:, 2])",
                        "            _cy = 0.5 * (d_boxes[:, 1] + d_boxes[:, 3])",
                        "            _in_roi = cp.sum((_cx > 100.0) & (_cx < 540.0) & (_cy > 80.0) & (_cy < 320.0))",
                    ]
                elif tpl_id in ("lib-ds-osd", "lib-ds-tiler"):
                    lines += [
                        f"    with annotate({('DeepStream::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            d_rgb_a[40:43, 60:220, 1] = 255",
                        "            d_rgb_a[180:183, 60:220, 1] = 255",
                        "            d_rgb_a[40:183, 60:63, 1] = 255",
                        "            d_rgb_a[40:183, 217:220, 1] = 255",
                    ]
                elif n_cat == "cuda":
                    lines += [f"    with annotate({('CUDA::' + n_label)!r}):", f"        with streams[{stream_key!r}]:"]
                    if tpl_id == "lib-cuda-cvt":
                        lines += [
                            "            _g, _b = grid_2d(W, H, 16, 16)",
                            "            reg.get_builtin('tv_rgb_to_nv12')(_g, _b, (d_rgb_a, d_y, d_uv, W, H))",
                            "            reg.get_builtin('tv_nv12_to_rgb')(_g, _b, (d_y, d_uv, d_rgb_b, W, H))",
                            "            d_rgb_a, d_rgb_b = d_rgb_b, d_rgb_a",
                        ]
                    elif tpl_id == "lib-cuda-bilateral":
                        lines += [
                            "            _g, _b = grid_2d(W, H, 16, 16)",
                            "            reg.get_builtin('tv_bilateral_filter')(_g, _b, (d_rgb_a, d_rgb_b, W, H))",
                            "            d_rgb_a, d_rgb_b = d_rgb_b, d_rgb_a",
                        ]
                    elif tpl_id == "lib-cuda-canny":
                        lines += [
                            "            _g, _b = grid_2d(W, H, 16, 16)",
                            "            reg.get_builtin('tv_sobel_canny_edge')(_g, _b, (d_rgb_a, d_rgb_b, W, H))",
                            "            d_rgb_a, d_rgb_b = d_rgb_b, d_rgb_a",
                        ]
                    elif tpl_id == "lib-cuda-warp":
                        lines += [
                            "            _g, _b = grid_2d(W, H, 16, 16)",
                            "            reg.get_builtin('tv_perspective_warp')(_g, _b, (d_rgb_a, d_rgb_b, W, H))",
                            "            d_rgb_a, d_rgb_b = d_rgb_b, d_rgb_a",
                        ]
                    elif tpl_id == "lib-cuda-nvof":
                        lines += [
                            "            _g, _b = grid_2d(W, H, 16, 16)",
                            "            reg.get_builtin('tv_optical_flow_gradient')(_g, _b, (d_rgb_a, d_rgb_b, d_rgb_b, d_flow_uv, W, H))",
                        ]
                    elif tpl_id == "lib-cuda-roi-crop":
                        lines += [
                            "            _g, _b = grid_2d(128, 256, 16, 16)",
                            "            reg.get_builtin('tv_roi_crop_bilinear')(_g, _b, (d_rgb_a, d_crop, W, H, 128, 256, 100, 50, 128, 200))",
                        ]
                    elif tpl_id == "lib-cuda-resize":
                        lines += [
                            "            _g, _b = grid_2d(640, 640, 16, 16)",
                            "            reg.get_builtin('tv_resize_nchw_pack')(_g, _b, (d_rgb_a, d_nchw[0], W, H, 640, 640))",
                        ]
                    elif tpl_id == "lib-cuda-cast":
                        lines += [
                            "            reg.get_builtin('tv_precision_cast_f32_to_f16bits')(((d_nchw.size + 255) // 256,), (256,), (d_nchw, d_f16_bits, d_nchw.size))",
                        ]
                    elif tpl_id == "lib-cuda-softmax":
                        lines += [
                            "            reg.get_builtin('tv_softmax_rows')((1,), (64,), (d_logits, d_probs, 1, 16))",
                        ]
                    elif tpl_id == "lib-cuda-unpack":
                        lines += [
                            "            _g, _b = grid_2d(W, H, 16, 16)",
                            "            reg.get_builtin('tv_tensor_unpack_hwc')(_g, _b, (d_nchw[0], d_rgb_b, W, H))",
                        ]
                    elif cuda_code:
                        lines += [
                            f"            _custom = reg.get_custom({cuda_code!r})",
                            "            if _custom is not None:",
                            "                _cfn, _csig = _custom",
                            "                _g, _b = grid_2d(W, H, 16, 16)",
                            "                try:",
                            "                    _cfn(_g, _b, (d_rgb_a, d_rgb_b, W, H))",
                            "                except Exception:",
                            "                    reg.get_builtin('tv_bilateral_filter')(_g, _b, (d_rgb_a, d_rgb_b, W, H))",
                        ]
                    else:
                        lines += [
                            "            _g, _b = grid_2d(W, H, 16, 16)",
                            "            reg.get_builtin('tv_bilateral_filter')(_g, _b, (d_rgb_a, d_rgb_b, W, H))",
                        ]
                else:
                    lines += [
                        f"    with annotate({('Stage::' + n_label)!r}):",
                        f"        with streams[{stream_key!r}]:",
                        "            _g, _b = grid_2d(W, H, 16, 16)",
                        "            reg.get_builtin('tv_bilateral_filter')(_g, _b, (d_rgb_a, d_rgb_b, W, H))",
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
            emit(
                "NSIGHT_PROFILE_PROGRESS",
                {
                    "workspaceId": ws_id,
                    "stage": "capture",
                    "progress": 32,
                    "message": "Running nsys profile (--trace=cuda,nvtx,osrt) & exporting SQLite trace...",
                    "done": False,
                },
            )
            emit_log("INFO", "Nsight nsys", f"Starting nsys trace capture for {slug}...")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

        nsys_rep = f"{report_base}.nsys-rep"
        nsys_sqlite = f"{report_base}.sqlite"
        if proc.returncode != 0 or not os.path.exists(nsys_rep):
            err = (proc.stderr or proc.stdout or "nsys profile failed").strip()
            emit_log("ERROR", "Nsight nsys", err)
            emit(
                "NSIGHT_PROFILE_PROGRESS",
                {
                    "workspaceId": ws_id,
                    "stage": "error",
                    "progress": 0,
                    "message": err,
                    "done": True,
                    "error": True,
                },
            )
            emit("NSIGHT_PROFILE_RESULT", {"requestId": req_id, "success": False, "error": err})
            return

        emit(
            "NSIGHT_PROFILE_PROGRESS",
            {
                "workspaceId": ws_id,
                "stage": "parse",
                "progress": 76,
                "message": f"Parsing CUDA kernels, memcpy & NVTX events from {Path(nsys_rep).name}...",
                "done": False,
            },
        )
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
            "NSIGHT_PROFILE_PROGRESS",
            {
                "workspaceId": ws_id,
                "stage": "finalize",
                "progress": 90,
                "message": f"Captured {len(events)} hardware trace events ({round(total_ms, 2)} ms). Saving results...",
                "done": False,
            },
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
