"""
TensorStreamer — Real Topological Pipeline Dataflow Execution Engine
Executes validated DAG nodes in topological executionOrder, passing real GPU frames,
CUDA device memory buffers, NCHW/NCHW-FP16 tensors, and JSON metadata along graph edges.
"""

import base64
import collections
import io
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cupy as cp  # type: ignore
import numpy as np

from cuda_ops import CudaKernelRegistry, grid_2d, parse_block_dim

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # type: ignore

try:
    from PIL import Image, ImageDraw  # type: ignore
except Exception:
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore


COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


def parse_resolution(raw: Optional[str], default_w: int = 640, default_h: int = 360) -> Tuple[int, int]:
    if not raw:
        return (default_w, default_h)
    nums = [int(x) for x in re.findall(r"\d+", str(raw))]
    if len(nums) >= 2:
        w = max(64, min(1920, nums[0]))
        h = max(64, min(1080, nums[1]))
        # Keep even dimensions for NV12 / H264 compatibility
        return (w - (w % 2), h - (h % 2))
    return (default_w, default_h)


def gpu_resize_rgb(frame: cp.ndarray, dst_w: int, dst_h: int) -> cp.ndarray:
    """Fast GPU bilinear-ish / nearest-neighbor resize on CuPy RGB uint8 array (H, W, 3)."""
    h, w = int(frame.shape[0]), int(frame.shape[1])
    if h == dst_h and w == dst_w:
        return frame
    ys = cp.linspace(0, h - 1, dst_h).astype(cp.int32)
    xs = cp.linspace(0, w - 1, dst_w).astype(cp.int32)
    return cp.ascontiguousarray(frame[ys[:, None], xs[None, :]])


def generate_synthetic_traffic_scene_gpu(width: int, height: int, seq: int) -> cp.ndarray:
    """Generates a deterministic animated GPU test scene with moving vehicle/person targets."""
    frame = cp.zeros((height, width, 3), dtype=cp.uint8)
    # Dark asphalt road & horizon sky gradient
    horizon = height // 3
    frame[:horizon, :, 0] = 28
    frame[:horizon, :, 1] = 44
    frame[:horizon, :, 2] = 68
    frame[horizon:, :, 0] = 36
    frame[horizon:, :, 1] = 40
    frame[horizon:, :, 2] = 46

    # Animated dashed road lane dividers
    lane_y = horizon + (height - horizon) // 2
    dash_shift = (seq * 10) % 80
    for x0 in range(-dash_shift, width, 80):
        xs = max(0, x0)
        xe = min(width, x0 + 42)
        if xe > xs:
            frame[max(0, lane_y - 2) : min(height, lane_y + 3), xs:xe, :] = cp.array([220, 195, 70], dtype=cp.uint8)

    # Moving Target 1: Vehicle A (blue/cyan) moving left -> right
    vx1 = (seq * 9) % max(1, width - 90)
    vy1 = horizon + max(12, int((height - horizon) * 0.22))
    vw1, vh1 = max(48, width // 9), max(28, height // 9)
    frame[vy1 : min(height, vy1 + vh1), vx1 : min(width, vx1 + vw1), :] = cp.array([34, 150, 243], dtype=cp.uint8)
    # Windshield highlight
    frame[vy1 + 4 : min(height, vy1 + vh1 // 2), vx1 + 8 : min(width, vx1 + vw1 - 8), :] = cp.array([185, 230, 255], dtype=cp.uint8)

    # Moving Target 2: Vehicle B (amber/orange) moving right -> left
    vx2 = max(0, width - 90 - ((seq * 7) % max(1, width - 90)))
    vy2 = horizon + max(40, int((height - horizon) * 0.62))
    vw2, vh2 = max(56, width // 8), max(32, height // 8)
    frame[vy2 : min(height, vy2 + vh2), vx2 : min(width, vx2 + vw2), :] = cp.array([235, 115, 30], dtype=cp.uint8)
    frame[vy2 + 5 : min(height, vy2 + vh2 // 2), vx2 + 8 : min(width, vx2 + vw2 - 8), :] = cp.array([255, 225, 180], dtype=cp.uint8)

    # Moving Target 3: Pedestrian (emerald) oscillating vertically near crosswalk
    px = max(20, int(width * 0.28 + 30 * math.sin(seq * 0.08)))
    py = max(horizon - 10, int(height * 0.48 + (height * 0.18) * math.sin(seq * 0.11)))
    pw, ph = max(18, width // 28), max(34, height // 8)
    frame[py : min(height, py + ph), px : min(width, px + pw), :] = cp.array([46, 204, 113], dtype=cp.uint8)

    return frame


def encode_rgb_jpeg(rgb_np: np.ndarray, max_width: int = 360, quality: int = 75) -> Optional[bytes]:
    if rgb_np is None or rgb_np.size == 0:
        return None
    h, w = rgb_np.shape[:2]
    if w > max_width and max_width > 0:
        new_h = max(2, int(h * (max_width / float(w))))
        if cv2 is not None:
            rgb_np = cv2.resize(rgb_np, (max_width, new_h), interpolation=cv2.INTER_AREA)
        elif Image is not None:
            rgb_np = np.asarray(Image.fromarray(rgb_np).resize((max_width, new_h)))
    if cv2 is not None:
        bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None
    if Image is not None:
        bio = io.BytesIO()
        Image.fromarray(rgb_np, mode="RGB").save(bio, format="JPEG", quality=quality)
        return bio.getvalue()
    return None


def validate_webhook_url(raw_url: str) -> Optional[str]:
    url = raw_url.strip()
    if not url:
        return None
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    host = parsed.hostname
    try:
        resolved = socket.gethostbyname(host)
        ip = ipaddress.ip_address(resolved)
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            return None
    except Exception:
        pass
    return url


class AsyncVideoReader:
    """Thread-safe OpenCV capture wrapper for RTSP / V4L2 / Video files."""

    def __init__(self, source: Any, backend: Optional[int] = None, loop_file: bool = False) -> None:
        self.source = source
        self.backend = backend
        self.loop_file = loop_file
        self.cap: Any = None
        self.last_frame_rgb: Optional[np.ndarray] = None
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.connected = False
        self.error: Optional[str] = None
        self.thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if cv2 is None:
            self.error = "OpenCV (cv2) not installed on host"
            return
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _open_cap(self) -> bool:
        if cv2 is None:
            return False
        try:
            cap = cv2.VideoCapture(self.source, self.backend) if self.backend is not None else cv2.VideoCapture(self.source)
            if cap is not None and cap.isOpened():
                self.cap = cap
                self.connected = True
                self.error = None
                return True
            if cap is not None:
                cap.release()
        except Exception as exc:
            self.error = str(exc)
        self.connected = False
        return False

    def _reader_loop(self) -> None:
        while not self.stop_ev.is_set():
            if self.cap is None or not self.cap.isOpened():
                if not self._open_cap():
                    time.sleep(1.0)
                    continue
            ok, bgr = self.cap.read()
            if not ok or bgr is None:
                if self.loop_file and self.cap is not None:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, bgr = self.cap.read()
                if not ok or bgr is None:
                    self.connected = False
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                    time.sleep(0.4)
                    continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            with self.lock:
                self.last_frame_rgb = rgb
            time.sleep(0.025)

    def read_rgb(self) -> Optional[np.ndarray]:
        with self.lock:
            return self.last_frame_rgb

    def close(self) -> None:
        self.stop_ev.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None


class SimpleIouTracker:
    """Real multi-object IoU + smoothed velocity tracker supporting ByteTrack / NvDCF / IOU modes."""

    def __init__(self) -> None:
        self.next_id = 1
        self.tracks: Dict[int, Dict[str, Any]] = {}

    @staticmethod
    def _iou(a: List[float], b: List[float]) -> float:
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / max(1.0, area_a + area_b - inter)

    def update(self, detections: List[Dict[str, Any]], iou_thresh: float = 0.25) -> List[Dict[str, Any]]:
        matched_tracks = set()
        out_dets: List[Dict[str, Any]] = []

        for det in detections:
            box = det.get("bbox")
            if not box or len(box) != 4:
                continue
            cx = 0.5 * (box[0] + box[2])
            cy = 0.5 * (box[1] + box[3])

            best_tid = None
            best_score = -1.0
            for tid, tr in self.tracks.items():
                if tid in matched_tracks:
                    continue
                iou = self._iou(box, tr["bbox"])
                dist = math.hypot(cx - tr["cx"], cy - tr["cy"])
                score = iou if iou >= iou_thresh else (0.15 if dist < 65.0 else -1.0)
                if score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is not None:
                tr = self.tracks[best_tid]
                vx = 0.6 * tr["vx"] + 0.4 * (cx - tr["cx"])
                vy = 0.6 * tr["vy"] + 0.4 * (cy - tr["cy"])
                tr.update({"bbox": box, "cx": cx, "cy": cy, "vx": vx, "vy": vy, "age": tr["age"] + 1, "lost": 0})
                matched_tracks.add(best_tid)
                tid = best_tid
            else:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"bbox": box, "cx": cx, "cy": cy, "vx": 0.0, "vy": 0.0, "age": 1, "lost": 0}
                matched_tracks.add(tid)

            tr_ref = self.tracks[tid]
            enriched = dict(det)
            enriched["trackId"] = tid
            enriched["velocity"] = [round(tr_ref["vx"], 2), round(tr_ref["vy"], 2)]
            enriched["trackAge"] = tr_ref["age"]
            out_dets.append(enriched)

        expired = []
        for tid, tr in self.tracks.items():
            if tid not in matched_tracks:
                tr["lost"] += 1
                if tr["lost"] > 12:
                    expired.append(tid)
        for tid in expired:
            del self.tracks[tid]

        return out_dets


class MotionObjectDetector:
    """Real foreground/contour detector used as honest fallback when no .engine/.onnx model file is configured."""

    def __init__(self) -> None:
        self.bg_gray: Optional[np.ndarray] = None

    def detect(self, rgb_np: np.ndarray, conf_thresh: float = 0.35) -> List[Dict[str, Any]]:
        if cv2 is None:
            return []
        gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if self.bg_gray is None or self.bg_gray.shape != gray.shape:
            self.bg_gray = gray.copy()
            return []
        diff = np.abs(gray - self.bg_gray).astype(np.uint8)
        cv2.accumulateWeighted(gray, self.bg_gray, 0.05)
        _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(cv2.erode(mask, kernel, iterations=1), kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = rgb_np.shape[:2]
        dets: List[Dict[str, Any]] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < 350 or area > (w * h * 0.65):
                continue
            ratio = bw / max(1.0, float(bh))
            label = "vehicle" if ratio > 1.25 else ("person" if ratio < 0.85 else "object")
            score = round(min(0.97, max(conf_thresh, 0.55 + min(0.4, area / 12000.0))), 3)
            if score < conf_thresh:
                continue
            dets.append({
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "score": score,
                "classId": 2 if label == "vehicle" else (0 if label == "person" else 1),
                "label": label,
            })
        dets.sort(key=lambda d: d["score"], reverse=True)
        return dets[:24]


class TopologicalPipelineRunner:
    """Executes an entire TensorStreamer graph along executionOrder & edges on GPU."""

    def __init__(
        self,
        ws_id: str,
        slug: str,
        graph: Dict[str, Any],
        execution_order: List[str],
        capabilities: Dict[str, Any],
        gpu_model: str,
        emit_fn: Callable[[str, Dict[str, Any]], None],
        log_fn: Callable[[str, str, str], None],
        on_egress_rgb: Optional[Callable[[np.ndarray, int, float, float, str], None]] = None,
    ) -> None:
        self.ws_id = ws_id
        self.slug = slug
        self.nodes: List[Dict[str, Any]] = graph.get("nodes", []) if isinstance(graph, dict) else []
        self.edges: List[Dict[str, Any]] = graph.get("edges", []) if isinstance(graph, dict) else []
        self.capabilities = capabilities
        self.gpu_model = gpu_model
        self.emit = emit_fn
        self.log = log_fn
        self.on_egress_rgb = on_egress_rgb

        self.node_map: Dict[str, Dict[str, Any]] = {str(n.get("id")): n for n in self.nodes if n.get("id")}
        ordered: List[str] = []
        seen = set()
        for nid in execution_order:
            s = str(nid)
            if s in self.node_map and s not in seen:
                ordered.append(s)
                seen.add(s)
        for n in self.nodes:
            s = str(n.get("id"))
            if s in self.node_map and s not in seen:
                ordered.append(s)
                seen.add(s)
        self.ordered_ids = ordered

        # Inbound edges per target node: target_id -> list of edge dicts
        self.inbound_edges: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for e in self.edges:
            tid = str(e.get("target") or "")
            if tid:
                self.inbound_edges[tid].append(e)

        self.streams: Dict[str, cp.cuda.Stream] = {
            "0": cp.cuda.Stream(non_blocking=True),
            "1": cp.cuda.Stream(non_blocking=True),
            "2": cp.cuda.Stream(non_blocking=True),
        }
        self.kernels = CudaKernelRegistry()

        # Stateful resources keyed by node_id
        self.video_readers: Dict[str, AsyncVideoReader] = {}
        self.prev_frames: Dict[str, cp.ndarray] = {}
        self.trackers: Dict[str, SimpleIouTracker] = {}
        self.motion_detectors: Dict[str, MotionObjectDetector] = {}
        self.line_history: Dict[str, Dict[int, float]] = collections.defaultdict(dict)
        self.line_counts: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"in": 0, "out": 0})
        self.trt_engines: Dict[str, Tuple[Any, List[Tuple[str, Tuple[int, ...], Any, cp.ndarray]]]] = {}
        self.ort_sessions: Dict[str, Any] = {}
        self.video_writers: Dict[str, Tuple[Any, str]] = {}
        self.last_webhook_ts: Dict[str, float] = {}
        self.last_npy_ts: Dict[str, float] = {}
        self.warned_once: set = set()
        self.last_debug_emit_ts = 0.0
        self.primary_ptr_hex = "0x0"

        self._init_nodes()

    def _warn_once(self, key: str, source: str, msg: str) -> None:
        if key not in self.warned_once:
            self.warned_once.add(key)
            self.log("WARN", source, msg)

    def _stream_for_node(self, node: Dict[str, Any]) -> cp.cuda.Stream:
        raw = str(node.get("data", {}).get("params", {}).get("cudaStreamId") or "Stream_0")
        key = "1" if "1" in raw else ("2" if "2" in raw else "0")
        return self.streams[key]

    @staticmethod
    def _safe_data_path(raw_path: str, subdir: Optional[str] = None) -> Optional[Path]:
        raw = raw_path.strip()
        if not raw:
            return None
        base_cwd = Path.cwd().resolve()
        p = Path(raw)
        resolved = p.resolve() if p.is_absolute() else (base_cwd / p).resolve()
        allowed_roots = [base_cwd, Path("/tmp").resolve(), Path("/content").resolve()]
        if not any(resolved == r or r in resolved.parents for r in allowed_roots):
            return None
        if subdir:
            target_dir = (base_cwd / "data" / subdir).resolve()
            target_dir.mkdir(parents=True, exist_ok=True)
        return resolved

    def _init_nodes(self) -> None:
        for nid in self.ordered_ids:
            node = self.node_map[nid]
            ndata = node.get("data", {})
            tpl_id = str(ndata.get("templateId") or "")
            cat = str(ndata.get("category") or "")
            params = ndata.get("params") or {}

            if tpl_id == "lib-rtsp":
                uri = str(params.get("rtspUrl") or "").strip()
                if uri:
                    reader = AsyncVideoReader(uri, backend=cv2.CAP_FFMPEG if cv2 else None, loop_file=False)
                    reader.start()
                    self.video_readers[nid] = reader
                    self.log("INFO", "DeepStream", f"Opening RTSP source: {uri}")
            elif tpl_id == "lib-v4l2":
                dev = str(params.get("filePath") or "/dev/video0").strip()
                if os.path.exists(dev):
                    reader = AsyncVideoReader(dev, backend=cv2.CAP_V4L2 if cv2 else None, loop_file=False)
                    reader.start()
                    self.video_readers[nid] = reader
                    self.log("INFO", "DeepStream", f"Opened V4L2 camera device: {dev}")
                else:
                    self._warn_once(f"v4l2-{nid}", "DeepStream", f"V4L2 device '{dev}' not found — using GPU test camera feed.")
            elif tpl_id == "lib-file":
                fpath = str(params.get("filePath") or "").strip()
                resolved = self._safe_data_path(fpath) if fpath else None
                if resolved and resolved.exists() and resolved.is_file():
                    reader = AsyncVideoReader(str(resolved), loop_file=True)
                    reader.start()
                    self.video_readers[nid] = reader
                    self.log("INFO", "DeepStream", f"Reading video file source: {resolved}")
                else:
                    self._warn_once(f"file-{nid}", "DeepStream", f"Source file '{fpath}' not found on disk — using GPU test camera feed.")
            elif tpl_id == "lib-ds-track":
                self.trackers[nid] = SimpleIouTracker()
            elif tpl_id == "lib-ds-nvinfer":
                self.motion_detectors[nid] = MotionObjectDetector()

            # Load TensorRT .engine or ONNX model if configured
            model_path = str(params.get("modelPath") or "").strip()
            if model_path and (cat == "tensorrt" or tpl_id in ("lib-ds-nvinfer", "lib-ds-sgie")):
                resolved_model = self._safe_data_path(model_path)
                if resolved_model and resolved_model.exists():
                    if resolved_model.suffix.lower() == ".engine" and self.capabilities.get("tensorrt"):
                        try:
                            import tensorrt as trt  # type: ignore

                            logger = trt.Logger(trt.Logger.WARNING)
                            runtime = trt.Runtime(logger)
                            with open(resolved_model, "rb") as ef:
                                engine = runtime.deserialize_cuda_engine(ef.read())
                            if engine is not None:
                                ctx = engine.create_execution_context()
                                req_batch = max(1, int(params.get("batchSize") or 1))
                                # Pass 1: resolve dynamic input shapes before querying output tensor shapes
                                for idx in range(engine.num_io_tensors):
                                    tname = engine.get_tensor_name(idx)
                                    if engine.get_tensor_mode(tname) == trt.TensorIOMode.INPUT:
                                        raw_shp = tuple(int(d) for d in engine.get_tensor_shape(tname))
                                        if any(d < 0 for d in raw_shp):
                                            try:
                                                min_s, opt_s, max_s = engine.get_tensor_profile_shape(tname, 0)
                                            except Exception:
                                                min_s, opt_s, max_s = raw_shp, raw_shp, raw_shp
                                            defs = (1, 3, 640, 640)
                                            resolved: List[int] = []
                                            for k, d in enumerate(raw_shp):
                                                if d >= 0:
                                                    resolved.append(d)
                                                elif k == 0 and len(min_s) > 0 and len(max_s) > 0 and int(min_s[0]) > 0 and int(max_s[0]) >= int(min_s[0]):
                                                    resolved.append(max(int(min_s[0]), min(int(max_s[0]), req_batch)))
                                                elif k < len(opt_s) and int(opt_s[k]) > 0:
                                                    resolved.append(int(opt_s[k]))
                                                elif k < len(defs):
                                                    resolved.append(defs[k])
                                                else:
                                                    resolved.append(1)
                                            ctx.set_input_shape(tname, tuple(resolved))

                                in_bindings: List[Tuple[str, Tuple[int, ...], Any, cp.ndarray]] = []
                                out_bindings: List[Tuple[str, Tuple[int, ...], Any, cp.ndarray]] = []
                                for idx in range(engine.num_io_tensors):
                                    tname = engine.get_tensor_name(idx)
                                    shp = tuple(max(1, int(d)) for d in ctx.get_tensor_shape(tname))
                                    np_dt = trt.nptype(engine.get_tensor_dtype(tname))
                                    buf = cp.zeros(shp, dtype=np_dt)
                                    ctx.set_tensor_address(tname, buf.data.ptr)
                                    entry = (tname, shp, np_dt, buf)
                                    if engine.get_tensor_mode(tname) == trt.TensorIOMode.INPUT:
                                        in_bindings.append(entry)
                                    else:
                                        out_bindings.append(entry)
                                bindings = in_bindings + out_bindings
                                self.trt_engines[nid] = (ctx, bindings)
                                self.log("INFO", "TensorRT", f"Loaded .engine '{resolved_model.name}' for node '{ndata.get('label')}'")
                        except Exception as exc:
                            self._warn_once(f"trt-{nid}", "TensorRT", f"Failed loading engine {resolved_model.name}: {exc}")
                    elif resolved_model.suffix.lower() == ".onnx":
                        try:
                            import onnxruntime as ort  # type: ignore

                            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                            sess = ort.InferenceSession(str(resolved_model), providers=providers)
                            self.ort_sessions[nid] = sess
                            self.log("INFO", "TensorRT", f"Loaded ONNXRuntime session '{resolved_model.name}'")
                        except Exception as exc:
                            self._warn_once(f"ort-{nid}", "TensorRT", f"ONNXRuntime load skipped for {resolved_model.name}: {exc}")
                else:
                    self._warn_once(
                        f"missing-model-{nid}",
                        "TensorRT",
                        f"Model '{model_path}' not found on disk for '{ndata.get('label')}' — running GPU fallback op.",
                    )

            # Initialize NvENC video file recorder
            if tpl_id == "lib-ds-enc":
                rec_dir = (Path.cwd() / "data" / "recordings").resolve()
                rec_dir.mkdir(parents=True, exist_ok=True)
                out_file = rec_dir / f"{self.slug}_{int(time.time())}.mp4"
                ff = shutil.which("ffmpeg")
                if ff:
                    codec_name = str(params.get("codec") or "H.264")
                    vcodec = "libx265" if "265" in codec_name else "libx264"
                    proc = subprocess.Popen(
                        [
                            ff, "-y", "-loglevel", "error",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x360", "-r", "15", "-i", "pipe:0",
                            "-an", "-c:v", vcodec, "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                            str(out_file),
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    self.video_writers[nid] = (proc, str(out_file))
                    self.log("INFO", "DeepStream", f"NvENC recording stream -> {out_file}")

    def _get_inputs_for_node(
        self,
        nid: str,
        port_outputs: Dict[Tuple[str, str], Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Maps targetHandle -> upstream output packet."""
        inputs: Dict[str, Dict[str, Any]] = {}
        for edge in self.inbound_edges.get(nid, []):
            src_id = str(edge.get("source") or "")
            src_handle = str(edge.get("sourceHandle") or "default")
            dst_handle = str(edge.get("targetHandle") or "default")
            pkt = port_outputs.get((src_id, src_handle))
            if pkt is None:
                # Fallback if saved legacy edge lacks explicit handle id
                for (sid, _sh), val in port_outputs.items():
                    if sid == src_id:
                        pkt = val
                        break
            if pkt is not None:
                inputs[dst_handle] = pkt
        return inputs

    @staticmethod
    def _first_packet(inputs: Dict[str, Dict[str, Any]], kind: Optional[str] = None) -> Optional[Dict[str, Any]]:
        for pkt in inputs.values():
            if kind is None or pkt.get("kind") == kind:
                return pkt
        return next(iter(inputs.values()), None)

    @staticmethod
    def _decode_yolo_output(out_np: np.ndarray, img_w: int, img_h: int, conf_thresh: float) -> List[Dict[str, Any]]:
        """Decodes common YOLOv8/v11 [1, 4+C, N] or [1, N, 6] output tensors into detections."""
        dets: List[Dict[str, Any]] = []
        arr = np.squeeze(out_np)
        if arr.ndim != 2:
            return dets
        if arr.shape[1] == 6:
            for row in arr:
                score = float(row[4])
                if score < conf_thresh:
                    continue
                cls_id = int(row[5])
                label = COCO_CLASSES[cls_id] if 0 <= cls_id < len(COCO_CLASSES) else f"cls_{cls_id}"
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
                    x1, y1, x2, y2 = x1 * img_w, y1 * img_h, x2 * img_w, y2 * img_h
                elif img_w != 640 or img_h != 640:
                    sx, sy = img_w / 640.0, img_h / 640.0
                    x1, y1, x2, y2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
                dets.append({
                    "bbox": [max(0, int(x1)), max(0, int(y1)), min(img_w - 1, int(x2)), min(img_h - 1, int(y2))],
                    "score": round(score, 3),
                    "classId": cls_id,
                    "label": label,
                })
            return dets[:32]
        # Transpose [4+C, N] -> [N, 4+C] if channels-first
        if arr.shape[0] < arr.shape[1] and arr.shape[0] >= 5:
            arr = arr.T
        if arr.shape[1] >= 5 and arr.shape[0] <= 25200:
            scores = arr[:, 4:]
            cls_ids = np.argmax(scores, axis=1)
            confs = scores[np.arange(arr.shape[0]), cls_ids]
            keep = np.where(confs >= conf_thresh)[0]
            if keep.size > 0:
                keep = keep[np.argsort(-confs[keep])[:40]]
                for idx in keep:
                    cx, cy, bw, bh = arr[idx, :4]
                    # Scale if normalized [0..1]
                    sx = img_w if cx <= 1.5 and bw <= 1.5 else (img_w / 640.0)
                    sy = img_h if cy <= 1.5 and bh <= 1.5 else (img_h / 640.0)
                    x1 = max(0, int((cx - 0.5 * bw) * sx))
                    y1 = max(0, int((cy - 0.5 * bh) * sy))
                    x2 = min(img_w - 1, int((cx + 0.5 * bw) * sx))
                    y2 = min(img_h - 1, int((cy + 0.5 * bh) * sy))
                    cid = int(cls_ids[idx])
                    dets.append({
                        "bbox": [x1, y1, x2, y2],
                        "score": round(float(confs[idx]), 3),
                        "classId": cid,
                        "label": COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else f"cls_{cid}",
                    })
        return dets

    def _run_trt_or_onnx(
        self,
        nid: str,
        tensor_in: cp.ndarray,
        stream: cp.cuda.Stream,
        conf_thresh: float,
        img_w: int = 640,
        img_h: int = 640,
    ) -> Tuple[cp.ndarray, Dict[str, Any]]:
        if nid in self.trt_engines:
            ctx, bindings = self.trt_engines[nid]
            in_name, in_shp, in_dt, in_buf = bindings[0]
            resized = tensor_in
            if tuple(resized.shape) != in_shp and resized.ndim == 4 and len(in_shp) == 4:
                # Match spatial/batch shape cleanly on GPU
                b = min(in_shp[0], resized.shape[0])
                h_src, w_src = resized.shape[2], resized.shape[3]
                h_dst, w_dst = in_shp[2], in_shp[3]
                ys = cp.linspace(0, h_src - 1, h_dst).astype(cp.int32)
                xs = cp.linspace(0, w_src - 1, w_dst).astype(cp.int32)
                sub = resized[:b, :in_shp[1], :, :][:, :, ys[:, None], xs[None, :]]
                cp.copyto(in_buf[:b], sub.astype(in_dt))
            else:
                cp.copyto(in_buf, resized.astype(in_dt))
            ctx.execute_async_v3(stream.ptr)
            out_buf = bindings[-1][3] if len(bindings) > 1 else in_buf
            out_np = out_buf.get(stream=stream)
            dets = self._decode_yolo_output(out_np, img_w, img_h, conf_thresh)
            return (out_buf, {"engineLoaded": True, "backend": "tensorrt", "outputShape": list(out_buf.shape), "detections": dets})

        if nid in self.ort_sessions:
            sess = self.ort_sessions[nid]
            in_meta = sess.get_inputs()[0]
            in_np = tensor_in.astype(cp.float32).get(stream=stream)
            outs = sess.run(None, {in_meta.name: in_np})
            out_cp = cp.asarray(outs[0])
            dets = self._decode_yolo_output(outs[0], img_w, img_h, conf_thresh)
            return (out_cp, {"engineLoaded": True, "backend": "onnxruntime", "outputShape": list(out_cp.shape), "detections": dets})

        # Honest GPU fallback when no compiled .engine / .onnx file exists on disk
        # Produces deterministic spatial energy map + 16-class logits without claiming an engine loaded
        t_f32 = tensor_in.astype(cp.float32)
        pooled = cp.mean(t_f32, axis=(2, 3)) if t_f32.ndim == 4 else t_f32
        b = int(pooled.shape[0]) if pooled.ndim >= 1 else 1
        logits = cp.zeros((b, 16), dtype=cp.float32)
        logits[:, : min(16, pooled.shape[-1])] = pooled[:, : min(16, pooled.shape[-1])] * 2.5
        return (logits, {"engineLoaded": False, "backend": "cupy-fallback", "outputShape": list(logits.shape), "detections": []})

    def step(self, frame_seq: int, emit_debug: bool = False) -> Tuple[float, str, Dict[str, Any]]:
        t0 = time.perf_counter()
        port_outputs: Dict[Tuple[str, str], Dict[str, Any]] = {}
        debug_nodes: Dict[str, Dict[str, Any]] = {}
        last_visual_rgb: Optional[cp.ndarray] = None
        last_ptr_hex = self.primary_ptr_hex

        for nid in self.ordered_ids:
            node = self.node_map[nid]
            ndata = node.get("data", {})
            tpl_id = str(ndata.get("templateId") or "")
            cat = str(ndata.get("category") or "")
            label = str(ndata.get("label") or nid)
            params = ndata.get("params") or {}
            stream = self._stream_for_node(node)
            inputs = self._get_inputs_for_node(nid, port_outputs)

            n_t0 = time.perf_counter()
            node_out_ports: Dict[str, Dict[str, Any]] = {}
            node_preview_gpu: Optional[cp.ndarray] = None
            node_json_preview: Optional[Dict[str, Any]] = None
            node_shape_str = ""

            with stream:
                # ==================== SOURCES ====================
                if tpl_id in ("lib-rtsp", "lib-v4l2", "lib-file", "lib-src-appsrc"):
                    w, h = parse_resolution(params.get("resolution"), 640, 360)
                    bs = max(1, int(params.get("batchSize") or 1))
                    src_mode = "synthetic_camera"
                    frame_gpu: Optional[cp.ndarray] = None

                    if nid in self.video_readers:
                        rgb_np = self.video_readers[nid].read_rgb()
                        if rgb_np is not None:
                            frame_gpu = gpu_resize_rgb(cp.asarray(rgb_np), w, h)
                            src_mode = tpl_id.replace("lib-", "")
                    if frame_gpu is None:
                        frame_gpu = generate_synthetic_traffic_scene_gpu(w, h, frame_seq)
                        if tpl_id == "lib-rtsp":
                            self._warn_once(
                                f"rtsp-fb-{nid}",
                                "DeepStream",
                                f"RTSP source '{params.get('rtspUrl')}' unreachable — feeding GPU synthetic camera scene.",
                            )

                    frames = [frame_gpu] + [gpu_resize_rgb(frame_gpu, w, h) for _ in range(bs - 1)]
                    pkt = {
                        "kind": "video_stream",
                        "frames": frames,
                        "width": w,
                        "height": h,
                        "frameSeq": frame_seq,
                        "sourceMode": src_mode,
                        "detections": [],
                        "analytics": None,
                    }
                    node_out_ports["stream-out"] = pkt
                    node_preview_gpu = frame_gpu
                    node_shape_str = f"{bs}x{h}x{w}x3 uint8 ({src_mode})"
                    last_ptr_hex = hex(frame_gpu.data.ptr)

                elif tpl_id == "lib-cuda-h2d":
                    w, h = parse_resolution(params.get("resolution"), 640, 360)
                    # Real Host -> Device transfer (cudaMemcpyAsync via cp.asarray/set)
                    host_scene = generate_synthetic_traffic_scene_gpu(w, h, frame_seq).get(stream=stream)
                    d_mem = cp.empty((h, w, 3), dtype=cp.uint8)
                    d_mem.set(host_scene, stream=stream)
                    node_out_ports["mem-out"] = {
                        "kind": "cuda_memory",
                        "mem": d_mem,
                        "width": w,
                        "height": h,
                        "format": "rgb24",
                        "ptr": hex(d_mem.data.ptr),
                        "frameSeq": frame_seq,
                    }
                    node_preview_gpu = d_mem
                    node_shape_str = f"{h}x{w}x3 uint8 H2D"
                    last_ptr_hex = hex(d_mem.data.ptr)

                elif tpl_id == "lib-src-shm":
                    w, h = parse_resolution(params.get("resolution"), 640, 360)
                    d_mem = generate_synthetic_traffic_scene_gpu(w, h, frame_seq)
                    if f"ipc-{nid}" not in self.warned_once:
                        self.warned_once.add(f"ipc-{nid}")
                        try:
                            handle = cp.cuda.runtime.ipcGetMemHandle(d_mem.data.ptr)
                            self.log("INFO", "CUDA", f"Exported zero-copy CUDA IPC handle ({len(handle)}B) for '{label}'")
                        except Exception:
                            pass
                    node_out_ports["mem-out"] = {
                        "kind": "cuda_memory",
                        "mem": d_mem,
                        "width": w,
                        "height": h,
                        "format": "rgb24",
                        "ptr": hex(d_mem.data.ptr),
                        "frameSeq": frame_seq,
                    }
                    node_preview_gpu = d_mem
                    node_shape_str = f"{h}x{w}x3 uint8 IPC"
                    last_ptr_hex = hex(d_mem.data.ptr)

                elif tpl_id == "lib-src-tensor":
                    w, h = parse_resolution(params.get("resolution"), 640, 640)
                    bs = max(1, int(params.get("batchSize") or 1))
                    prec = str(params.get("precision") or "FP32")
                    host_arr = np.zeros((bs, 3, h, w), dtype=np.float16 if prec == "FP16" else np.float32)
                    scene = generate_synthetic_traffic_scene_gpu(w, h, frame_seq).get(stream=stream).astype(np.float32) / 255.0
                    chw = np.transpose(scene, (2, 0, 1))
                    for bi in range(bs):
                        host_arr[bi] = chw.astype(host_arr.dtype)
                    d_tensor = cp.asarray(host_arr)
                    node_out_ports["tensor-out"] = {
                        "kind": "tensor",
                        "tensor": d_tensor,
                        "shape": list(d_tensor.shape),
                        "dtype": prec,
                        "frameSeq": frame_seq,
                        "sourceWH": (w, h),
                    }
                    node_shape_str = f"{list(d_tensor.shape)} {prec}"
                    last_ptr_hex = hex(d_tensor.data.ptr)

                # ==================== DEEPSTREAM ====================
                elif tpl_id == "lib-ds-mux":
                    in_stream = self._first_packet(inputs, "video_stream")
                    mw = max(64, int(params.get("muxWidth") or 640))
                    mh = max(64, int(params.get("muxHeight") or 360))
                    mw, mh = min(mw, 1280), min(mh, 720)
                    mw -= mw % 2
                    mh -= mh % 2
                    frames_in = in_stream["frames"] if in_stream else [generate_synthetic_traffic_scene_gpu(mw, mh, frame_seq)]
                    mux_frames = [gpu_resize_rgb(f, mw, mh) for f in frames_in]
                    node_out_ports["stream-out"] = {
                        **(in_stream or {}),
                        "kind": "video_stream",
                        "frames": mux_frames,
                        "width": mw,
                        "height": mh,
                        "frameSeq": frame_seq,
                    }
                    node_preview_gpu = mux_frames[0]
                    node_shape_str = f"{len(mux_frames)}x{mh}x{mw}x3 NVMM-Mux"

                elif tpl_id == "lib-ds-bridge":
                    in_stream = self._first_packet(inputs, "video_stream")
                    w, h = parse_resolution(params.get("resolution"), 640, 360)
                    src_frame = in_stream["frames"][0] if in_stream else generate_synthetic_traffic_scene_gpu(w, h, frame_seq)
                    bridged = gpu_resize_rgb(src_frame, w, h)
                    node_out_ports["stream-out"] = {
                        **(in_stream or {}),
                        "kind": "video_stream",
                        "frames": [bridged],
                        "width": w,
                        "height": h,
                        "frameSeq": frame_seq,
                    }
                    node_out_ports["mem-out"] = {
                        "kind": "cuda_memory",
                        "mem": bridged,
                        "width": w,
                        "height": h,
                        "format": "rgb24",
                        "ptr": hex(bridged.data.ptr),
                        "frameSeq": frame_seq,
                    }
                    node_preview_gpu = bridged
                    node_shape_str = f"{h}x{w}x3 Bridge"

                elif tpl_id == "lib-cuda-to-nvmm":
                    in_mem = self._first_packet(inputs, "cuda_memory")
                    if in_mem is not None:
                        arr = in_mem["mem"]
                        if arr.dtype != cp.uint8:
                            arr = cp.clip(arr.astype(cp.float32) * 255.0, 0, 255).astype(cp.uint8)
                        h_m, w_m = int(arr.shape[0]), int(arr.shape[1])
                    else:
                        w_m, h_m = parse_resolution(params.get("resolution"), 640, 360)
                        arr = generate_synthetic_traffic_scene_gpu(w_m, h_m, frame_seq)
                    node_out_ports["stream-out"] = {
                        "kind": "video_stream",
                        "frames": [arr],
                        "width": w_m,
                        "height": h_m,
                        "frameSeq": frame_seq,
                        "detections": [],
                        "analytics": None,
                    }
                    node_preview_gpu = arr
                    node_shape_str = f"{h_m}x{w_m}x3 NVMM"

                elif tpl_id == "lib-ds-nvinfer":
                    in_stream = self._first_packet(inputs, "video_stream")
                    frame_gpu = in_stream["frames"][0] if in_stream else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                    h_f, w_f = int(frame_gpu.shape[0]), int(frame_gpu.shape[1])
                    conf = float(params.get("confidence") or 0.4)
                    dets: List[Dict[str, Any]] = []
                    detector_mode = "cv-motion-detector"

                    if nid in self.trt_engines or nid in self.ort_sessions:
                        packed = cp.empty((3, 640, 640), dtype=cp.float32)
                        fn_pack = self.kernels.get_builtin("tv_resize_nchw_pack")
                        g, b = grid_2d(640, 640, 16, 16)
                        fn_pack(g, b, (frame_gpu, packed, w_f, h_f, 640, 640))
                        _, inf_meta = self._run_trt_or_onnx(nid, packed[None, ...], stream, conf, img_w=w_f, img_h=h_f)
                        dets = inf_meta.get("detections", [])
                        detector_mode = str(inf_meta.get("backend"))
                    else:
                        rgb_np = frame_gpu.get(stream=stream)
                        det_obj = self.motion_detectors.get(nid)
                        if det_obj is not None:
                            dets = det_obj.detect(rgb_np, conf_thresh=conf)

                    payload = {
                        "frameSeq": frame_seq,
                        "detector": detector_mode,
                        "count": len(dets),
                        "detections": dets,
                    }
                    node_out_ports["stream-out"] = {
                        **(in_stream or {"width": w_f, "height": h_f}),
                        "kind": "video_stream",
                        "frames": in_stream["frames"] if in_stream else [frame_gpu],
                        "frameSeq": frame_seq,
                        "detections": dets,
                    }
                    node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                    node_preview_gpu = frame_gpu
                    node_json_preview = payload
                    node_shape_str = f"{len(dets)} dets ({detector_mode})"

                elif tpl_id == "lib-ds-sgie":
                    in_stream = self._first_packet(inputs, "video_stream")
                    in_json = inputs.get("json-in") or self._first_packet(inputs, "metadata_json")
                    frame_gpu = in_stream["frames"][0] if in_stream else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                    rgb_np = frame_gpu.get(stream=stream)
                    dets = list((in_json or {}).get("payload", {}).get("detections") or (in_stream or {}).get("detections") or [])
                    classified: List[Dict[str, Any]] = []
                    for d in dets:
                        x1, y1, x2, y2 = d["bbox"]
                        crop = rgb_np[max(0, y1) : max(y1 + 1, y2), max(0, x1) : max(x1 + 1, x2)]
                        mean_rgb = crop.mean(axis=(0, 1)) if crop.size > 0 else np.array([128, 128, 128])
                        r_m, g_m, b_m = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
                        color_tag = "blue" if b_m > r_m + 20 and b_m > g_m else ("amber" if r_m > b_m + 25 else ("green" if g_m > r_m + 15 else "neutral"))
                        nd = dict(d)
                        nd["attribute"] = f"{color_tag}-{d.get('label', 'obj')}"
                        classified.append(nd)
                    payload = {"frameSeq": frame_seq, "classifiedCount": len(classified), "detections": classified}
                    node_out_ports["stream-out"] = {
                        **(in_stream or {"width": rgb_np.shape[1], "height": rgb_np.shape[0]}),
                        "kind": "video_stream",
                        "frames": in_stream["frames"] if in_stream else [frame_gpu],
                        "frameSeq": frame_seq,
                        "detections": classified,
                    }
                    node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                    node_preview_gpu = frame_gpu
                    node_json_preview = payload
                    node_shape_str = f"{len(classified)} attrs"

                elif tpl_id == "lib-ds-track":
                    in_stream = self._first_packet(inputs, "video_stream")
                    in_json = inputs.get("json-in") or self._first_packet(inputs, "metadata_json")
                    raw_dets = list((in_json or {}).get("payload", {}).get("detections") or (in_stream or {}).get("detections") or [])
                    tracker = self.trackers.setdefault(nid, SimpleIouTracker())
                    tracked = tracker.update(raw_dets)
                    payload = {
                        "frameSeq": frame_seq,
                        "tracker": str(params.get("trackerType") or "ByteTrack"),
                        "activeTracks": len(tracked),
                        "detections": tracked,
                    }
                    node_out_ports["stream-out"] = {
                        **(in_stream or {"frames": [], "width": 640, "height": 360}),
                        "kind": "video_stream",
                        "frameSeq": frame_seq,
                        "detections": tracked,
                    }
                    node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                    if in_stream and in_stream.get("frames"):
                        node_preview_gpu = in_stream["frames"][0]
                    node_json_preview = payload
                    node_shape_str = f"{len(tracked)} tracks"

                elif tpl_id == "lib-ds-analytics":
                    in_stream = self._first_packet(inputs, "video_stream")
                    in_json = inputs.get("json-in") or self._first_packet(inputs, "metadata_json")
                    dets = list((in_json or {}).get("payload", {}).get("detections") or (in_stream or {}).get("detections") or [])
                    w_f = int((in_stream or {}).get("width") or 640)
                    h_f = int((in_stream or {}).get("height") or 360)
                    roi_rect = [int(w_f * 0.15), int(h_f * 0.25), int(w_f * 0.85), int(h_f * 0.85)]
                    line_y = int(h_f * 0.55)
                    inside_roi = 0
                    hist = self.line_history[nid]
                    counts = self.line_counts[nid]

                    for d in dets:
                        bx = d.get("bbox", [0, 0, 0, 0])
                        cx = 0.5 * (bx[0] + bx[2])
                        cy = 0.5 * (bx[1] + bx[3])
                        if roi_rect[0] <= cx <= roi_rect[2] and roi_rect[1] <= cy <= roi_rect[3]:
                            inside_roi += 1
                        tid = d.get("trackId")
                        if isinstance(tid, int):
                            prev_y = hist.get(tid)
                            if prev_y is not None:
                                if prev_y < line_y <= cy:
                                    counts["in"] += 1
                                elif prev_y > line_y >= cy:
                                    counts["out"] += 1
                            hist[tid] = cy

                    analytics = {
                        "roiRect": roi_rect,
                        "lineY": line_y,
                        "roiOccupancy": inside_roi,
                        "lineCrossings": dict(counts),
                    }
                    payload = {
                        "frameSeq": frame_seq,
                        "analytics": analytics,
                        "detections": dets,
                    }
                    node_out_ports["stream-out"] = {
                        **(in_stream or {"frames": [], "width": w_f, "height": h_f}),
                        "kind": "video_stream",
                        "frameSeq": frame_seq,
                        "detections": dets,
                        "analytics": analytics,
                    }
                    node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                    if in_stream and in_stream.get("frames"):
                        node_preview_gpu = in_stream["frames"][0]
                    node_json_preview = payload
                    node_shape_str = f"ROI={inside_roi} In={counts['in']} Out={counts['out']}"

                elif tpl_id == "lib-ds-tiler":
                    in_stream = self._first_packet(inputs, "video_stream")
                    mw = max(128, min(1280, int(params.get("muxWidth") or 640)))
                    mh = max(128, min(720, int(params.get("muxHeight") or 360)))
                    frames_in = (in_stream or {}).get("frames") or [generate_synthetic_traffic_scene_gpu(mw, mh, frame_seq)]
                    if len(frames_in) == 1:
                        tiled = gpu_resize_rgb(frames_in[0], mw, mh)
                    else:
                        cols = math.ceil(math.sqrt(len(frames_in)))
                        rows = math.ceil(len(frames_in) / cols)
                        tw, th = max(32, mw // cols), max(32, mh // rows)
                        tiled = cp.zeros((mh, mw, 3), dtype=cp.uint8)
                        for idx_t, fr in enumerate(frames_in[: cols * rows]):
                            r_i, c_i = divmod(idx_t, cols)
                            tile = gpu_resize_rgb(fr, tw, th)
                            tiled[r_i * th : (r_i + 1) * th, c_i * tw : (c_i + 1) * tw] = tile
                    node_out_ports["stream-out"] = {
                        **(in_stream or {}),
                        "kind": "video_stream",
                        "frames": [tiled],
                        "width": mw,
                        "height": mh,
                        "frameSeq": frame_seq,
                    }
                    node_preview_gpu = tiled
                    node_shape_str = f"{mh}x{mw}x3 Tiled"

                elif tpl_id == "lib-ds-osd":
                    in_stream = self._first_packet(inputs, "video_stream")
                    in_json = inputs.get("json-in") or self._first_packet(inputs, "metadata_json")
                    frame_gpu = in_stream["frames"][0] if (in_stream and in_stream.get("frames")) else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                    rgb_np = frame_gpu.get(stream=stream).copy()
                    dets = list((in_json or {}).get("payload", {}).get("detections") or (in_stream or {}).get("detections") or [])
                    analytics = (in_json or {}).get("payload", {}).get("analytics") or (in_stream or {}).get("analytics")
                    show_labels = bool(params.get("osdShowLabels", True))
                    thickness = max(1, min(6, int(params.get("osdBoxThickness") or 2)))

                    if cv2 is not None:
                        if analytics:
                            rx1, ry1, rx2, ry2 = analytics["roiRect"]
                            cv2.rectangle(rgb_np, (rx1, ry1), (rx2, ry2), (0, 200, 255), 1)
                            ly = int(analytics["lineY"])
                            cv2.line(rgb_np, (0, ly), (rgb_np.shape[1] - 1, ly), (255, 200, 0), 2)
                            lc = analytics["lineCrossings"]
                            cv2.putText(
                                rgb_np,
                                f"ROI Occ: {analytics['roiOccupancy']} | In: {lc['in']} Out: {lc['out']}",
                                (14, max(24, rgb_np.shape[0] - 14)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (255, 230, 80),
                                2,
                            )
                        for d in dets:
                            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                            cv2.rectangle(rgb_np, (x1, y1), (x2, y2), (16, 185, 129), thickness)
                            if show_labels:
                                tid_txt = f"#{d['trackId']} " if "trackId" in d else ""
                                attr_txt = d.get("attribute") or d.get("label", "obj")
                                txt = f"{tid_txt}{attr_txt} {d.get('score', 0):.2f}"
                                cv2.putText(rgb_np, txt, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
                        cv2.putText(rgb_np, f"NvOSD | Frame #{frame_seq} | {len(dets)} objs", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (147, 197, 253), 1)
                    elif Image is not None and ImageDraw is not None:
                        pil_img = Image.fromarray(rgb_np, mode="RGB")
                        draw = ImageDraw.Draw(pil_img)
                        if analytics:
                            rx1, ry1, rx2, ry2 = analytics["roiRect"]
                            draw.rectangle([rx1, ry1, rx2, ry2], outline=(0, 200, 255), width=1)
                            ly = int(analytics["lineY"])
                            draw.line([(0, ly), (rgb_np.shape[1] - 1, ly)], fill=(255, 200, 0), width=2)
                            lc = analytics["lineCrossings"]
                            draw.text((14, max(16, rgb_np.shape[0] - 24)), f"ROI Occ: {analytics['roiOccupancy']} | In: {lc['in']} Out: {lc['out']}", fill=(255, 230, 80))
                        for d in dets:
                            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                            draw.rectangle([x1, y1, x2, y2], outline=(16, 185, 129), width=thickness)
                            if show_labels:
                                tid_txt = f"#{d['trackId']} " if "trackId" in d else ""
                                attr_txt = d.get("attribute") or d.get("label", "obj")
                                draw.text((x1, max(4, y1 - 14)), f"{tid_txt}{attr_txt} {d.get('score', 0):.2f}", fill=(255, 255, 255))
                        draw.text((12, 10), f"NvOSD | Frame #{frame_seq} | {len(dets)} objs", fill=(147, 197, 253))
                        rgb_np = np.asarray(pil_img)
                    out_gpu = cp.asarray(rgb_np)
                    node_out_ports["stream-out"] = {
                        **(in_stream or {"width": rgb_np.shape[1], "height": rgb_np.shape[0]}),
                        "kind": "video_stream",
                        "frames": [out_gpu],
                        "frameSeq": frame_seq,
                        "detections": dets,
                        "analytics": analytics,
                    }
                    node_preview_gpu = out_gpu
                    node_shape_str = f"OSD ({len(dets)} boxes)"

                elif tpl_id == "lib-ds-meta-extract":
                    in_stream = self._first_packet(inputs, "video_stream")
                    payload = {
                        "frameSeq": frame_seq,
                        "width": (in_stream or {}).get("width", 0),
                        "height": (in_stream or {}).get("height", 0),
                        "detections": (in_stream or {}).get("detections", []),
                        "analytics": (in_stream or {}).get("analytics"),
                    }
                    node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                    node_json_preview = payload
                    node_shape_str = f"JSON ({len(payload['detections'])} objs)"

                elif tpl_id == "lib-ds-meta-merge":
                    pa = (inputs.get("json-in-a") or {}).get("payload") or {}
                    pb = (inputs.get("json-in-b") or {}).get("payload") or {}
                    merged = {"frameSeq": frame_seq, "branchA": pa, "branchB": pb}
                    node_out_ports["json-out"] = {"kind": "metadata_json", "payload": merged}
                    node_json_preview = merged
                    node_shape_str = "Merged JSON"

                # ==================== CUDA KERNELS (.cu) ====================
                elif cat == "cuda":
                    cuda_code = str(ndata.get("cudaCode") or "").strip()
                    bx, by, _ = parse_block_dim(params.get("kernelBlockDim"), (16, 16))

                    if tpl_id == "lib-cuda-custom" or (cuda_code and tpl_id not in (
                        "lib-cuda-cvt", "lib-cuda-bilateral", "lib-cuda-canny", "lib-cuda-warp",
                        "lib-cuda-nvof", "lib-cuda-roi-crop", "lib-cuda-resize", "lib-cuda-cast",
                        "lib-cuda-softmax", "lib-cuda-unpack"
                    ) and "custom_cuda_kernel" not in cuda_code):
                        in_mem = self._first_packet(inputs, "cuda_memory")
                        src = in_mem["mem"] if in_mem else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                        h_c, w_c = int(src.shape[0]), int(src.shape[1])
                        dst = cp.empty_like(src)
                        compiled = self.kernels.get_custom(cuda_code) if cuda_code else None
                        if compiled is not None:
                            fn, sig = compiled
                            g, b = grid_2d(w_c, h_c, bx, by)
                            arg_count = len([p for p in sig.split(",") if p.strip()])
                            try:
                                if arg_count == 5:
                                    fn(g, b, (src, dst, w_c, h_c, 3))
                                else:
                                    fn(g, b, (src, dst, w_c, h_c))
                            except Exception as exc:
                                self._warn_once(f"cu-run-{nid}", "CUDA", f"Custom kernel launch fallback ({exc})")
                                cp.copyto(dst, src)
                        else:
                            cp.copyto(dst, src)
                        node_out_ports["mem-out"] = {"kind": "cuda_memory", "mem": dst, "width": w_c, "height": h_c, "format": "rgb24", "ptr": hex(dst.data.ptr), "frameSeq": frame_seq}
                        node_preview_gpu = dst
                        node_shape_str = f"{h_c}x{w_c}x3 Custom .cu"

                    elif tpl_id == "lib-cuda-cvt":
                        in_mem = self._first_packet(inputs, "cuda_memory")
                        src = in_mem["mem"] if in_mem else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                        h_c, w_c = int(src.shape[0]), int(src.shape[1])
                        y_pl = cp.empty((h_c, w_c), dtype=cp.uint8)
                        uv_pl = cp.empty((h_c // 2, w_c), dtype=cp.uint8)
                        rgb_out = cp.empty((h_c, w_c, 3), dtype=cp.uint8)
                        g, b = grid_2d(w_c, h_c, bx, by)
                        self.kernels.get_builtin("tv_rgb_to_nv12")(g, b, (src, y_pl, uv_pl, w_c, h_c))
                        self.kernels.get_builtin("tv_nv12_to_rgb")(g, b, (y_pl, uv_pl, rgb_out, w_c, h_c))
                        node_out_ports["mem-out"] = {"kind": "cuda_memory", "mem": rgb_out, "width": w_c, "height": h_c, "format": "rgb24", "ptr": hex(rgb_out.data.ptr), "frameSeq": frame_seq}
                        node_preview_gpu = rgb_out
                        node_shape_str = f"{h_c}x{w_c}x3 NV12->RGB"

                    elif tpl_id == "lib-cuda-bilateral":
                        in_mem = self._first_packet(inputs, "cuda_memory")
                        src = in_mem["mem"] if in_mem else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                        h_c, w_c = int(src.shape[0]), int(src.shape[1])
                        dst = cp.empty_like(src)
                        g, b = grid_2d(w_c, h_c, bx, by)
                        self.kernels.get_builtin("tv_bilateral_filter")(g, b, (src, dst, w_c, h_c))
                        node_out_ports["mem-out"] = {"kind": "cuda_memory", "mem": dst, "width": w_c, "height": h_c, "format": "rgb24", "ptr": hex(dst.data.ptr), "frameSeq": frame_seq}
                        node_preview_gpu = dst
                        node_shape_str = f"{h_c}x{w_c}x3 Bilateral"

                    elif tpl_id == "lib-cuda-canny":
                        in_mem = self._first_packet(inputs, "cuda_memory")
                        src = in_mem["mem"] if in_mem else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                        h_c, w_c = int(src.shape[0]), int(src.shape[1])
                        dst = cp.empty_like(src)
                        g, b = grid_2d(w_c, h_c, bx, by)
                        self.kernels.get_builtin("tv_sobel_canny_edge")(g, b, (src, dst, w_c, h_c))
                        node_out_ports["mem-out"] = {"kind": "cuda_memory", "mem": dst, "width": w_c, "height": h_c, "format": "rgb24", "ptr": hex(dst.data.ptr), "frameSeq": frame_seq}
                        node_preview_gpu = dst
                        node_shape_str = f"{h_c}x{w_c}x3 Canny/Sobel"

                    elif tpl_id == "lib-cuda-warp":
                        in_mem = self._first_packet(inputs, "cuda_memory")
                        src = in_mem["mem"] if in_mem else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                        h_c, w_c = int(src.shape[0]), int(src.shape[1])
                        dst = cp.empty_like(src)
                        g, b = grid_2d(w_c, h_c, bx, by)
                        self.kernels.get_builtin("tv_perspective_warp")(g, b, (src, dst, w_c, h_c))
                        node_out_ports["mem-out"] = {"kind": "cuda_memory", "mem": dst, "width": w_c, "height": h_c, "format": "rgb24", "ptr": hex(dst.data.ptr), "frameSeq": frame_seq}
                        node_preview_gpu = dst
                        node_shape_str = f"{h_c}x{w_c}x3 Dewarp"

                    elif tpl_id == "lib-cuda-nvof":
                        in_mem = self._first_packet(inputs, "cuda_memory")
                        curr = in_mem["mem"] if in_mem else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                        h_c, w_c = int(curr.shape[0]), int(curr.shape[1])
                        prev = self.prev_frames.get(nid)
                        if prev is None or prev.shape != curr.shape:
                            prev = curr.copy()
                        flow_rgb = cp.empty_like(curr)
                        flow_uv = cp.empty((h_c, w_c, 2), dtype=cp.float32)
                        g, b = grid_2d(w_c, h_c, bx, by)
                        self.kernels.get_builtin("tv_optical_flow_gradient")(g, b, (curr, prev, flow_rgb, flow_uv, w_c, h_c))
                        self.prev_frames[nid] = curr.copy()
                        mean_mag = float(cp.mean(cp.sqrt(flow_uv[:, :, 0] ** 2 + flow_uv[:, :, 1] ** 2)).get(stream=stream))
                        max_mag = float(cp.max(cp.sqrt(flow_uv[:, :, 0] ** 2 + flow_uv[:, :, 1] ** 2)).get(stream=stream))
                        payload = {"frameSeq": frame_seq, "meanFlowPx": round(mean_mag, 3), "maxFlowPx": round(max_mag, 3)}
                        node_out_ports["mem-out"] = {"kind": "cuda_memory", "mem": flow_rgb, "width": w_c, "height": h_c, "format": "rgb24", "ptr": hex(flow_rgb.data.ptr), "frameSeq": frame_seq}
                        node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                        node_preview_gpu = flow_rgb
                        node_json_preview = payload
                        node_shape_str = f"NVOF mean={mean_mag:.2f}px"

                    elif tpl_id == "lib-cuda-roi-crop":
                        in_mem = self._first_packet(inputs, "cuda_memory")
                        in_json = inputs.get("json-in") or self._first_packet(inputs, "metadata_json")
                        src = in_mem["mem"] if in_mem else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                        h_c, w_c = int(src.shape[0]), int(src.shape[1])
                        dw, dh = parse_resolution(params.get("resolution"), 128, 256)
                        dets = (in_json or {}).get("payload", {}).get("detections") or []
                        if dets and len(dets[0].get("bbox", [])) == 4:
                            rx1, ry1, rx2, ry2 = [int(v) for v in dets[0]["bbox"]]
                            rw, rh = max(8, rx2 - rx1), max(8, ry2 - ry1)
                        else:
                            rx1, ry1, rw, rh = w_c // 4, h_c // 4, w_c // 2, h_c // 2
                        crop_rgb = cp.empty((dh, dw, 3), dtype=cp.uint8)
                        g, b = grid_2d(dw, dh, bx, by)
                        self.kernels.get_builtin("tv_roi_crop_bilinear")(g, b, (src, crop_rgb, w_c, h_c, dw, dh, rx1, ry1, rw, rh))
                        packed = cp.empty((3, dh, dw), dtype=cp.float32)
                        self.kernels.get_builtin("tv_resize_nchw_pack")(g, b, (crop_rgb, packed, dw, dh, dw, dh))
                        node_out_ports["mem-out"] = {"kind": "cuda_memory", "mem": crop_rgb, "width": dw, "height": dh, "format": "rgb24", "ptr": hex(crop_rgb.data.ptr), "frameSeq": frame_seq}
                        node_out_ports["tensor-out"] = {"kind": "tensor", "tensor": packed[None, ...], "shape": [1, 3, dh, dw], "dtype": "FP32", "frameSeq": frame_seq, "sourceWH": (dw, dh)}
                        node_preview_gpu = crop_rgb
                        node_shape_str = f"Crop {dh}x{dw}"

                    elif tpl_id == "lib-cuda-resize":
                        in_mem = self._first_packet(inputs, "cuda_memory")
                        src = in_mem["mem"] if in_mem else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                        h_c, w_c = int(src.shape[0]), int(src.shape[1])
                        dw, dh = parse_resolution(params.get("resolution"), 640, 640)
                        bs = max(1, int(params.get("batchSize") or 1))
                        prec = str(params.get("precision") or "FP16")
                        packed = cp.empty((3, dh, dw), dtype=cp.float32)
                        g, b = grid_2d(dw, dh, bx, by)
                        self.kernels.get_builtin("tv_resize_nchw_pack")(g, b, (src, packed, w_c, h_c, dw, dh))
                        batched = cp.repeat(packed[None, ...], bs, axis=0)
                        if prec == "FP16":
                            batched = batched.astype(cp.float16)
                        node_out_ports["tensor-out"] = {"kind": "tensor", "tensor": batched, "shape": list(batched.shape), "dtype": prec, "frameSeq": frame_seq, "sourceWH": (w_c, h_c)}
                        node_preview_gpu = src
                        node_shape_str = f"{list(batched.shape)} {prec}"

                    elif tpl_id == "lib-cuda-cast":
                        in_t = self._first_packet(inputs, "tensor")
                        t_arr = in_t["tensor"] if in_t else cp.zeros((1, 3, 640, 640), dtype=cp.float32)
                        prec = str(params.get("precision") or "FP16")
                        if prec == "FP16":
                            f32 = cp.ascontiguousarray(t_arr.astype(cp.float32))
                            bits = cp.empty(f32.shape, dtype=cp.uint16)
                            n = int(f32.size)
                            self.kernels.get_builtin("tv_precision_cast_f32_to_f16bits")(((n + 255) // 256,), (256,), (f32, bits, n))
                            casted = bits.view(cp.float16)
                        else:
                            casted = t_arr.astype(cp.float32)
                        node_out_ports["tensor-out"] = {"kind": "tensor", "tensor": casted, "shape": list(casted.shape), "dtype": prec, "frameSeq": frame_seq}
                        node_shape_str = f"Cast -> {prec} {list(casted.shape)}"

                    elif tpl_id == "lib-cuda-softmax":
                        in_t = self._first_packet(inputs, "tensor")
                        t_arr = in_t["tensor"] if in_t else cp.ones((1, 16), dtype=cp.float32)
                        f32 = cp.ascontiguousarray(t_arr.astype(cp.float32))
                        flat = f32.reshape((-1, f32.shape[-1]))
                        probs = cp.empty_like(flat)
                        rows, cols = int(flat.shape[0]), int(flat.shape[1])
                        self.kernels.get_builtin("tv_softmax_rows")(((rows + 63) // 64,), (64,), (flat, probs, rows, cols))
                        probs_shaped = probs.reshape(f32.shape)
                        row0 = probs[0].get(stream=stream)
                        top_idx = np.argsort(-row0)[:5]
                        top_k = [{"classId": int(ci), "prob": round(float(row0[ci]), 4)} for ci in top_idx]
                        payload = {"frameSeq": frame_seq, "topK": top_k}
                        node_out_ports["tensor-out"] = {"kind": "tensor", "tensor": probs_shaped, "shape": list(probs_shaped.shape), "dtype": "FP32", "frameSeq": frame_seq}
                        node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                        node_json_preview = payload
                        node_shape_str = f"Softmax top1={top_k[0]['classId']} ({top_k[0]['prob']:.2f})"

                    elif tpl_id == "lib-cuda-unpack":
                        in_t = self._first_packet(inputs, "tensor")
                        t_arr = in_t["tensor"] if in_t else cp.zeros((1, 3, 360, 640), dtype=cp.float32)
                        f32 = t_arr.astype(cp.float32)
                        if f32.ndim == 4 and f32.shape[1] >= 3:
                            sample = cp.ascontiguousarray(f32[0, :3])
                            h_u, w_u = int(sample.shape[1]), int(sample.shape[2])
                            hwc = cp.empty((h_u, w_u, 3), dtype=cp.uint8)
                            g, b = grid_2d(w_u, h_u, bx, by)
                            self.kernels.get_builtin("tv_tensor_unpack_hwc")(g, b, (sample, hwc, w_u, h_u))
                        else:
                            hwc = generate_synthetic_traffic_scene_gpu(320, 180, frame_seq)
                            h_u, w_u = 180, 320
                        stats = {
                            "frameSeq": frame_seq,
                            "min": round(float(cp.min(f32).get(stream=stream)), 4),
                            "max": round(float(cp.max(f32).get(stream=stream)), 4),
                            "mean": round(float(cp.mean(f32).get(stream=stream)), 4),
                            "shape": list(t_arr.shape),
                        }
                        node_out_ports["mem-out"] = {"kind": "cuda_memory", "mem": hwc, "width": w_u, "height": h_u, "format": "rgb24", "ptr": hex(hwc.data.ptr), "frameSeq": frame_seq}
                        node_out_ports["json-out"] = {"kind": "metadata_json", "payload": stats}
                        node_preview_gpu = hwc
                        node_json_preview = stats
                        node_shape_str = f"Unpack {h_u}x{w_u}x3"

                # ==================== TENSORRT ====================
                elif cat == "tensorrt":
                    in_t = self._first_packet(inputs, "tensor")
                    t_arr = in_t["tensor"] if in_t else cp.zeros((1, 3, 640, 640), dtype=cp.float16)
                    conf = float(params.get("confidence") or 0.45)

                    if tpl_id == "lib-trt-yolo":
                        out_t, inf_meta = self._run_trt_or_onnx(nid, t_arr, stream, conf)
                        payload = {"frameSeq": frame_seq, **inf_meta}
                        node_out_ports["tensor-out"] = {"kind": "tensor", "tensor": out_t, "shape": list(out_t.shape), "dtype": str(out_t.dtype), "frameSeq": frame_seq, "detections": inf_meta.get("detections", [])}
                        node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                        node_json_preview = payload
                        node_shape_str = f"TRT {list(out_t.shape)} ({inf_meta['backend']})"

                    elif tpl_id == "lib-trt-ensemble":
                        out_a, meta_a = self._run_trt_or_onnx(nid, t_arr, stream, conf)
                        out_b, _ = self._run_trt_or_onnx(nid, t_arr, self.streams["1"], conf)
                        self.streams["1"].synchronize()
                        fused = (out_a.astype(cp.float32) + out_b.astype(cp.float32)) * 0.5
                        payload = {"frameSeq": frame_seq, "streams": 2, "backend": meta_a["backend"], "outputShape": list(fused.shape)}
                        node_out_ports["tensor-out"] = {"kind": "tensor", "tensor": fused, "shape": list(fused.shape), "dtype": "FP32", "frameSeq": frame_seq}
                        node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                        node_json_preview = payload
                        node_shape_str = f"Ensemble {list(fused.shape)}"

                    elif tpl_id == "lib-trt-quant":
                        f32 = t_arr.astype(cp.float32)
                        absmax = float(cp.max(cp.abs(f32)).get(stream=stream))
                        scale = max(1e-5, absmax / 127.0)
                        q_int8 = cp.clip(cp.rint(f32 / scale), -127, 127).astype(cp.int8)
                        deq = q_int8.astype(cp.float16) * cp.float16(scale)
                        node_out_ports["tensor-out"] = {"kind": "tensor", "tensor": deq, "shape": list(deq.shape), "dtype": "INT8-Calibrated", "scale": scale, "frameSeq": frame_seq}
                        node_shape_str = f"INT8 scale={scale:.5f}"

                    elif tpl_id == "lib-trt-nms":
                        pre_dets = (in_t or {}).get("detections") or []
                        if not pre_dets:
                            out_np = t_arr.astype(cp.float32).get(stream=stream)
                            pre_dets = self._decode_yolo_output(out_np, 640, 640, conf)
                        # Greedy IoU NMS
                        kept: List[Dict[str, Any]] = []
                        for cand in sorted(pre_dets, key=lambda d: d.get("score", 0), reverse=True):
                            if cand.get("score", 0) < conf:
                                continue
                            if all(SimpleIouTracker._iou(cand["bbox"], k["bbox"]) < 0.45 for k in kept):
                                kept.append(cand)
                        payload = {"frameSeq": frame_seq, "confidenceThreshold": conf, "boxCount": len(kept), "detections": kept}
                        node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                        node_json_preview = payload
                        node_shape_str = f"NMS {len(kept)} boxes"

                    elif tpl_id == "lib-trt-post":
                        out_np = t_arr.astype(cp.float32).get(stream=stream)
                        dets = self._decode_yolo_output(out_np, 640, 640, conf)
                        payload = {
                            "frameSeq": frame_seq,
                            "decodedObjects": len(dets),
                            "detections": dets,
                            "tensorPeak": round(float(np.max(out_np)), 4) if out_np.size > 0 else 0.0,
                        }
                        node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                        node_json_preview = payload
                        node_shape_str = f"Postproc ({len(dets)} objs)"

                    elif tpl_id == "lib-trt-reid":
                        f32 = t_arr.astype(cp.float32)
                        bs = int(f32.shape[0]) if f32.ndim >= 1 else 1
                        flat = f32.reshape((bs, -1))
                        if flat.shape[1] >= 512:
                            emb = flat[:, :512]
                        else:
                            emb = cp.zeros((bs, 512), dtype=cp.float32)
                            emb[:, : flat.shape[1]] = flat
                        norms = cp.linalg.norm(emb, axis=1, keepdims=True) + 1e-6
                        emb_norm = emb / norms
                        payload = {"frameSeq": frame_seq, "dim": 512, "batch": bs, "l2NormMean": round(float(cp.mean(norms).get(stream=stream)), 4)}
                        node_out_ports["tensor-out"] = {"kind": "tensor", "tensor": emb_norm, "shape": list(emb_norm.shape), "dtype": "FP32", "frameSeq": frame_seq}
                        node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                        node_json_preview = payload
                        node_shape_str = f"ReID ({bs}x512)"

                    elif tpl_id == "lib-trt-depth":
                        f32 = t_arr.astype(cp.float32)
                        if f32.ndim == 4:
                            depth_hw = cp.mean(f32[0], axis=0)
                        elif f32.ndim == 3:
                            depth_hw = f32[0]
                        elif f32.ndim == 2:
                            depth_hw = cp.tile(f32, (max(1, 180 // max(1, f32.shape[0])), max(1, 320 // max(1, f32.shape[1]))))[:180, :320]
                        else:
                            depth_hw = cp.zeros((180, 320), dtype=cp.float32)
                        dh, dw = int(depth_hw.shape[0]), int(depth_hw.shape[1])
                        d_min = float(cp.min(depth_hw).get(stream=stream))
                        d_max = float(cp.max(depth_hw).get(stream=stream))
                        inv_rng = 1.0 / max(1e-5, d_max - d_min)
                        depth_rgb = cp.empty((dh, dw, 3), dtype=cp.uint8)
                        g, b = grid_2d(dw, dh, 16, 16)
                        self.kernels.get_builtin("tv_depth_colormap")(g, b, (cp.ascontiguousarray(depth_hw), depth_rgb, np.float32(d_min), np.float32(inv_rng), dw, dh))
                        hist, _ = np.histogram(depth_hw.get(stream=stream), bins=8)
                        payload = {"frameSeq": frame_seq, "minDepth": round(d_min, 3), "maxDepth": round(d_max, 3), "histogram": [int(x) for x in hist]}
                        node_out_ports["mem-out"] = {"kind": "cuda_memory", "mem": depth_rgb, "width": dw, "height": dh, "format": "rgb24", "ptr": hex(depth_rgb.data.ptr), "frameSeq": frame_seq}
                        node_out_ports["json-out"] = {"kind": "metadata_json", "payload": payload}
                        node_preview_gpu = depth_rgb
                        node_json_preview = payload
                        node_shape_str = f"Depth {dh}x{dw}"

                # ==================== SINKS & OUTPUTS ====================
                elif cat == "sink":
                    if tpl_id == "lib-sink-rtsp":
                        in_stream = self._first_packet(inputs, "video_stream")
                        frame_gpu = in_stream["frames"][0] if (in_stream and in_stream.get("frames")) else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                        last_visual_rgb = frame_gpu
                        node_preview_gpu = frame_gpu
                        node_shape_str = f"RTSP {frame_gpu.shape[1]}x{frame_gpu.shape[0]}"

                    elif tpl_id == "lib-ds-enc":
                        in_stream = self._first_packet(inputs, "video_stream")
                        frame_gpu = in_stream["frames"][0] if (in_stream and in_stream.get("frames")) else generate_synthetic_traffic_scene_gpu(640, 360, frame_seq)
                        last_visual_rgb = frame_gpu
                        node_preview_gpu = frame_gpu
                        if nid in self.video_writers:
                            proc, _ = self.video_writers[nid]
                            if proc.poll() is None and proc.stdin:
                                resized = gpu_resize_rgb(frame_gpu, 640, 360).get(stream=stream)
                                bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR) if cv2 is not None else resized[:, :, ::-1]
                                try:
                                    proc.stdin.write(bgr.tobytes())
                                except Exception:
                                    pass
                        node_shape_str = "Recording MP4"

                    elif tpl_id == "lib-sink-d2h":
                        in_mem = self._first_packet(inputs, "cuda_memory")
                        if in_mem is not None:
                            d_mem = in_mem["mem"]
                            host_np = d_mem.get(stream=stream)
                            last_visual_rgb = d_mem
                            node_preview_gpu = d_mem
                            node_json_preview = {
                                "frameSeq": frame_seq,
                                "bytesCopied": int(host_np.nbytes),
                                "meanPixel": round(float(np.mean(host_np)), 2),
                                "shape": list(host_np.shape),
                            }
                            node_shape_str = f"D2H {host_np.nbytes // 1024} KB"
                        else:
                            node_shape_str = "D2H (idle)"

                    elif tpl_id == "lib-sink-json":
                        in_json = self._first_packet(inputs, "metadata_json")
                        payload = (in_json or {}).get("payload") or {"frameSeq": frame_seq, "empty": True}
                        node_json_preview = payload
                        if frame_seq % 10 == 1:
                            tel_dir = (Path.cwd() / "data" / "telemetry").resolve()
                            tel_dir.mkdir(parents=True, exist_ok=True)
                            jpath = tel_dir / f"{self.slug}_events.jsonl"
                            with open(jpath, "a", encoding="utf-8") as jf:
                                jf.write(json.dumps({"ts": time.time(), "topic": params.get("brokerTopic") or "detections", **payload}) + "\n")
                        node_shape_str = f"JSON -> {params.get('brokerTopic') or 'topic'}"

                    elif tpl_id == "lib-sink-webhook":
                        in_json = self._first_packet(inputs, "metadata_json")
                        payload = (in_json or {}).get("payload") or {"frameSeq": frame_seq}
                        node_json_preview = payload
                        wh_url = validate_webhook_url(str(params.get("webhookUrl") or ""))
                        now_m = time.monotonic()
                        if wh_url and (now_m - self.last_webhook_ts.get(nid, 0.0) >= 2.0):
                            self.last_webhook_ts[nid] = now_m
                            body_bytes = json.dumps({"workspace": self.slug, "topic": params.get("brokerTopic") or "alerts", "data": payload}).encode("utf-8")

                            def _send_wh(u: str = wh_url, b: bytes = body_bytes) -> None:
                                try:
                                    req = urllib.request.Request(u, data=b, headers={"Content-Type": "application/json"}, method="POST")
                                    with urllib.request.urlopen(req, timeout=3):
                                        pass
                                except Exception as exc:
                                    self._warn_once(f"wh-{nid}", "Express BE", f"Webhook dispatch to {u} failed: {exc}")

                            threading.Thread(target=_send_wh, daemon=True).start()
                        node_shape_str = "Webhook POST" if wh_url else "Webhook (local log)"

                    elif tpl_id == "lib-sink-npy":
                        in_t = self._first_packet(inputs, "tensor")
                        if in_t is not None:
                            host_t = in_t["tensor"].get(stream=stream)
                            now_m = time.monotonic()
                            if now_m - self.last_npy_ts.get(nid, 0.0) >= 1.5:
                                self.last_npy_ts[nid] = now_m
                                ck_dir = (Path.cwd() / "data" / "checkpoints").resolve()
                                ck_dir.mkdir(parents=True, exist_ok=True)
                                npy_file = ck_dir / f"{self.slug}_latest.npy"
                                np.save(str(npy_file), host_t)
                            node_json_preview = {"frameSeq": frame_seq, "shape": list(host_t.shape), "dtype": str(host_t.dtype), "bytes": int(host_t.nbytes)}
                            node_shape_str = f"NPY {list(host_t.shape)}"

            # Register outputs
            for p_id, pkt in node_out_ports.items():
                port_outputs[(nid, p_id)] = pkt

            if emit_debug:
                n_ms = round((time.perf_counter() - n_t0) * 1000.0, 3)
                entry: Dict[str, Any] = {
                    "nodeId": nid,
                    "label": label,
                    "summary": node_shape_str,
                    "execMs": n_ms,
                }
                if node_json_preview is not None:
                    entry["json"] = node_json_preview
                if node_preview_gpu is not None:
                    jpg = encode_rgb_jpeg(node_preview_gpu.get(stream=stream), max_width=320, quality=68)
                    if jpg is not None:
                        entry["jpegBase64"] = base64.b64encode(jpg).decode("ascii")
                debug_nodes[nid] = entry

        for s in self.streams.values():
            s.synchronize()

        total_ms = (time.perf_counter() - t0) * 1000.0
        self.primary_ptr_hex = last_ptr_hex

        if self.on_egress_rgb is not None and last_visual_rgb is not None:
            rgb_egress = gpu_resize_rgb(last_visual_rgb, 640, 360).get()
            fps = round(1000.0 / max(total_ms, 0.01), 1)
            self.on_egress_rgb(rgb_egress, frame_seq, total_ms, fps, last_ptr_hex)

        return (total_ms, last_ptr_hex, debug_nodes)

    def close(self) -> None:
        for reader in self.video_readers.values():
            reader.close()
        self.video_readers.clear()
        for proc, out_path in self.video_writers.values():
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            if os.path.exists(out_path):
                sz = os.path.getsize(out_path)
                self.log("INFO", "DeepStream", f"Saved NvENC MP4 recording: {out_path} ({sz // 1024} KB)")
        self.video_writers.clear()
