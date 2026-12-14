"""AVA Ask Core: Zero-Idle-Token Local Memory + On-Demand Q&A with Automatic pull_crop / pull_g3.

Design:
- Watches ONE chosen Windows window strictly locally (0 cloud tokens while idle!).
- Maintains a bounded timeline of up to 6 recent distinct snapshots (pinned in AVARuntime's
  <=16 MiB compressed JPEG 90 4:4:4 Ring Buffer; sensitive login/payment pages are blocked!).
- Only calls the cloud VLM when the user actually asks a question:
  * Turn 1 sends compact 768px overview (~340 img tokens) + clean page timeline (+ previous
    distinct page if the user mentions 刚才/上一页/之前/前面).
  * If the model replies with a structured pull request (pull_crop=[x1,y1,x2,y2] or pull_g3=true),
    AVA immediately fetches native-resolution crop or 3-frame storyboard from the EXACT pinned
    source_frame_id in RAM (0 disk writes!) and runs Turn 2 automatically.
- Uses cancelable daemon HTTP threads so closing the app exits cleanly in <150ms even if the
  cloud server hangs.
"""
from collections import deque
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import threading
import time
import urllib.request
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from ava_core import (
    RequestContext,
    AVARuntime,
    TransportCancelledError,
    as_cancellable_transport,
    encode_jpeg_b64,
    triple_lock_diff,
)
from ava_desktop_watch import load_saved_bailian

BASE_DIR = Path(__file__).resolve().parent
ASK_LOGS_DIR = BASE_DIR / "ask_logs"


PREV_PAGE_HINTS = ("刚才", "上一页", "上一个", "之前", "前面", "刚才那个", "上一张", "刚刚")
RELOOK_HINTS = ("放大", "重看", "重新看", "再看一眼", "小字", "右上角", "右下角", "左上角", "左下角", "截图", "另一处", "细节")
SMALL_WIN_MAX_W = 1280
SMALL_WIN_MAX_H = 960


@dataclass
class PageMemoryEntry:
    frame_id: str
    timestamp_ms: int
    window_title: str
    clock_str: str
    session_id: str = ""
    privacy_epoch: int = 0
    window_id: str = ""
    source_sig: Tuple[Any, ...] = ()


PLAIN_TEXT_MATH_RULE = (
    "【排版规范】你的回答显示在不支持 LaTeX 渲染的纯文本桌面窗口里。"
    "涉及数学公式时，请一律用人类一眼能看懂的纯文本符号排版"
    "（例如 `lim(x→+∞) x[(x+2)ln(x+2) - 2(x+1)ln(x+1) + xlnx] = 1`、`f'(ξ) = ln(1 + 1/ξ)`、`x < ξ < x+1`），"
    "严禁输出 `$$`、`\\[`、`\\left[`、`\\frac` 等未渲染的 LaTeX 源码（除非用户明确要求给 LaTeX 代码）。"
    "表达简洁清晰，不要反复抄写同一个公式。"
)

ASK_SYSTEM_PROMPT = (
    "你是挂在 AVA 本地视觉外设上的「免截屏随身问答助手」。\n"
    "1. 首轮发给你的是 768px 低清目录图（且可能带有软件边框/留白），只用于定位内容位置。\n"
    "2. 凡是用户询问画面中的**数学公式、题目与解析、代码、表格、数字或小字正文**，**必须先调用 `pull_crop` 工具**把目标题目/文字块完整框出来（宁可框略大一点，把整道题全包进去），拿到本机原图高清裁片后再作答！严禁在低清图上硬猜或脑补。\n"
    "3. 只有非常宏观的问题（如「这是什么软件」「大概是什么页面」）才直接回答。\n"
    "4. " + PLAIN_TEXT_MATH_RULE
)

TURN2_SYSTEM_PROMPT = (
    "你是 AVA 免截屏随身问答助手。下面这张图是本机清晰原图（或局部高清裁片 / 3 帧过程图）。\n"
    "请严格逐字依据图片内容用精炼中文回答用户问题：\n"
    "- 数学公式/代码请先准确还原内容，再简明概括思路，绝不脱离图片凭记忆篡改项或系数；\n"
    "- 若画面偏了或没包全，请如实说明目前看到了什么、缺了哪部分；\n"
    "- " + PLAIN_TEXT_MATH_RULE
)

FOLLOWUP_SYSTEM_PROMPT = (
    "你是 AVA 免截屏随身问答助手。AVA 已在本地核实：当前画面与上一轮完全静止未变，为省流量与 Token 已跳过重复传图。\n"
    "请直接基于上方「上一轮已识别的完整前情」回答用户的追问（如改写格式、解释某一步、总结要点）。\n"
    "重要兜底：如果用户问到了画面里上一轮完全没提过的新细节、必须重新看图才能回答，请只回复 `[NEED_VISION]`（不要附加其他字），AVA 会立刻自动补发画面给你。\n"
    + PLAIN_TEXT_MATH_RULE
)

AVA_ASK_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "pull_crop",
            "description": (
                "从本机保存的高清原图中无损裁切指定区域。凡是用户询问数学公式、题目、代码、表格、数字或密集小字，"
                "必须先调用此工具把目标内容完整框出来再回答。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "frame_id": {
                        "type": "string",
                        "description": "要裁切的图片 frame_id（从提示词附带图片列表中取，默认当前最新帧）",
                    },
                    "box": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "0~1 归一化矩形框 [x1, y1, x2, y2]（左、上、右、下）。请把整道题/目标段落完整包住，宁宽勿窄。",
                    },
                    "reason": {
                        "type": "string",
                        "description": "需要放大看清什么内容",
                    },
                },
                "required": ["box", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pull_g3",
            "description": "回捞指定 frame_id 前后的 3 帧动作变化拼图，仅当用户询问刚才发生了什么动作/变化过程时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "frame_id": {"type": "string", "description": "目标图片 frame_id"},
                    "reason": {"type": "string", "description": "需要看清什么动作变化"},
                },
                "required": ["frame_id", "reason"],
            },
        },
    },
]


def cancelable_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    sys_prompt: str,
    user_text: str,
    b64_images: List[str],
    max_tokens: int = 800,
    timeout: int = 25,
    cancel_event: Optional[threading.Event] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    send_gate: Optional[Callable[[], Tuple[bool, str]]] = None,
    epoch_cancel_event: Optional[threading.Event] = None,
    transport_fn: Optional[Any] = None,
    _pre_send_hook: Optional[Callable[[], None]] = None,
    runtime: Optional[AVARuntime] = None,
    session_id: Optional[str] = None,
    privacy_epoch: Optional[int] = None,
    request_context: Optional[RequestContext] = None,
    reservation_id: Optional[str] = None,
    evidence: tuple = (),
) -> Dict[str, Any]:
    """Execute chat completion over a privacy-synchronized cancellable HTTP transport.

    Synchronization invariant:
    - When `runtime` is provided, privacy verification and `transport.accept(req, timeout)` execute
      atomically inside `runtime.accept_transport_request(...)` under `runtime._lock`.
    - Requests rejected before acceptance NEVER reach the transport (`accept_count == 0`).
    - Requests already accepted are registered in `runtime._inflight_transports`, so any privacy
      block or user cancel immediately calls `tx.cancel()` to close the underlying HTTP socket.
    """
    content: List[Dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}}
        for b in b64_images
    ]
    content.append({"type": "text", "text": user_text})
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": content},
        ],
    }
    _low_url = (base_url or "").lower()
    _low_model = (model or "").lower()
    if "aliyuncs.com" in _low_url or "dashscope" in _low_url or "qwen" in _low_model:
        payload["enable_thinking"] = False
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    tx_id: Optional[str] = None
    if runtime is not None and session_id is not None and privacy_epoch is not None:
        ok_acc, err_acc, tx_id, tx = runtime.accept_transport_request(
            session_id,
            privacy_epoch,
            transport_fn,
            req,
            timeout=timeout,
            require_healthy_stream=bool(b64_images),
            _pre_accept_hook=_pre_send_hook,
            request_context=request_context, reservation_id=reservation_id, evidence=evidence,
        )
        if not ok_acc or tx is None:
            if err_acc.startswith("capture_stream_unhealthy"):
                return {
                    "ok": False,
                    "aborted_before_send": True,
                    "stream_unhealthy_aborted": True,
                    "error": err_acc,
                    "ms": round((time.perf_counter() - t0) * 1000, 1),
                }
            return {
                "ok": False,
                "privacy_aborted_before_send": True,
                "request_status": err_acc,
                "error": f"privacy_aborted_before_send({err_acc})",
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            }
    else:
        if _pre_send_hook is not None:
            _pre_send_hook()
        if send_gate is not None:
            ok_fast, err_fast = send_gate()
            if not ok_fast:
                return {"ok": False, "privacy_aborted_before_send": True, "error": f"privacy_aborted_before_send({err_fast})", "ms": 0.0}
        if epoch_cancel_event is not None and epoch_cancel_event.is_set():
            return {"ok": False, "privacy_aborted_before_send": True, "error": "privacy_aborted_before_send(privacy_epoch_changed)", "ms": 0.0}
        tx = as_cancellable_transport(transport_fn).accept(req, timeout)

    box: Dict[str, Any] = {"body": None, "err": None, "cancelled_tx": False}
    done = threading.Event()

    def _run():
        try:
            raw_bytes = runtime.execute_transport_request(tx_id) if tx_id is not None else tx.execute()
            text_resp = raw_bytes.decode("utf-8") if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
            box["body"] = json.loads(text_resp)
        except TransportCancelledError as exc:
            box["cancelled_tx"] = True
            box["aborted"] = str(exc) if not exc.sent else None
        except Exception as exc:
            box["err"] = exc
        finally:
            if runtime is not None and tx_id is not None:
                runtime.release_transport_request(tx_id)
            done.set()

    th = threading.Thread(target=_run, daemon=True)
    try:
        th.start()
    except RuntimeError:
        if runtime is not None and tx_id is not None:
            runtime.release_transport_request(tx_id)
        tx.cancel()
        return {"ok": False, "privacy_aborted_before_send": True, "request_status": "transport_unavailable",
                "error": "transport_unavailable", "ms": 0.0}
    while not done.wait(timeout=0.05):
        if cancel_event is not None and cancel_event.is_set():
            try:
                tx.cancel()
            except Exception:
                pass
            done.wait(timeout=0.2)
            return {"ok": False, "cancelled": True, "error": "cancelled_by_user", "ms": round((time.perf_counter() - t0) * 1000, 1)}
        if epoch_cancel_event is not None and epoch_cancel_event.is_set():
            try:
                tx.cancel()
            except Exception:
                pass
            done.wait(timeout=0.2)
            return {
                "ok": False,
                "privacy_discarded": True,
                "transport_cancelled_in_flight": True,
                "error": "privacy_cancelled_in_flight",
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            }

    ms = round((time.perf_counter() - t0) * 1000, 1)
    if box["cancelled_tx"]:
        if box.get("aborted") is not None:
            return {"ok": False, "privacy_aborted_before_send": True, "request_status": box["aborted"],
                    "error": f"privacy_aborted_before_send({box['aborted']})", "ms": ms}
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "cancelled": True, "error": "cancelled_by_user", "ms": ms}
        return {
            "ok": False,
            "privacy_discarded": True,
            "transport_cancelled_in_flight": True,
            "error": "privacy_cancelled_in_flight",
            "ms": ms,
        }
    if box["err"] is not None:
        return {"ok": False, "error": str(box["err"]), "ms": ms}
    try:
        body = box["body"]
        msg = body["choices"][0]["message"]
        reply = (msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls") or []
        usage = body.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        out = int(usage.get("completion_tokens") or 0)
        total_reported = usage.get("total_tokens")
        if total_reported is None and usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
            total_reported = pt + out
        tot = int(total_reported or 0)
        det = usage.get("prompt_tokens_details") or {}
        img_t = int(det.get("image_tokens") or 0)
        txt_t = int(det.get("text_tokens") or max(0, pt - img_t))
        cached_t = int(det.get("cached_tokens") or 0)
        return {
            "ok": True,
            "reply": reply,
            "tool_calls": tool_calls,
            "ms": ms,
            "tokens": {"total": tot, "img": img_t, "txt": txt_t, "out": out, "cached": cached_t, "usage_reported": total_reported is not None},
        }
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return {"ok": False, "error": "invalid_cloud_response", "ms": ms}


def parse_tool_request(text: str) -> Optional[Dict[str, Any]]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        for part in raw.split("```"):
            p = part.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{"):
                raw = p
                break
    if not (raw.startswith("{") and raw.endswith("}")):
        m = re.search(r'\{\s*"tool"\s*:\s*"(pull_crop|pull_g3)"[^}]*\}', raw)
        if not m:
            return None
        raw = m.group(0)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and obj.get("tool") in ("pull_crop", "pull_g3"):
            return obj
    except Exception:
        pass
    return None


class AVAAskSession:
    """Manages zero-idle-token local watching + on-demand Q&A with automatic HD pull_crop / pull_g3.

    Ownership discipline:
    - If `runtime` is injected (default `owns_runtime=False`), Ask NEVER restarts or stops that Runtime
      and NEVER mutates its watch policy (Sentry keeps running undisturbed!).
    - Request-scoped Pin leases protect anchor & G3 frames across in-flight cloud calls.
    - Strict privacy_epoch & frame_identity verification prevent stale/sensitive commits or frame substitution.
    """

    def __init__(
        self,
        runtime: Optional[AVARuntime] = None,
        vlm_caller=None,
        save_text_log: bool = True,
        owns_runtime: Optional[bool] = None,
        allow_text_json_tool_fallback: bool = False,
        transport_fn: Optional[Any] = None,
        on_demand_refresh: bool = False,
    ):
        self.on_demand_refresh = on_demand_refresh
        self.owns_runtime: bool = (runtime is None) if owns_runtime is None else bool(owns_runtime)
        self.runtime_role: str = "owner" if self.owns_runtime else "observer"
        self.rt = runtime or AVARuntime(privacy_guard=True, save_evidence_to_disk=False)
        self.vlm_caller = vlm_caller or cancelable_chat_completion
        self.transport_fn = transport_fn
        self.allow_text_json_tool_fallback = bool(allow_text_json_tool_fallback)
        self.base_url, self.model, self.api_key = ("https://invalid.local", "offline", "") if getattr(self.rt, "offline", False) else load_saved_bailian()
        self.timeline: Deque[PageMemoryEntry] = deque(maxlen=6)
        self.chat_history: Deque[Tuple[str, str]] = deque(maxlen=4)
        self.total_questions = 0
        self.total_tokens = 0
        self.total_pulls = 0
        self.total_zero_img_followups = 0
        self.save_text_log = save_text_log
        self.log_path: Optional[Path] = None
        self._last_visual_frame_id: Optional[str] = None
        self._last_visual_title: str = ""
        self._last_visual_window_id: str = ""
        self._last_visual_session_id: str = ""
        self._last_visual_epoch: Optional[int] = None
        self._last_visual_source_sig: Optional[Tuple[Any, ...]] = None
        self._last_visual_sig: Any = None
        self._last_chat_title: Optional[str] = None
        self._last_chat_window_id: Optional[str] = None
        self._last_chat_session_id: Optional[str] = None
        self._last_chat_epoch: Optional[int] = None
        self._last_chat_source_sig: Optional[Tuple[Any, ...]] = None
        self._last_chat_context_epoch: Optional[int] = None
        self._consumer_generation: Optional[int] = None
        self._consumer_session: Optional[str] = None
        self._consumer_closed = False
        self._timeline_leases: Dict[str, str] = {}
        self._poll_stop = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._lifecycle_lock = threading.Lock()
        self._lock = threading.RLock()

    def _append_text_log(self, entry: Dict[str, Any]) -> None:
        if not self.save_text_log:
            return
        try:
            ASK_LOGS_DIR.mkdir(parents=True, exist_ok=True)
            if self.log_path is None:
                self.log_path = ASK_LOGS_DIR / f"ask_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _clear_context_state(self) -> None:
        self.chat_history.clear()
        self._last_visual_frame_id = None
        self._last_visual_title = ""
        self._last_visual_window_id = ""
        self._last_visual_session_id = ""
        self._last_visual_epoch = None
        self._last_visual_source_sig = None
        self._last_chat_context_epoch = None
        self._last_visual_sig = None

    def _ensure_consumer_unlocked(self, *, explicit: bool = False) -> Optional[int]:
        if explicit:
            self._consumer_closed = False
        if self._consumer_closed or not self.rt._running or self.rt.stop_requested.is_set():
            return None
        if explicit or self._consumer_session != self.rt._session_id:
            if not explicit and "ask" in self.rt._closed_consumers:
                return None
            self._consumer_generation = self.rt.open_consumer("ask")
            self._consumer_session = self.rt._session_id
        if self.rt._active_consumers.get("ask") != self._consumer_generation:
            return None
        return self._consumer_generation

    def _detach_consumer(self) -> None:
        with self._lock:
            generation = self._consumer_generation
            self._consumer_closed = True
            self._consumer_generation = None
        if generation is not None:
            self.rt.close_consumer("ask", generation)
        # Clear after revocation so a commit admitted before close cannot repopulate it.
        with self._lock:
            self._timeline_leases.clear()
            self.timeline.clear()
            self._clear_context_state()

    def start(self, hwnd: Optional[int] = None, window_title: str = "", full_screen: bool = False) -> Dict[str, Any]:
        with self._lifecycle_lock:
            return self._start_under_lifecycle_lock(hwnd, window_title, full_screen)

    def _start_under_lifecycle_lock(self, hwnd: Optional[int], window_title: str, full_screen: bool) -> Dict[str, Any]:
        self._detach_consumer()
        self._stop_poller()
        with self._lock:
            self.timeline.clear()
            self._clear_context_state()
            self._last_chat_title = None
            self._last_chat_window_id = None
            self._last_chat_session_id = None
            self._last_chat_epoch = None
            self._last_chat_source_sig = None

        if not self.owns_runtime:
            with self.rt._lock:
                with self._lock:
                    if not self.rt._running:
                        return {"ok": False, "error": "injected_runtime_not_running", "runtime_role": self.runtime_role}
                    if self._ensure_consumer_unlocked(explicit=True) is None:
                        return {"ok": False, "error": "runtime_stopped"}
                    self._sync_timeline_once()
                    self._start_poller()
                    return {
                        "ok": True,
                        "attached": True,
                        "runtime_role": self.runtime_role,
                        "session_id": self.rt._session_id,
                        "target_hwnd": self.rt._target_hwnd,
                        "target_title": self.rt._target_title,
                        "capture_status": self.rt.capture_status,
                    }

        res = self.rt.start_watch(
            hwnd=hwnd,
            window_title=window_title,
            full_screen=full_screen,
            allow_screen_fallback=False,
            capture_fps=1.5,
            temporal_mode="sentry",
            spatial_mode="overview",
            ttl_s=300,
            max_images=999,
            max_pulls=100,
            caller_role=self.runtime_role,
        )
        if not res.get("ok"):
            return res
        with self.rt._lock:
            with self._lock:
                if self._ensure_consumer_unlocked(explicit=True) is None:
                    return {"ok": False, "error": "runtime_stopped"}
                self._sync_timeline_once()
                self._start_poller()
        return res

    def _start_poller(self) -> None:
        if self.rt._capture_fn is None:
            self._poll_stop = threading.Event()
            self._poll_thread = threading.Thread(
                target=self._background_sync_loop, args=(self._poll_stop,), daemon=True,
            )
            self._poll_thread.start()

    def _background_sync_loop(self, stop_event: threading.Event) -> None:
        while not stop_event.wait(timeout=1.2):
            try:
                with self.rt._lock:
                    if stop_event.is_set():
                        return
                    self._sync_timeline_once()
            except Exception:
                pass

    def _sync_timeline_once(self) -> None:
        """Record recent distinct pages locally (0 cloud tokens!) strictly within the active session & privacy_epoch.

        Lock hierarchy invariant: ALWAYS acquire self.rt._lock BEFORE self._lock to prevent AB-BA deadlock.
        """
        with self.rt._lock:
            with self._lock:
                if not self.rt._running or self.rt.privacy_blocked or self.rt.capture_status != "ok":
                    if self.rt.privacy_blocked:
                        self.timeline.clear()
                        self._clear_context_state()
                    return
                generation = self._ensure_consumer_unlocked()
                if generation is None:
                    return
                fr = self.rt.ring.latest_for_ask(self.rt._active_request_window)
                if fr is None:
                    return
                cur_sid = self.rt._session_id
                cur_epoch = self.rt.privacy_epoch
                if fr.session_id != cur_sid or fr.privacy_epoch != cur_epoch:
                    return
                if self._last_chat_context_epoch is not None and (
                    self._last_chat_session_id != cur_sid
                    or self._last_chat_epoch != cur_epoch
                    or self._last_chat_context_epoch != fr.context_epoch
                ):
                    self._clear_context_state()
                while self.timeline:
                    head = self.timeline[0]
                    old_fr = self.rt.ring.get(head.frame_id)
                    if (
                        old_fr is None
                        or old_fr.session_id != cur_sid
                        or old_fr.privacy_epoch != cur_epoch
                        or (head.session_id and head.session_id != cur_sid)
                        or head.privacy_epoch != cur_epoch
                    ):
                        self.timeline.popleft()
                    else:
                        break
                fid = fr.frame_id
                title = fr.window_title or ""
                fr_sig = (fr.capture_target_id, fr.source_hwnd, fr.source_pid, fr.source_process_create_time)
                if not self.timeline or self.timeline[-1].frame_id != fid:
                    entry = PageMemoryEntry(
                        frame_id=fid,
                        timestamp_ms=fr.timestamp_ms,
                        window_title=title,
                        clock_str=time.strftime("%H:%M:%S"),
                        session_id=cur_sid,
                        privacy_epoch=cur_epoch,
                        window_id=fr.window_id,
                        source_sig=fr_sig,
                    )
                    if (
                        self.timeline
                        and self.timeline[-1].window_title == title
                        and self.timeline[-1].window_id == fr.window_id
                        and self.timeline[-1].source_sig == fr_sig
                    ):
                        self.timeline[-1] = entry
                    else:
                        self.timeline.append(entry)
                    if fr.capture_reason != "ask_refresh" and fid not in self._timeline_leases:
                        lid, _ = self.rt.ring.acquire_pin([fid], owner=f"ask:gen_{generation}", ttl_s=None)
                        self._timeline_leases[fid] = lid
                    kept = {page.frame_id for page in self.timeline}
                    for old_fid in self._timeline_leases.keys() - kept:
                        self.rt.ring.release_pin(self._timeline_leases.pop(old_fid))
                    if self.owns_runtime and self.rt.policy.temporal_mode != "sentry":
                        self.rt.set_watch_policy(caller_role=self.runtime_role, temporal_mode="sentry", ttl_s=300)

    def get_live_status(self) -> Dict[str, Any]:
        with self.rt._lock:
            with self._lock:
                self._sync_timeline_once()
                return {
                    "running": self.rt._running,
                    "capture_status": self.rt.capture_status,
                    "privacy_blocked": self.rt.privacy_blocked,
                    "privacy_reason": self.rt.privacy_reason,
                    "privacy_epoch": self.rt.privacy_epoch,
                    "ram_mb": self.rt.ring.approx_ram_mb(),
                    "frames_captured": self.rt.stats.get("frames_captured", 0),
                    "idle_static_skips": self.rt.stats.get("idle_static_skips", 0),
                    "privacy_blocks": self.rt.stats.get("privacy_blocks", 0),
                    "pages_remembered": len(self.timeline),
                    "latest_title": self.timeline[-1].window_title if self.timeline else "",
                    "timeline": [{"frame_id": p.frame_id, "time": p.clock_str, "title": p.window_title} for p in self.timeline],
                    "total_questions": self.total_questions,
                    "total_tokens": self.total_tokens,
                    "total_pulls": self.total_pulls,
                    "model": self.model,
                    "has_key": bool(self.api_key),
                }

    def _invoke_vlm(
        self,
        sys_p: str,
        user_t: str,
        imgs: List[str],
        tools: Optional[List[Dict[str, Any]]],
        cancel_event: Optional[threading.Event],
        send_gate: Callable[[], Tuple[bool, str]],
        epoch_cancel_event: threading.Event,
        stage: str,
        bound_session_id: str,
        bound_epoch: int,
        request_context: RequestContext,
        reservation_id: str,
        evidence: tuple,
        _pre_send_hook=None,
    ) -> Dict[str, Any]:
        stage_hook = None
        if callable(_pre_send_hook):
            stage_hook = lambda: _pre_send_hook(stage)
        elif isinstance(_pre_send_hook, dict):
            stage_hook = _pre_send_hook.get(stage)

        if self.vlm_caller is cancelable_chat_completion:
            return cancelable_chat_completion(
                self.base_url, self.api_key, self.model,
                sys_p, user_t, imgs,
                max_tokens=800, timeout=25, cancel_event=cancel_event, tools=tools,
                send_gate=send_gate, epoch_cancel_event=epoch_cancel_event,
                transport_fn=self.transport_fn, _pre_send_hook=stage_hook,
                runtime=self.rt, session_id=bound_session_id, privacy_epoch=bound_epoch,
                request_context=request_context, reservation_id=reservation_id, evidence=evidence,
            )

        if stage_hook is not None:
            stage_hook()
        ok_s, err_s = self.rt.begin_local_request(request_context, reservation_id, evidence)
        if not ok_s:
            return {"ok": False, "privacy_aborted_before_send": True, "request_status": err_s,
                    "error": f"privacy_aborted_before_send({err_s})", "ms": 0.0}
        return self.vlm_caller(
            self.base_url, self.api_key, self.model,
            sys_p, user_t, imgs,
            max_tokens=800, timeout=25, cancel_event=cancel_event, tools=tools,
        )

    def refresh(self, cancel_event: Optional[threading.Event] = None) -> Dict[str, Any]:
        """Capture locally with an explicitly attached Ask consumer."""
        with self._lock:
            generation = self._consumer_generation
        if generation is None:
            return {"ok": False, "error": "consumer_closed"}
        return self.rt.request_ask_refresh(generation, cancel_event=cancel_event)

    def ask(
        self,
        question: str,
        force_hd: bool = False,
        cancel_event: Optional[threading.Event] = None,
        _pre_commit_hook=None,
        _pre_send_hook=None,
    ) -> Dict[str, Any]:
        q = (question or "").strip()
        if not q:
            return {"ok": False, "error": "问题不能为空"}
        if not self.api_key:
            return {"ok": False, "error": "未找到本机保存的百炼 API Key，请先在 AVA-live-副驾.exe 保存 Key 或设置 DASHSCOPE_API_KEY"}

        fresh_fid = None
        refresh_generation = None
        if self.on_demand_refresh:
            refreshed = self.refresh(cancel_event)
            if not refreshed["ok"]:
                return refreshed
            fresh_fid = refreshed["frame_id"]
            refresh_generation = refreshed["consumer_generation"]

        lease_id: Optional[str] = None
        active_res_ids: List[str] = []
        accum_tokens = 0
        accum_ms = 0.0
        precheck_tokens: Optional[Dict[str, Any]] = None

        try:
            # Strict lock order: self.rt._lock -> self._lock
            with self.rt._lock:
                with self._lock:
                    self._sync_timeline_once()
                    if not self.rt._running:
                        return {"ok": False, "error": "尚未开始静默记图，请先选择窗口并点击「开始」"}
                    if self.rt.capture_status != "ok":
                        return {"ok": False, "error": f"目标窗口捕获异常（{self.rt.capture_status}）：{self.rt.last_capture_error}"}
                    if self.rt.privacy_blocked:
                        return {"ok": False, "error": f"隐私护栏生效中（{self.rt.privacy_reason}），当前敏感页面禁止发图上云"}

                    generation = self._ensure_consumer_unlocked()
                    if generation is None:
                        return {"ok": False, "error": "consumer_closed"}
                    if fresh_fid is not None:
                        if refresh_generation != generation:
                            return {"ok": False, "error": "consumer_closed"}
                        latest_fr = self.rt.ring.get(fresh_fid)
                        if latest_fr is None:
                            return {"ok": False, "error": "frame_expired"}
                        if (latest_fr.session_id != self.rt._session_id
                                or latest_fr.target_generation != self.rt._target_generation):
                            return {"ok": False, "error": "target_changed"}
                        if latest_fr.privacy_epoch != self.rt.privacy_epoch:
                            return {"ok": False, "error": "no_fresh_frame_for_current_privacy_epoch"}
                        if (latest_fr.context_epoch != self.rt._context_epoch
                                or latest_fr.capture_mode != self.rt._capture_mode
                                or latest_fr.window_scope != self.rt._active_request_window):
                            return {"ok": False, "error": "window_changed"}
                    else:
                        latest_fr = self.rt.ring.latest_for_ask(self.rt._active_request_window)
                        if latest_fr is None:
                            return {"ok": False, "error": "尚未采集到有效画面"}

                    bound_session_id = self.rt._session_id
                    bound_epoch = self.rt.privacy_epoch
                    bound_context_epoch = latest_fr.context_epoch
                    request_budget = self.rt.budget
                    bound_window_id = latest_fr.window_id
                    bound_title = latest_fr.window_title
                    bound_source_sig = (
                        latest_fr.capture_target_id,
                        latest_fr.source_hwnd,
                        latest_fr.source_pid,
                        latest_fr.source_process_create_time,
                    )

                    # Reject stale frame from previous privacy epoch or session
                    if latest_fr.session_id != bound_session_id or latest_fr.privacy_epoch != bound_epoch:
                        return {"ok": False, "error": "no_fresh_frame_for_current_privacy_epoch"}

                    # Partition history strictly on session / privacy_epoch / window / title / source_sig switch!
                    if (
                        (self._last_chat_session_id is not None and bound_session_id != self._last_chat_session_id)
                        or (self._last_chat_epoch is not None and bound_epoch != self._last_chat_epoch)
                    ):
                        self.timeline.clear()
                        self._clear_context_state()
                    elif (
                        (self._last_chat_title is not None and bound_title != self._last_chat_title)
                        or (self._last_chat_window_id is not None and bound_window_id != self._last_chat_window_id)
                        or (self._last_chat_source_sig is not None and bound_source_sig != self._last_chat_source_sig)
                        or (self._last_chat_context_epoch is not None and bound_context_epoch != self._last_chat_context_epoch)
                    ):
                        self._clear_context_state()

                    wants_prev = any(h in q for h in PREV_PAGE_HINTS)
                    wants_relook = any(h in q for h in RELOOK_HINTS)
                    prev_entry = None
                    prev_fr = None
                    if wants_prev and len(self.timeline) >= 2:
                        for entry in reversed(list(self.timeline)[:-1]):
                            if entry.frame_id != latest_fr.frame_id:
                                cand_p = self.rt.ring.get(entry.frame_id)
                                if (
                                    cand_p is not None
                                    and cand_p.session_id == bound_session_id
                                    and cand_p.privacy_epoch == bound_epoch
                                ):
                                    prev_entry = entry
                                    prev_fr = cand_p
                                    break

                    pin_ids: List[str] = []
                    for frame in (latest_fr, prev_fr):
                        if frame is None:
                            continue
                        pin_ids.append(frame.frame_id)
                        bound_event = self.rt.events_by_frame_id.get(frame.frame_id)
                        if bound_event is not None:
                            pin_ids.extend(bound_event.g3_frame_ids)
                        else:
                            pin_ids.extend(self.rt.ring.get_g3_frame_ids_for(frame.frame_id))

                    # Check Optimization #1: Same-frame follow-up (0 visual tokens!)
                    same_as_last_visual = False
                    if (
                        not force_hd
                        and not wants_prev
                        and not wants_relook
                        and len(self.chat_history) >= 1
                        and self._last_visual_sig is not None
                        and bound_session_id == self._last_visual_session_id
                        and bound_epoch == self._last_visual_epoch
                        and bound_title == self._last_visual_title
                        and bound_window_id == self._last_visual_window_id
                        and bound_source_sig == self._last_visual_source_sig
                    ):
                        if latest_fr.frame_id == self._last_visual_frame_id:
                            same_as_last_visual = True
                        else:
                            g_mae, p_mae, _ = triple_lock_diff(self._last_visual_sig, latest_fr.signature)
                            if g_mae < 0.008 and p_mae < 0.04:
                                same_as_last_visual = True

                    request_context, identity_error = self.rt.make_request_context(
                        "ask", {**latest_fr.identity(), "context_epoch": bound_context_epoch, "window_title": bound_title},
                        text_only=same_as_last_visual, consumer_generation=generation,
                    )
                    if request_context is None:
                        return {"ok": False, "error": identity_error}
                    lease_id, _ = self.rt.ring.acquire_pin(pin_ids, owner=request_context.owner, ttl_s=None)

                    # Preserve FULL immediately-previous reply for same-page follow-ups
                    hist_list = list(self.chat_history)
                    ctx_parts: List[str] = []
                    for idx, (uq, ua) in enumerate(hist_list):
                        limit = 1400 if idx == len(hist_list) - 1 else 220
                        ctx_parts.append(f"问：{uq}\n答：{ua[:limit]}")
                    chat_ctx = "\n\n".join(ctx_parts)
                    timeline_lines = [
                        f"- [{p.clock_str}] {p.frame_id}: {p.window_title}"
                        for p in self.timeline
                        if (not p.session_id or p.session_id == bound_session_id) and p.privacy_epoch == bound_epoch
                    ]

            def _settle_call_usage(
                res_id: Optional[str],
                tok_dict: Optional[Dict[str, Any]],
                ms_val: float,
                *,
                sent: bool = True,
                succeeded: bool = True,
                discarded: bool = False,
            ) -> int:
                nonlocal accum_tokens, accum_ms
                if not sent:
                    self.rt.finish_local_reservation(res_id, sent=False)
                    if res_id in active_res_ids:
                        active_res_ids.remove(res_id)
                    return 0
                usage = tok_dict or {}
                reported_tokens = usage.get("total") if usage.get("usage_reported", True) else None
                t_used = int(reported_tokens or 0)
                accum_tokens += t_used
                accum_ms += float(ms_val or 0.0)
                self.rt.finish_local_reservation(
                    res_id, actual_tokens=reported_tokens, sent=True, succeeded=succeeded, discarded_by_privacy=discarded
                )
                if res_id in active_res_ids:
                    active_res_ids.remove(res_id)
                with self._lock:
                    self.total_tokens += t_used
                return t_used

            def _privacy_discard_response(reason: str, aborted_before_send: bool = False) -> Dict[str, Any]:
                if reason in ("window_changed", "target_changed", "session_changed"):
                    self._sync_timeline_once()
                out = {
                    "ok": False,
                    "privacy_discarded": reason in ("privacy_blocked", "privacy_epoch_changed"),
                    "request_status": reason,
                    "error": f"privacy_aborted_before_send({reason})" if aborted_before_send else f"privacy_discarded({reason})",
                    "ms": round(accum_ms, 1),
                    "tokens": accum_tokens,
                    "source_frame_id": latest_fr.frame_id,
                }
                if aborted_before_send:
                    out["privacy_aborted_before_send"] = True
                return out

            send_gate = self.rt.make_send_gate(bound_session_id, bound_epoch, request_context)
            epoch_cancel_ev = self.rt.get_epoch_cancel_event(bound_session_id, bound_epoch)

            # Try Optimization #1 first: 0-visual-token text-only follow-up with automatic [NEED_VISION] fallback
            if same_as_last_visual:
                est_txt = request_budget.estimate_for_request(has_vision=False)
                with self.rt._lock:
                    ok_pre, err_pre = self.rt._check_request_unlocked(request_context)
                    if ok_pre:
                        ok_b, err_b, res_id_txt = self.rt.reserve_request(request_context, est_txt)
                    else:
                        ok_b, err_b, res_id_txt = False, err_pre, None
                if not ok_pre:
                    return _privacy_discard_response(err_pre, aborted_before_send=True)
                if not ok_b or res_id_txt is None:
                    return {"ok": False, "error": err_b, "budget_rejected": True, "tokens": accum_tokens}
                active_res_ids.append(res_id_txt)

                followup_prompt = (
                    f"当前静止窗口：{bound_title}\n"
                    f"最近对话前情（上一轮已看清并提取的完整内容）：\n{chat_ctx}\n\n"
                    f"用户本次追问：{q}"
                )
                res_txt = self._invoke_vlm(
                    FOLLOWUP_SYSTEM_PROMPT, followup_prompt, [], None,
                    cancel_event, send_gate, epoch_cancel_ev, "followup",
                    bound_session_id, bound_epoch, request_context, res_id_txt, (), _pre_send_hook,
                )
                if not res_txt.get("ok"):
                    if res_txt.get("privacy_aborted_before_send"):
                        _settle_call_usage(res_id_txt, None, 0.0, sent=False)
                        return _privacy_discard_response(res_txt.get("request_status", "privacy_blocked"), aborted_before_send=True)
                    _settle_call_usage(
                        res_id_txt, res_txt.get("tokens"), res_txt.get("ms", 0.0),
                        sent=True, succeeded=False, discarded=bool(res_txt.get("privacy_discarded")),
                    )
                    return res_txt

                precheck_tokens = res_txt.get("tokens")
                ok_post, err_post = self.rt.validate_commit(bound_session_id, bound_epoch, request_context=request_context)
                _settle_call_usage(res_id_txt, precheck_tokens, res_txt.get("ms", 0.0), sent=True, succeeded=True, discarded=(not ok_post))
                if not ok_post:
                    return _privacy_discard_response(err_post)

                rep_txt = (res_txt.get("reply") or "").strip()
                if "[NEED_VISION]" not in rep_txt:
                    route_tag = "同画面追问（0视觉图）"
                    log_record = {}
                    def _commit_text_only():
                        with self._lock:
                            self.total_questions += 1
                            self.total_zero_img_followups += 1
                            self.chat_history.append((q, rep_txt))
                            self._last_chat_title = bound_title
                            self._last_chat_window_id = bound_window_id
                            self._last_chat_session_id = bound_session_id
                            self._last_chat_epoch = bound_epoch
                            self._last_chat_source_sig = bound_source_sig
                            self._last_chat_context_epoch = bound_context_epoch
                            log_record.update({
                                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "question": q,
                                "force_hd": force_hd,
                                "route": "same_frame_text_only",
                                "session_id": bound_session_id,
                                "window_id": bound_window_id,
                                "privacy_epoch": bound_epoch,
                                "window_title": bound_title,
                                "source_frame_id": latest_fr.frame_id,
                                "native_resolution": [latest_fr.width, latest_fr.height],
                                "used_tool": None,
                                "route_tag": route_tag,
                                "tool_detail": None,
                                "turn1_tokens": precheck_tokens,
                                "turn2_tokens": None,
                                "total_tokens": accum_tokens,
                                "ms": round(accum_ms, 1),
                                "reply": rep_txt,
                            })
                            return {
                                "ok": True,
                                "reply": rep_txt,
                                "ms": round(accum_ms, 1),
                                "tokens": accum_tokens,
                                "turn1_tokens": precheck_tokens,
                                "turn2_tokens": None,
                                "used_tool": None,
                                "route_tag": route_tag,
                                "tool_detail": None,
                                "images_sent_this_turn": 0,
                                **({"display_scope": (bound_session_id, request_context.target_generation,
                                                       bound_epoch, generation, request_context.window_scope)}
                                   if self.on_demand_refresh else {}),
                                "source_frame_id": latest_fr.frame_id,
                                "log_path": str(self.log_path) if self.log_path else None,
                            }
                    ok_tc, err_tc, res_tc = self.rt.atomic_commit(
                        bound_session_id, bound_epoch, _commit_text_only, _pre_lock_hook=_pre_commit_hook, request_context=request_context,
                        persist_fn=lambda: self._append_text_log(log_record)
                    )
                    if not ok_tc:
                        request_budget.record_usage("ask", 0, succeeded=False, discarded_by_privacy=True)
                        return _privacy_discard_response(err_tc)
                    return res_tc

            if request_context.source_frame_id is None:
                request_context = replace(request_context, source_frame_id=latest_fr.frame_id)
                send_gate = self.rt.make_send_gate(bound_session_id, bound_epoch, request_context)

            # Visual path: atomically verify stream health, privacy & reserve budget under self.rt._lock BEFORE encoding/sending!
            est_v1 = request_budget.estimate_for_request(has_vision=True)
            with self.rt._lock:
                ok_vpre, err_vpre = self.rt._check_request_unlocked(request_context)
                if not ok_vpre:
                    return _privacy_discard_response(err_vpre)
                if self.rt.capture_status != "ok":
                    return {
                        "ok": False,
                        "error": f"capture_stream_unhealthy({self.rt.capture_status})",
                        "tokens": accum_tokens,
                        "precheck_tokens": precheck_tokens,
                    }
                ok_vb, err_vb, res_id_v1 = self.rt.reserve_request(request_context, est_v1)
                if not ok_vb or res_id_v1 is None:
                    return {"ok": False, "error": err_vb, "budget_rejected": True, "tokens": accum_tokens}
                active_res_ids.append(res_id_v1)

                is_small_window = (
                    latest_fr.width <= SMALL_WIN_MAX_W
                    and latest_fr.height <= SMALL_WIN_MAX_H
                    and not wants_prev
                )
                direct_native = bool(force_hd or is_small_window)
                max_w = None if direct_native else 768
                qual = 90 if direct_native else 85
                sub = 0 if direct_native else None

            # Encode OUTSIDE self.rt._lock so concurrent Ask & Sentry share FrameRecord's Single-flight
            # without blocking capture or double-encoding the same frame!
            b64_list: List[str] = []
            img_labels: List[str] = []
            b64_cur, _, sz_cur, from_cache = latest_fr.get_encoded_b64(quality=qual, max_width=max_w, subsampling=sub)
            b64_list.append(b64_cur)
            mode_note = "原图清晰" if direct_native else "768px低清目录"
            img_labels.append(
                f"图1(当前最新/{mode_note}): frame_id={latest_fr.frame_id}, 窗口={bound_title}, 尺寸={sz_cur[0]}x{sz_cur[1]}"
            )

            prev_cached: Optional[bool] = None
            if prev_fr is not None and prev_entry is not None:
                b64_prev, _, sz_prev, prev_cached = prev_fr.get_encoded_b64(quality=85, max_width=768, subsampling=None)
                b64_list.append(b64_prev)
                img_labels.append(
                    f"图2(上一页记忆 {prev_entry.clock_str}): frame_id={prev_fr.frame_id}, 窗口={prev_entry.window_title}, 尺寸={sz_prev[0]}x{sz_prev[1]}"
                )

            with self.rt._lock:
                if self.rt._session_id == bound_session_id:
                    if from_cache:
                        self.rt.stats["outbound_encode_cache_hits"] = self.rt.stats.get("outbound_encode_cache_hits", 0) + 1
                    else:
                        self.rt.stats["outbound_encodes"] = self.rt.stats.get("outbound_encodes", 0) + 1
                    if prev_cached is not None:
                        if prev_cached:
                            self.rt.stats["outbound_encode_cache_hits"] = self.rt.stats.get("outbound_encode_cache_hits", 0) + 1
                        else:
                            self.rt.stats["outbound_encodes"] = self.rt.stats.get("outbound_encodes", 0) + 1

            user_prompt = (
                f"用户问题：{q}\n"
                f"附带图片：\n" + "\n".join(img_labels) + "\n"
                f"本地记住的最近页面时间线（0云端费用本地维护）：\n" + ("\n".join(timeline_lines) or "无") + "\n"
                + (f"最近对话前情（仅当前窗口）：\n{chat_ctx}\n" if chat_ctx else "")
            )

            sys_p1 = TURN2_SYSTEM_PROMPT if direct_native else ASK_SYSTEM_PROMPT
            t1_tools = None if direct_native or not getattr(self.rt, "history_safe", True) else AVA_ASK_TOOLS
            res1 = self._invoke_vlm(
                sys_p1, user_prompt, b64_list, t1_tools,
                cancel_event, send_gate, epoch_cancel_ev, "visual_turn1",
                bound_session_id, bound_epoch, request_context, res_id_v1,
                tuple(frame.identity() for frame in (latest_fr, prev_fr) if frame is not None), _pre_send_hook,
            )
            if not res1.get("ok"):
                if res1.get("privacy_aborted_before_send"):
                    _settle_call_usage(res_id_v1, None, 0.0, sent=False)
                    return _privacy_discard_response(res1.get("request_status", "privacy_blocked"), aborted_before_send=True)
                if res1.get("stream_unhealthy_aborted"):
                    _settle_call_usage(res_id_v1, None, 0.0, sent=False)
                    return {
                        "ok": False,
                        "aborted_before_send": True,
                        "stream_unhealthy_aborted": True,
                        "error": res1.get("error"),
                        "ms": round(accum_ms + float(res1.get("ms", 0.0)), 1),
                        "tokens": accum_tokens,
                        "precheck_tokens": precheck_tokens,
                    }
                _settle_call_usage(
                    res_id_v1, res1.get("tokens"), res1.get("ms", 0.0),
                    sent=True, succeeded=False, discarded=bool(res1.get("privacy_discarded")),
                )
                return res1

            tok1 = res1.get("tokens")
            tok2 = None
            ok_c1, err_c1 = self.rt.validate_commit(bound_session_id, bound_epoch, request_context=request_context)
            _settle_call_usage(res_id_v1, tok1, res1.get("ms", 0.0), sent=True, succeeded=True, discarded=(not ok_c1))
            if not ok_c1:
                discarded = _privacy_discard_response(err_c1)
                if res1.get("tool_calls"):
                    discarded["tool_rejected"] = True
                return discarded

            final_reply = res1["reply"]
            used_tool = None
            route_tag = f"小窗直发原图({sz_cur[0]}x{sz_cur[1]}px)" if (is_small_window and not force_hd) else ("整图高清" if force_hd else None)
            tool_detail: Optional[Dict[str, Any]] = None

            # Primary path: native OpenAI tool_calls. Text-JSON fallback is OFF by default!
            tool_req = None
            tool_source = None
            if not direct_native:
                native_calls = res1.get("tool_calls") or []
                if native_calls:
                    fn = native_calls[0].get("function") or {}
                    fn_name = fn.get("name")
                    if fn_name in ("pull_crop", "pull_g3"):
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except Exception:
                            args = {}
                        if isinstance(args, dict):
                            tool_req = {"tool": fn_name, **args}
                            tool_source = "native_tool_call"
                if tool_req is None and self.allow_text_json_tool_fallback:
                    parsed = parse_tool_request(final_reply)
                    if parsed is not None:
                        tool_req = parsed
                        tool_source = "compat_text_json"

            if tool_req is not None:
                tname = tool_req["tool"]
                raw_fid = str(tool_req.get("frame_id") or "").strip()
                # STRICT frame binding: NEVER silently substitute latest_fr when an explicit frame_id is unknown/stale!
                if raw_fid in ("", "图1", "当前", "latest", "current"):
                    target_fid = latest_fr.frame_id
                elif ":" not in raw_fid and raw_fid.startswith("f"):
                    target_fid = f"{bound_session_id}:{raw_fid}"
                else:
                    target_fid = raw_fid

                target_expected_id = (
                    prev_fr.identity()
                    if (prev_fr is not None and target_fid == prev_fr.frame_id)
                    else latest_fr.identity()
                )
                reason = str(tool_req.get("reason") or "")
                pull_res = None
                raw_box = None
                padded_box = None
                if tname == "pull_crop":
                    raw_box = tool_req.get("box") or []
                    if isinstance(raw_box, list) and len(raw_box) == 4:
                        try:
                            x1, y1, x2, y2 = [float(v) for v in raw_box]
                            padded_box = [
                                round(max(0.0, x1 - 0.04), 4),
                                round(max(0.0, y1 - 0.06), 4),
                                round(min(1.0, x2 + 0.04), 4),
                                round(min(1.0, y2 + 0.06), 4),
                            ]
                        except Exception:
                            padded_box = raw_box
                    else:
                        padded_box = raw_box
                    pull_res = self.rt.pull_crop(
                        target_fid,
                        padded_box,
                        reason=reason,
                        expected_identity=target_expected_id,
                        require_healthy_stream=True,
                        request_context=request_context,
                    )
                elif tname == "pull_g3":
                    pull_res = self.rt.pull_g3(
                        target_fid,
                        reason=reason,
                        expected_identity=target_expected_id,
                        require_healthy_stream=True,
                        require_complete=True,
                        request_context=request_context,
                    )

                if not (pull_res and pull_res.get("ok") and pull_res.get("image_jpeg_b64")):
                    err_msg = pull_res.get("error") if isinstance(pull_res, dict) else "unknown_pull_error"
                    return {
                        "ok": False,
                        "tool_rejected": True,
                        "error": err_msg,
                        "reply": f"（自动补证 {tname} 被本地控制器拒绝：{err_msg}）",
                        "ms": round(accum_ms, 1),
                        "tokens": accum_tokens,
                        "precheck_tokens": precheck_tokens,
                        "turn1_tokens": tok1,
                        "turn2_tokens": None,
                        "used_tool": None,
                        "source_frame_id": latest_fr.frame_id,
                    }

                # Atomically re-verify stream health, privacy & reserve budget under self.rt._lock BEFORE Turn 2 cloud call!
                est_v2 = request_budget.estimate_for_request(has_vision=True)
                with self.rt._lock:
                    stream_unhealthy = self.rt.capture_status if self.rt.capture_status != "ok" else None
                    ok_c2pre, err_c2pre = self.rt._check_request_unlocked(request_context)
                    if ok_c2pre and stream_unhealthy is None:
                        ok_b2, err_b2, res_id_v2 = self.rt.reserve_request(request_context, est_v2)
                    else:
                        ok_b2, err_b2, res_id_v2 = False, err_c2pre, None
                if not ok_c2pre:
                    return _privacy_discard_response(err_c2pre)
                if stream_unhealthy is not None:
                    err_msg = f"capture_stream_unhealthy({stream_unhealthy})"
                    return {
                        "ok": False,
                        "tool_rejected": True,
                        "error": err_msg,
                        "reply": f"（自动补证 {tname} 因采集流异常中止：{err_msg}）",
                        "ms": round(accum_ms, 1),
                        "tokens": accum_tokens,
                        "precheck_tokens": precheck_tokens,
                        "turn1_tokens": tok1,
                        "turn2_tokens": None,
                        "used_tool": None,
                        "source_frame_id": latest_fr.frame_id,
                    }
                if not ok_b2 or res_id_v2 is None:
                    return {"ok": False, "error": err_b2, "budget_rejected": True, "tokens": accum_tokens}
                active_res_ids.append(res_id_v2)

                short_fid = target_fid.split(":")[-1]
                if tname == "pull_crop":
                    sz = pull_res.get("image_size") or [0, 0]
                    cbox = pull_res.get("clamped_box") or padded_box
                    used_tool = f"pull_crop({short_fid}, {cbox} -> {sz[0]}x{sz[1]}px)"
                else:
                    used_tool = f"{tname}({short_fid})"
                tool_detail = {
                    "tool": tname,
                    "tool_source": tool_source,
                    "target_frame_id": target_fid,
                    "reason": reason,
                    "raw_box": raw_box,
                    "padded_box": padded_box,
                    "image_size": pull_res.get("image_size"),
                    "image_bytes": pull_res.get("image_bytes"),
                }
                self.total_pulls += 1
                p2_text = (
                    f"用户原问题：{q}\n"
                    f"已应你要求通过 {tname} 从本机原图无损裁切高清局部（frame_id={target_fid}，理由={reason}，像素尺寸={pull_res.get('image_size')}）。\n"
                    "请严格逐字依据这张高清裁片回答用户问题，数学公式先准确还原原文再简明总结思路，严禁脱离图片脑补。"
                )
                res2 = self._invoke_vlm(
                    TURN2_SYSTEM_PROMPT, p2_text, [pull_res["image_jpeg_b64"]], None,
                    cancel_event, send_gate, epoch_cancel_ev, "tool_turn2",
                    bound_session_id, bound_epoch, request_context, res_id_v2,
                    tuple(pull_res.get('panel_identities') or [pull_res['evidence_identity']]), _pre_send_hook,
                )
                if not res2.get("ok"):
                    if res2.get("privacy_aborted_before_send"):
                        _settle_call_usage(res_id_v2, None, 0.0, sent=False)
                        return _privacy_discard_response(res2.get("request_status", "privacy_blocked"), aborted_before_send=True)
                    if res2.get("stream_unhealthy_aborted"):
                        _settle_call_usage(res_id_v2, None, 0.0, sent=False)
                        return {
                            "ok": False,
                            "tool_rejected": True,
                            "aborted_before_send": True,
                            "stream_unhealthy_aborted": True,
                            "error": res2.get("error"),
                            "reply": f"（自动补证 {tname} 发送前因采集流异常中止：{res2.get('error')}）",
                            "ms": round(accum_ms + float(res2.get("ms", 0.0)), 1),
                            "tokens": accum_tokens,
                            "precheck_tokens": precheck_tokens,
                            "turn1_tokens": tok1,
                            "turn2_tokens": None,
                            "used_tool": None,
                            "source_frame_id": latest_fr.frame_id,
                        }
                    _settle_call_usage(
                        res_id_v2, res2.get("tokens"), res2.get("ms", 0.0),
                        sent=True, succeeded=False, discarded=bool(res2.get("privacy_discarded")),
                    )
                    if res2.get("privacy_discarded"):
                        return _privacy_discard_response("privacy_epoch_changed")
                    return {"ok": False, "error": f"turn2_failed({res2.get('error')})", "tokens": accum_tokens, "ms": round(accum_ms, 1)}

                tok2 = res2.get("tokens")
                ok_c2post, err_c2post = self.rt.validate_commit(bound_session_id, bound_epoch, request_context=request_context)
                _settle_call_usage(res_id_v2, tok2, res2.get("ms", 0.0), sent=True, succeeded=True, discarded=(not ok_c2post))
                if not ok_c2post:
                    return _privacy_discard_response(err_c2post)
                final_reply = res2["reply"]

            # ATOMIC final privacy commit gate: verify privacy_epoch + update history + write log ALL under rt._lock!
            log_record = {}
            def _commit_visual():
                with self._lock:
                    self.total_questions += 1
                    self.chat_history.append((q, final_reply))
                    self._last_visual_frame_id = latest_fr.frame_id
                    self._last_visual_title = bound_title
                    self._last_visual_window_id = bound_window_id
                    self._last_visual_session_id = bound_session_id
                    self._last_visual_epoch = bound_epoch
                    self._last_visual_source_sig = bound_source_sig
                    self._last_visual_sig = latest_fr.signature
                    self._last_chat_title = bound_title
                    self._last_chat_window_id = bound_window_id
                    self._last_chat_session_id = bound_session_id
                    self._last_chat_epoch = bound_epoch
                    self._last_chat_source_sig = bound_source_sig
                    self._last_chat_context_epoch = bound_context_epoch
                    log_record.update({
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "question": q,
                        "force_hd": force_hd,
                        "route": "direct_small_window" if (is_small_window and not force_hd) else ("pull_tool" if used_tool else "overview_direct"),
                        "session_id": bound_session_id,
                        "window_id": bound_window_id,
                        "privacy_epoch": bound_epoch,
                        "window_title": bound_title,
                        "source_frame_id": latest_fr.frame_id,
                        "native_resolution": [latest_fr.width, latest_fr.height],
                        "used_tool": used_tool,
                        "route_tag": route_tag,
                        "tool_detail": tool_detail,
                        "precheck_tokens": precheck_tokens,
                        "turn1_tokens": tok1,
                        "turn2_tokens": tok2,
                        "total_tokens": accum_tokens,
                        "ms": round(accum_ms, 1),
                        "reply": final_reply,
                    })
                    return {
                        "ok": True,
                        "reply": final_reply,
                        "ms": round(accum_ms, 1),
                        "tokens": accum_tokens,
                        "precheck_tokens": precheck_tokens,
                        "turn1_tokens": tok1,
                        "turn2_tokens": tok2,
                        "used_tool": used_tool,
                        "route_tag": route_tag,
                        "tool_detail": tool_detail,
                        "images_sent_this_turn": len(b64_list) + (1 if used_tool else 0),
                        **({"display_scope": (bound_session_id, request_context.target_generation,
                                               bound_epoch, generation, request_context.window_scope)}
                           if self.on_demand_refresh else {}),
                        "source_frame_id": latest_fr.frame_id,
                        "session_id": bound_session_id,
                        "window_id": bound_window_id,
                        "privacy_epoch": bound_epoch,
                        "log_path": str(self.log_path) if self.log_path else None,
                    }

            ok_fin, err_fin, committed_res = self.rt.atomic_commit(
                bound_session_id, bound_epoch, _commit_visual, _pre_lock_hook=_pre_commit_hook, request_context=request_context,
                persist_fn=lambda: self._append_text_log(log_record)
            )
            if not ok_fin:
                request_budget.record_usage("ask", 0, succeeded=False, discarded_by_privacy=True)
                return _privacy_discard_response(err_fin)
            return committed_res
        finally:
            for rem_rid in list(active_res_ids):
                self.rt.finish_local_reservation(rem_rid, sent=False)
            active_res_ids.clear()
            if lease_id is not None:
                with self.rt._lock:
                    self.rt.ring.release_pin(lease_id)

    def _stop_poller(self) -> None:
        self._poll_stop.set()
        t = self._poll_thread
        self._poll_thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.5)

    def stop(self) -> Dict[str, Any]:
        with self._lifecycle_lock:
            self._detach_consumer()
            self._stop_poller()
            if self.owns_runtime:
                return self.rt.stop_watch(caller_role=self.runtime_role)
            return {
                "ok": True,
                "detached": True,
                "runtime_role": self.runtime_role,
                "runtime_still_running": self.rt._running,
            }
