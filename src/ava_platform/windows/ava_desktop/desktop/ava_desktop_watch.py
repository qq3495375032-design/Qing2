"""AVA v0.1.1 Interactive Desktop Watch CLI (Privacy-Safe, Audit-Hardened).

Improvements after independent audit:
- Default --save-images is OFF (no raw screenshots saved to disk unless explicitly requested).
- Atomic log writing: even on Ctrl+C mid-request, log row is cleanly flushed with status='interrupted'
  so no saved image ever lacks a matching watch_log.jsonl entry.
- Explicitly prints stream-drop (WINDOW_CLOSED / capture_failed) and privacy_blocked events.
- Anti-echo prompt framing: instructs VLM to describe current frame pixels first rather than echoing history.
"""
import argparse
import base64
import ctypes
import ctypes.wintypes as wt
import json
import os
import signal
import threading
import time
import urllib.request
from pathlib import Path

from ava_core import AVARuntime, RequestContext, TransportCancelledError, as_cancellable_transport
from win_capture import list_windows


class DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def load_saved_bailian():
    cfg_path = Path(os.environ.get("LOCALAPPDATA", "")) / "AVA-Live-Copilot" / "settings.json"
    base_url = os.environ.get("AVA_BAILIAN_BASE_URL", "").strip()
    model = "qwen3.5-flash"
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        base_url = data.get("BaseUrl") or base_url
        model = data.get("Model") or model
        enc_b64 = data.get("EncryptedKeyB64") or ""
        if enc_b64 and not api_key:
            raw = base64.b64decode(enc_b64)
            in_blob = DATA_BLOB(len(raw), ctypes.create_string_buffer(raw, len(raw)))
            out_blob = DATA_BLOB()
            if ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)):
                try:
                    api_key = ctypes.string_at(out_blob.pbData, out_blob.cbData).decode("utf-8").strip()
                finally:
                    ctypes.windll.kernel32.LocalFree(out_blob.pbData)
    return base_url, model, api_key


class PrivacyAbortedBeforeSend(RuntimeError):
    """Raised when privacy_epoch invalidates right before the transport sends any bytes."""


class PrivacyDiscardedInFlight(RuntimeError):
    """Raised when privacy_epoch invalidates while waiting on an in-flight cloud request."""


def ask_vlm(
    base_url,
    api_key,
    model,
    task,
    state,
    send_gate=None,
    epoch_cancel_event=None,
    transport_fn=None,
    _pre_send_hook=None,
    runtime: AVARuntime = None,
    session_id: str = None,
    privacy_epoch: int = None,
    request_context: RequestContext = None,
    reservation_id: str = None,
):
    sys_p = (
        "你是挂在 AVA 通用视觉外设上的只读任务观察者。"
        f"用户任务：{task}。"
        "严格规则：必须优先以【当前最新图片】的实际画面为准，用1~2句极简中文描述当前页面内容与变化；"
        "历史摘要仅作前情参考，严禁照抄上一条描述，严禁编造看不清的文字。"
    )
    txt = (
        f"当前帧={state['source_frame_id']} 窗口={state['window_title']} t={state['timestamp_ms']/1000:.1f}s "
        f"档位={state['temporal_mode']}/{state['spatial_mode']} "
        f"sentry打断={state['sentry_interrupted']}｜前情参考={state['rolling_memory']}"
    )
    content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{state['image_jpeg_b64']}"}}, {"type": "text", "text": txt}]
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 120,
        "enable_thinking": False,
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": content}],
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    cloud_cancel = (runtime.sentry_cloud_cancel_event(request_context.sentry_cloud_generation)
                    if runtime is not None and request_context is not None else None)
    t0 = time.perf_counter()
    tx_id = None
    if runtime is not None and session_id is not None and privacy_epoch is not None:
        ok_acc, err_acc, tx_id, tx = runtime.accept_transport_request(
            session_id,
            privacy_epoch,
            transport_fn,
            req,
            timeout=18,
            require_healthy_stream=True,
            _pre_accept_hook=_pre_send_hook,
            request_context=request_context, reservation_id=reservation_id,
            evidence=(state['evidence_identity'],) if request_context is not None else (),
        )
        if not ok_acc or tx is None:
            raise PrivacyAbortedBeforeSend(err_acc)
    else:
        if _pre_send_hook is not None:
            _pre_send_hook()
        if send_gate is not None:
            ok_fast, err_fast = send_gate()
            if not ok_fast:
                raise PrivacyAbortedBeforeSend(err_fast)
        if epoch_cancel_event is not None and epoch_cancel_event.is_set():
            raise PrivacyAbortedBeforeSend("privacy_epoch_changed")
        tx = as_cancellable_transport(transport_fn).accept(req, 18)

    # Execute cancellable http.client transaction on a daemon helper thread so Ctrl+C / privacy
    # actively closes the underlying TCP/TLS socket via tx.cancel()!
    box = {"body": None, "err": None, "cancelled_tx": False}
    done = threading.Event()

    def _do_req():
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

    th = threading.Thread(target=_do_req, daemon=True)
    try:
        th.start()
    except RuntimeError:
        if runtime is not None and tx_id is not None:
            runtime.release_transport_request(tx_id)
        tx.cancel()
        raise PrivacyAbortedBeforeSend("transport_unavailable")
    try:
        while not done.wait(timeout=0.05):
            if ((epoch_cancel_event is not None and epoch_cancel_event.is_set())
                    or (cloud_cancel is not None and cloud_cancel.is_set())):
                try:
                    tx.cancel()
                except Exception:
                    pass
                done.wait(timeout=0.2)
                reason = ("sentry_cloud_revoked" if cloud_cancel is not None and cloud_cancel.is_set()
                          else "privacy_cancelled_in_flight")
                raise PrivacyDiscardedInFlight(reason)
    except KeyboardInterrupt:
        try:
            tx.cancel()
        except Exception:
            pass
        raise
    if box["cancelled_tx"]:
        if box.get("aborted") is not None:
            raise PrivacyAbortedBeforeSend(box["aborted"])
        raise PrivacyDiscardedInFlight("privacy_cancelled_in_flight")
    if box["err"] is not None:
        raise box["err"]
    body = box["body"]
    ms = round((time.perf_counter() - t0) * 1000, 1)
    reply = body["choices"][0]["message"].get("content", "").strip()
    usage = body.get("usage") or {}
    total_reported = usage.get("total_tokens")
    if total_reported is None and usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
        total_reported = int(usage["prompt_tokens"]) + int(usage["completion_tokens"])
    tot_tok = int(total_reported or 0)
    details = usage.get("prompt_tokens_details") or {}
    img_tok = int(details.get("image_tokens") or 0)
    txt_tok = int(details.get("text_tokens") or max(0, int(usage.get("prompt_tokens") or 0) - img_tok))
    out_tok = int(usage.get("completion_tokens") or 0)
    return reply, ms, {"total": tot_tok, "img": img_tok, "txt": txt_tok, "out": out_tok, "usage_reported": total_reported is not None}


def process_sentry_event(
    rt: AVARuntime,
    st: dict,
    *,
    sess_dir: Path,
    log_path: Path,
    t0_mono_ms: int,
    cloud: bool,
    save_images: bool,
    mode: str,
    task: str,
    base_url: str,
    api_key: str,
    model: str,
    max_calls: int,
    counters: dict,
    transport_fn=None,
    _pre_send_hook=None,
    _pre_commit_hook=None,
    verbose: bool = True,
    owns_policy: bool = False,
    admitted_context=None,
    admitted_reservation_id=None,
) -> dict:
    """Production Sentry single-event processor with send-time gate, atomic commit & sanitized privacy fallback."""
    ev_id = st.get("event_id")
    dedup = st["dedup_status"]
    captured_at_ms = int(st.get("timestamp_ms") or 0)
    ev_session_id = str(st.get("session_id") or "")
    ev_privacy_epoch = int(st.get("privacy_epoch") or 0)
    request_context = admitted_context
    if request_context is None:
        request_context, _ = rt.make_request_context("sentry", st)
    t_s = captured_at_ms / 1000.0
    rec = {
        "t_s": round(t_s, 1),
        "captured_at_ms": captured_at_ms,
        "request_started_at_ms": None,
        "response_at_ms": None,
        "queue_wait_ms": None,
        "session_id": ev_session_id,
        "window_id": st.get("window_id"),
        "privacy_epoch": ev_privacy_epoch,
        "event_id": ev_id,
        "source_frame_id": st.get("source_frame_id"),
        "source_channel": st.get("source_channel"),
        "window_title": st.get("window_title"),
        "local_state": st.get("observation_state"),
        "cloud_status": "not_requested",
        "dedup_status": dedup,
        "sentry_interrupted": st.get("sentry_interrupted"),
        "temporal_mode": st.get("temporal_mode"),
        "ram_mb": st.get("ram_mb"),
    }
    discarded_privacy = False
    privacy_status_code = ""
    attempt_made = False
    log_already_written = False
    lease_id = None

    try:
        if request_context is None:
            discarded_privacy = True
            privacy_status_code = "discarded_request_context"
        elif dedup in ("unchanged", "revisit"):
            rec["note"] = st.get("image_omitted_reason")
            if verbose:
                print(f"[{t_s:6.1f}s] {dedup.upper()} (0 img tok) -> {st.get('image_omitted_reason')} | RAM={st['ram_mb']}MiB")
        else:
            flag = " [SENTRY被突变唤醒!]" if st["sentry_interrupted"] else ""
            ch = f"[{st.get('source_channel')}]" if st.get("source_channel") else ""
            rec["image_bytes"] = st.get("image_bytes", 0)
            if verbose:
                print(f"[{t_s:6.1f}s] CHANGED{ch}{flag} fid={st['source_frame_id']} jpeg={st.get('image_bytes',0)//1024}KB RAM={st['ram_mb']}MiB")
            if cloud and "image_jpeg_b64" in st:
                with rt._lock:
                    request_budget = rt.budget
                    ok_pre, err_pre = rt._check_request_unlocked(request_context)
                    if ok_pre and admitted_reservation_id is not None:
                        ok_b, err_b, res_id = True, "ok", admitted_reservation_id
                    elif ok_pre:
                        fid = request_context.source_frame_id
                        if fid is not None:
                            ids = [fid, *rt.ring.get_g3_frame_ids_for(fid)]
                            lease_id, _ = rt.ring.acquire_pin(ids, owner=request_context.owner, ttl_s=None)
                        est_tok = request_budget.estimate_for_request(has_vision=True)
                        ok_b, err_b, res_id = rt.reserve_request(request_context, est_tok)
                    else:
                        ok_b, err_b, res_id = False, err_pre, None
                if not ok_pre:
                    discarded_privacy = True
                    privacy_status_code = "aborted_before_send_privacy"
                    if verbose:
                        print("   -> 隐私状态已变化，发前拦截")
                elif not ok_b or res_id is None:
                    rec["cloud_status"] = "budget_rejected"
                    if verbose:
                        print(f"   -> 共享预算已达上限：{err_b}")
                else:
                    send_gate = rt.make_send_gate(ev_session_id, ev_privacy_epoch, request_context)
                    epoch_cancel_ev = rt.get_epoch_cancel_event(ev_session_id, ev_privacy_epoch)
                    req_start_ms = int(time.perf_counter() * 1000) - t0_mono_ms
                    rec["request_started_at_ms"] = req_start_ms
                    rec["queue_wait_ms"] = max(0, req_start_ms - captured_at_ms)
                    rec["cloud_status"] = "request_started"
                    settled_res = False
                    reported_tokens = None
                    try:
                        reply, ms, tok_d = ask_vlm(
                            base_url, api_key, model, task, st,
                            send_gate=send_gate,
                            epoch_cancel_event=epoch_cancel_ev,
                            transport_fn=transport_fn,
                            _pre_send_hook=_pre_send_hook,
                            runtime=rt,
                            session_id=ev_session_id,
                            privacy_epoch=ev_privacy_epoch,
                            request_context=request_context, reservation_id=res_id,
                        )
                        attempt_made = True
                        counters["attempts"] += 1
                        reported_tokens = tok_d["total"] if tok_d.get("usage_reported", True) else None
                        rec["response_at_ms"] = int(time.perf_counter() * 1000) - t0_mono_ms
                        counters["tot_tok"] += tok_d["total"]
                        rec["ai_tokens"] = tok_d["total"]
                        rec["ai_token_split"] = tok_d
                        rec["ai_ms"] = ms

                        def _commit_sentry_reply():
                            if not any(w in reply for w in ("无变化", "未检测到新的切换", "停留在")):
                                rt.record_context_note(f"{st['source_frame_id'].split(':')[-1]}:{reply[:36]}")
                            rec["cloud_status"] = "cloud_responded"
                            rec["ai_reply"] = reply
                            if owns_policy and mode == "sentry" and rt.policy.temporal_mode != "sentry":
                                rt.set_watch_policy(temporal_mode="sentry", ttl_s=60)
                            return True

                        def _persist_sentry_reply():
                            if save_images and "image_jpeg_b64" in st:
                                img_file = sess_dir / f"{ev_id}.jpg"
                                img_file.write_bytes(base64.b64decode(st["image_jpeg_b64"]))
                                rec["saved_jpg"] = str(img_file)
                            with log_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                        ok_post, _err_post, _ = rt.atomic_commit(
                            ev_session_id, ev_privacy_epoch, _commit_sentry_reply, _pre_lock_hook=_pre_commit_hook,
                            request_context=request_context, persist_fn=_persist_sentry_reply
                        )
                        rt.finish_local_reservation(
                            res_id, actual_tokens=reported_tokens, sent=True, succeeded=True, discarded_by_privacy=(not ok_post)
                        )
                        settled_res = True
                        if not ok_post:
                            discarded_privacy = True
                            if _err_post == "sentry_cloud_revoked":
                                privacy_status_code = "discarded_in_flight_cloud_revoked"
                            elif _err_post in ("window_changed", "target_changed"):
                                privacy_status_code = "discarded_request_context"
                            else:
                                privacy_status_code = "discarded_privacy_epoch_changed"
                            if verbose:
                                print(f"   -> 在途回复因隐私护栏变化被丢弃（已记账 {tok_d['total']} tok，未写历史/未落盘）")
                        else:
                            counters["calls"] += 1
                            log_already_written = True
                            if verbose:
                                print(f"   -> AI(等{rec['queue_wait_ms']}ms+云{ms}ms, {tok_d['total']}tok[img={tok_d['img']}/txt={tok_d['txt']}/out={tok_d['out']}], 累计{counters['tot_tok']}): {reply}")
                    except PrivacyAbortedBeforeSend as exc:
                        rt.finish_local_reservation(res_id, sent=False)
                        settled_res = True
                        discarded_privacy = True
                        if admitted_reservation_id is not None:
                            privacy_status_code = str(exc)
                        else:
                            privacy_status_code = "consumer_closed" if str(exc) == "consumer_closed" else "aborted_before_send_privacy"
                        if verbose:
                            print("   -> 实际发送端命中隐私护栏，已零发送拦下")
                    except PrivacyDiscardedInFlight as exc:
                        attempt_made = True
                        counters["attempts"] += 1
                        discarded_privacy = True
                        privacy_status_code = ("discarded_in_flight_cloud_revoked" if str(exc) == "sentry_cloud_revoked"
                                               else "discarded_in_flight_privacy")
                        rt.finish_local_reservation(res_id, sent=True, succeeded=False, discarded_by_privacy=True)
                        settled_res = True
                        if verbose:
                            print("   -> 在途请求因隐私护栏中止并丢弃")
                    except KeyboardInterrupt:
                        rt.finish_local_reservation(res_id, actual_tokens=reported_tokens, sent=True, succeeded=False)
                        settled_res = True
                        rec["cloud_status"] = "interrupted_during_cloud_call"
                        raise
                    except Exception as e:
                        if not attempt_made:
                            counters["attempts"] += 1
                        attempt_made = True
                        counters["cloud_errors"] += 1
                        rt.finish_local_reservation(res_id, actual_tokens=reported_tokens, sent=True, succeeded=False)
                        settled_res = True
                        rec["response_at_ms"] = int(time.perf_counter() * 1000) - t0_mono_ms
                        rec["cloud_status"] = "cloud_error"
                        rec["ai_error"] = str(e)
                        if verbose:
                            print(f"   -> 云端调用异常 ({counters['attempts']}/{max_calls}): {e}")
                    finally:
                        if not settled_res:
                            rt.finish_local_reservation(res_id, sent=False)
            elif save_images and "image_jpeg_b64" in st and not discarded_privacy:
                def _commit_local_img():
                    img_file = sess_dir / f"{ev_id}.jpg"
                    img_file.write_bytes(base64.b64decode(st["image_jpeg_b64"]))
                    rec["saved_jpg"] = str(img_file)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    return True
                ok_img, _err_img, _ = rt.atomic_commit(
                    ev_session_id, ev_privacy_epoch, lambda: True, _pre_lock_hook=_pre_commit_hook,
                    request_context=request_context, persist_fn=_commit_local_img
                )
                if ok_img:
                    log_already_written = True
                else:
                    discarded_privacy = True
                    privacy_status_code = "discarded_privacy_epoch_changed"
    finally:
        if lease_id is not None:
            with rt._lock:
                rt.ring.release_pin(lease_id)
        if not log_already_written:
            # Sanitized privacy fallback: NEVER log window_title, ai_reply, saved_jpg, or free-text privacy reason!
            if discarded_privacy:
                safe_rec = {
                    "t_s": round(t_s, 1),
                    "event_id": ev_id,
                    "cloud_status": privacy_status_code or "discarded_privacy",
                    "attempt_made": attempt_made,
                    "ai_tokens": int(rec.get("ai_tokens") or 0),
                }
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(safe_rec, ensure_ascii=False) + "\n")
                rec = safe_rec
            else:
                def _commit_fallback_log():
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    return True
                ok_fb, _err_fb, _ = rt.atomic_commit(
                    ev_session_id, ev_privacy_epoch, lambda: True, request_context=request_context,
                    persist_fn=_commit_fallback_log,
                )
                if not ok_fb:
                    safe_rec = {
                        "t_s": round(t_s, 1),
                        "event_id": ev_id,
                        "cloud_status": "discarded_privacy_fallback",
                        "attempt_made": attempt_made,
                        "ai_tokens": int(rec.get("ai_tokens") or 0),
                    }
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(safe_rec, ensure_ascii=False) + "\n")
                    rec = safe_rec
    return rec


def main():
    ap = argparse.ArgumentParser(description="AVA v0.1.1 General Desktop Watch")
    ap.add_argument("--interactive", action="store_true", help="Interactive guided launcher")
    ap.add_argument("--window", default="", help="Substring of target window title (empty = interactive picker)")
    ap.add_argument("--full-screen", action="store_true", help="Watch primary full screen")
    ap.add_argument("--mode", choices=["sentry", "normal", "focus"], default="sentry", help="Initial temporal mode")
    ap.add_argument("--seconds", type=int, default=120, help="Observation duration in seconds")
    ap.add_argument("--task", default="盯住目标窗口的页面切换、进度变化、完成提示或报错弹窗；静止无变化时保持省流。", help="Task description")
    ap.add_argument("--cloud", action="store_true", help="Send changed frames to saved Bailian VLM (off = 0-token local test)")
    ap.add_argument("--save-images", action="store_true", help="Opt-in: save delivered overview JPEGs to disk (default OFF for privacy)")
    ap.add_argument("--max-calls", type=int, default=20, help="Hard cloud call cap")
    args = ap.parse_args()

    if args.interactive:
        print("=====================================================")
        print("  AVA v0.1.1 通用桌面/浏览器只读监控（隐私保护升级版）")
        print("=====================================================\n")
        ans = input("是否连接云端百炼模型看图并汇报？输入 y 开启，直接回车仅纯本地 0-Token 测试: ").strip().lower()
        if ans == "y":
            args.cloud = True
        dur_in = input("监控时长（秒，直接回车默认 120 秒）: ").strip()
        if dur_in.isdigit() and int(dur_in) >= 5:
            args.seconds = int(dur_in)

    hwnd = None
    if not args.full_screen and not args.window:
        wins = list_windows()
        if not wins:
            print("未检测到可见窗口，自动改用 --full-screen 或请从交互式桌面运行。")
            return
        print("\n=== 当前可见窗口（标 [隐私保护] 的窗口将自动拦截不上传） ===")
        for i, w in enumerate(wins[:20]):
            tag = " [隐私保护]" if w.get("sensitive") else ""
            print(f"  [{i:02d}] {w['title'][:52]}  ({w['size'][0]}x{w['size'][1]}){tag}")
        pick = input("\n输入窗口编号（推荐选单个窗口；直接回车=全屏监控）：").strip()
        if pick.isdigit() and int(pick) < len(wins[:20]):
            hwnd = wins[int(pick)]["hwnd"]
        else:
            args.full_screen = True

    base_url, model, api_key = load_saved_bailian() if args.cloud else ("", "", "")
    if args.cloud and not api_key:
        print("未找到已保存的 API Key，自动降级为纯本地 0-Token 观察模式。")
        args.cloud = False

    rt = AVARuntime(privacy_guard=True)
    start = rt.start_watch(
        window_title=args.window,
        hwnd=hwnd,
        full_screen=args.full_screen,
        allow_screen_fallback=False,
        capture_fps=2.0,
        temporal_mode=args.mode,
        spatial_mode="overview",
        ttl_s=args.seconds,
        task_description=args.task,
    )
    if not start["ok"]:
        print("启动失败：", start)
        return
    rt.budget.configure(channel_quotas={"sentry": {"max_calls": args.max_calls}})

    sess_dir = Path(__file__).resolve().parent / "sessions" / start["session_id"]
    sess_dir.mkdir(parents=True, exist_ok=True)
    log_path = sess_dir / "watch_log.jsonl"
    print(f"\n[AVA v0.1.1 已启动] 目标={start['target_title']}｜初始模式={args.mode}｜时长={args.seconds}s｜云端={'开启('+model+')' if args.cloud else '关闭(0 Token)'}｜落盘存图={'开启' if args.save_images else '关闭(隐私默认)'}")
    print(f"日志目录：{sess_dir}")
    print("按 Ctrl+C 可随时一键停止。\n")

    t_end = time.time() + args.seconds
    t0_mono_ms = int(time.perf_counter() * 1000)
    last_ev_id = None
    last_warn_state = None
    budget_notified = False
    attempts = 0
    calls = 0
    cloud_errors = 0
    tot_tok = 0
    stop_requested = {"flag": False}

    def _on_signal(_signum, _frame):
        stop_requested["flag"] = True
        raise KeyboardInterrupt()

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig_obj = getattr(signal, sig_name, None)
        if sig_obj is not None:
            try:
                signal.signal(sig_obj, _on_signal)
            except Exception:
                pass

    try:
        while time.time() < t_end and not stop_requested["flag"]:
            budget_exhausted = bool(args.cloud and attempts >= args.max_calls)
            if budget_exhausted:
                st = rt.get_state(include_image=False, read_only_latest=True)
                if not budget_notified:
                    budget_notified = True
                    print(f"[预算护栏] 已达云端上限 ({attempts}/{args.max_calls})，切入只读最新状态模式（不再编图/发图）。")
                time.sleep(1.0)
                continue

            st = rt.get_state(include_image=True, enforce_settle=True)
            if not st.get("ok"):
                obs = st.get("observation_state") or st.get("capture_status")
                if obs != last_warn_state:
                    last_warn_state = obs
                    print(f"[流异常告警] capture_status={st.get('capture_status')} error={st.get('error')} (不会拿旧帧冒充正常)")
                time.sleep(1.0)
                continue
            last_warn_state = None

            if st.get("privacy_blocked"):
                if last_ev_id != "PRIVACY":
                    last_ev_id = "PRIVACY"
                    print(f"[隐私护栏] 命中敏感窗口（{st.get('image_omitted_reason')}），已暂停采图与上传。")
                time.sleep(1.0)
                continue

            ev_id = st.get("event_id")
            if ev_id is None or ev_id == last_ev_id:
                time.sleep(0.4)
                continue
            last_ev_id = ev_id

            counters = {"calls": calls, "attempts": attempts, "cloud_errors": cloud_errors, "tot_tok": tot_tok}
            process_sentry_event(
                rt,
                st,
                sess_dir=sess_dir,
                log_path=log_path,
                owns_policy=True,
                t0_mono_ms=t0_mono_ms,
                cloud=args.cloud,
                save_images=args.save_images,
                mode=args.mode,
                task=args.task,
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_calls=args.max_calls,
                counters=counters,
            )
            calls = counters["calls"]
            attempts = counters["attempts"]
            cloud_errors = counters["cloud_errors"]
            tot_tok = counters["tot_tok"]
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在立即停止...")

    end = rt.stop_watch()
    summary = {
        "session_dir": str(sess_dir),
        "target_title": start["target_title"],
        "mode": args.mode,
        "cloud": args.cloud,
        "save_images": args.save_images,
        "model": model if args.cloud else None,
        "capture_status": end["capture_status"],
        "last_capture_error": end.get("last_capture_error", ""),
        "stats": end["stats"],
        "ram_mb": end["ram_mb"],
        "cloud_attempts": attempts,
        "cloud_calls": calls,
        "cloud_errors": cloud_errors,
        "cloud_tokens": tot_tok,
    }
    (sess_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== AVA v0.1.1 本次运行汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit("Launch AVA-5.14.2.cmd to manage permissions.")
