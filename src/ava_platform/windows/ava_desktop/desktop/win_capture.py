"""Read-only Windows window enumeration and lightweight screen/window capture.

Zero third-party dependencies beyond Pillow (PIL) + Windows ctypes.
Never sends mouse/keyboard input or reads target process memory.

Privacy & Safety Guardrails (v0.1.1):
- Single-window capture NEVER silently falls back to desktop ImageGrab (which could
  accidentally capture overlapping private windows) unless allow_screen_fallback=True.
- Explicit capture_status returned: 'ok' | 'window_closed' | 'capture_failed' | 'hw_black_no_fallback'.
- Built-in sensitive window-title blocklist (login/password/bank/pay/OTP/password managers).
"""
import ctypes
import ctypes.wintypes as wt
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageGrab


user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

# Explicit 64-bit Win32 signatures so 64-bit HWND/HDC handles never truncate
user32.EnumWindows.argtypes = [WNDENUMPROC, wt.LPARAM]
user32.EnumWindows.restype = wt.BOOL
user32.IsWindow.argtypes = [wt.HWND]
user32.IsWindow.restype = wt.BOOL
user32.IsWindowVisible.argtypes = [wt.HWND]
user32.IsWindowVisible.restype = wt.BOOL
user32.IsIconic.argtypes = [wt.HWND]
user32.IsIconic.restype = wt.BOOL
user32.GetWindowTextLengthW.argtypes = [wt.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.GetWindowRect.restype = wt.BOOL
user32.GetWindowDC.argtypes = [wt.HWND]
user32.GetWindowDC.restype = wt.HDC
user32.GetForegroundWindow.argtypes = []
user32.GetForegroundWindow.restype = wt.HWND
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.GetWindowThreadProcessId.restype = wt.DWORD
user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
user32.ReleaseDC.restype = ctypes.c_int
user32.PrintWindow.argtypes = [wt.HWND, wt.HDC, wt.UINT]
user32.PrintWindow.restype = wt.BOOL

gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
gdi32.CreateCompatibleDC.restype = wt.HDC
gdi32.CreateCompatibleBitmap.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int]
gdi32.CreateCompatibleBitmap.restype = wt.HBITMAP
gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
gdi32.SelectObject.restype = wt.HGDIOBJ
gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
gdi32.DeleteObject.restype = wt.BOOL
gdi32.DeleteDC.argtypes = [wt.HDC]
gdi32.DeleteDC.restype = wt.BOOL
gdi32.GetDIBits.argtypes = [wt.HDC, wt.HBITMAP, wt.UINT, wt.UINT, ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
gdi32.GetDIBits.restype = ctypes.c_int

kernel32.GetCurrentProcess.argtypes = []
kernel32.GetCurrentProcess.restype = wt.HANDLE
kernel32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
kernel32.SetPriorityClass.restype = wt.BOOL
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.CloseHandle.restype = wt.BOOL
kernel32.GetProcessTimes.argtypes = [
    wt.HANDLE,
    ctypes.POINTER(wt.FILETIME),
    ctypes.POINTER(wt.FILETIME),
    ctypes.POINTER(wt.FILETIME),
    ctypes.POINTER(wt.FILETIME),
]
kernel32.GetProcessTimes.restype = wt.BOOL

try:
    user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    user32.SetProcessDpiAwarenessContext.restype = wt.BOOL
    _dpi_v2 = bool(user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)))
except Exception:
    _dpi_v2 = False
if not _dpi_v2:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


SENSITIVE_TITLE_KEYWORDS = (
    "登录", "登陆", "密码", "验证码", "支付", "收银台", "网银", "银行",
    "login", "log in", "sign in", "signin", "password", "passcode", "otp",
    "1password", "bitwarden", "keepass", "lastpass", "dashlane", "keychain",
    "alipay", "wechat pay", "checkout", "oauth", "authenticator", "wallet",
)


def is_sensitive_title(title: str) -> Tuple[bool, str]:
    low = (title or "").strip().lower()
    if not low:
        return False, ""
    for kw in SENSITIVE_TITLE_KEYWORDS:
        if kw in low:
            return True, kw
    return False, ""


def set_below_normal_priority() -> None:
    """Keep AVA polite on consumer 4-core / 8GB laptops (BELOW_NORMAL_PRIORITY_CLASS)."""
    try:
        BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        handle = kernel32.GetCurrentProcess()
        kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD),
        ("biWidth", wt.LONG),
        ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD),
        ("biBitCount", wt.WORD),
        ("biCompression", wt.DWORD),
        ("biSizeImage", wt.DWORD),
        ("biXPelsPerMeter", wt.LONG),
        ("biYPelsPerMeter", wt.LONG),
        ("biClrUsed", wt.DWORD),
        ("biClrImportant", wt.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wt.DWORD * 3),
    ]


def try_get_window_title(hwnd: int) -> Tuple[bool, str]:
    """Read a window's title while strictly distinguishing API failure from genuinely empty title."""
    try:
        ctypes.set_last_error(0)
        length = user32.GetWindowTextLengthW(hwnd)
        err_len = ctypes.get_last_error()
        if length < 0 or (length == 0 and err_len != 0):
            return False, ""
        if length == 0:
            return True, ""
        buf = ctypes.create_unicode_buffer(length + 1)
        ctypes.set_last_error(0)
        copied = user32.GetWindowTextW(hwnd, buf, length + 1)
        if copied <= 0:
            return False, ""
        return True, buf.value.strip()
    except Exception:
        return False, ""


def get_window_title(hwnd: int) -> str:
    ok, title = try_get_window_title(hwnd)
    return title if ok else ""


def try_get_window_rect(hwnd: int) -> Tuple[bool, Tuple[int, int, int, int]]:
    """Read a window's rect while strictly distinguishing Win32 API failure from zero-size helper windows."""
    try:
        rect = wt.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return False, (0, 0, 0, 0)
        return True, (rect.left, rect.top, rect.right, rect.bottom)
    except Exception:
        return False, (0, 0, 0, 0)


def get_window_rect(hwnd: int) -> Tuple[int, int, int, int]:
    ok, rect = try_get_window_rect(hwnd)
    return rect if ok else (0, 0, 0, 0)


def get_process_create_time(pid: int) -> Optional[int]:
    """Return 64-bit Win32 process creation FILETIME to detect HWND/PID recycling."""
    if not pid or int(pid) <= 0:
        return None
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h = None
    try:
        h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return None
        ct = wt.FILETIME()
        et = wt.FILETIME()
        kt = wt.FILETIME()
        ut = wt.FILETIME()
        if not kernel32.GetProcessTimes(h, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
            return None
        val = (int(ct.dwHighDateTime) << 32) | int(ct.dwLowDateTime)
        return val if val > 0 else None
    except Exception:
        return None
    finally:
        if h:
            try:
                kernel32.CloseHandle(h)
            except Exception:
                pass


def get_window_identity(hwnd: Optional[int]) -> Dict[str, Any]:
    """Return Windows identity tuple (source_hwnd, source_pid, source_process_create_time) for an HWND."""
    if not hwnd:
        return {"source_hwnd": None, "source_pid": None, "source_process_create_time": None}
    ihwnd = int(hwnd)
    pid_val = wt.DWORD(0)
    try:
        tid = user32.GetWindowThreadProcessId(ihwnd, ctypes.byref(pid_val))
        pid = int(pid_val.value) if (tid and pid_val.value) else None
    except Exception:
        pid = None
    ct = get_process_create_time(pid) if pid else None
    return {
        "source_hwnd": ihwnd,
        "source_pid": pid,
        "source_process_create_time": ct,
    }


def build_window_target_id(hwnd: Optional[int], pid: Optional[int], create_time: Optional[int]) -> str:
    if hwnd is None:
        return "desktop_capture"
    parts = [f"window:{int(hwnd)}"]
    if pid is not None:
        parts.append(f"pid:{int(pid)}")
    if create_time is not None:
        parts.append(f"ct:{int(create_time)}")
    return ":".join(parts)


def list_all_visible_window_titles() -> Tuple[Optional[List[Tuple[int, str]]], str]:
    """Enumerate ALL visible non-minimized windows for conservative full-screen privacy checks.

    Any per-window rect or title Win32 read failure aborts and returns (None, fixed_error_code)
    so unreadable windows are NEVER silently skipped!
    """
    out: List[Tuple[int, str]] = []
    read_error: Dict[str, Optional[str]] = {"code": None}

    def _cb(hwnd, _lparam):
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            if user32.IsIconic(hwnd):
                return True
            ok_r, (l, t, r, b) = try_get_window_rect(hwnd)
            if not ok_r:
                read_error["code"] = "visible_window_rect_read_failed"
                return False
            if (r - l) <= 0 or (b - t) <= 0:
                return True
            ok_t, title = try_get_window_title(hwnd)
            if not ok_t:
                read_error["code"] = "visible_window_title_read_failed"
                return False
            if title:
                out.append((int(hwnd), title))
            return True
        except Exception:
            read_error["code"] = "visible_windows_unverifiable"
            return False

    try:
        ok = user32.EnumWindows(WNDENUMPROC(_cb), 0)
        if read_error["code"] is not None:
            return None, read_error["code"]
        if not ok:
            return None, "visible_windows_enum_failed"
        return out, "ok"
    except Exception:
        return None, "visible_windows_unverifiable"


def _probe_visible_windows_privacy(visible_windows_fn=None) -> Tuple[bool, str, Optional[int]]:
    """Conservatively check ALL visible desktop windows for sensitive titles.

    Returns a fixed reason and a process-local incident fingerprint, never raw titles.
    If enumeration or any single visible window's rect/title read fails, conservatively blocks!
    """
    try:
        raw = visible_windows_fn() if visible_windows_fn is not None else list_all_visible_window_titles()
    except Exception:
        return True, "visible_windows_unverifiable", None

    if isinstance(raw, tuple) and len(raw) == 2 and (raw[0] is None or isinstance(raw[0], list)) and isinstance(raw[1], str):
        wins, status_code = raw
    else:
        wins, status_code = raw, "visible_windows_unverifiable"

    if wins is None:
        return True, status_code or "visible_windows_unverifiable", None

    sensitive = set()
    for item in wins:
        hwnd, title = item[:2] if isinstance(item, (tuple, list)) and len(item) >= 2 else (None, str(item))
        sens, category = is_sensitive_title(title)
        if sens:
            sensitive.add((hwnd, category))
    if sensitive:
        return True, "visible_sensitive_window", hash(frozenset(sensitive))
    return False, "", None


def check_visible_windows_privacy(visible_windows_fn=None) -> Tuple[bool, str]:
    blocked, reason, _ = _probe_visible_windows_privacy(visible_windows_fn)
    return blocked, reason


def list_windows(filter_text: str = "") -> List[Dict]:
    """List visible top-level windows with non-empty titles."""
    results: List[Dict] = []
    needle = (filter_text or "").strip().lower()

    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        if user32.IsIconic(hwnd):
            return True
        title = get_window_title(hwnd)
        if not title:
            return True
        if needle and needle not in title.lower():
            return True
        l, t, r, b = get_window_rect(hwnd)
        w, h = r - l, b - t
        if w < 120 or h < 80:
            return True
        sens, kw = is_sensitive_title(title)
        wid = get_window_identity(int(hwnd))
        results.append({
            "hwnd": int(hwnd),
            "pid": wid["source_pid"],
            "process_create_time": wid["source_process_create_time"],
            "identity_verifiable": bool(wid["source_pid"] is not None and wid["source_process_create_time"] is not None),
            "capture_target_id": build_window_target_id(int(hwnd), wid["source_pid"], wid["source_process_create_time"]),
            "title": title,
            "rect": [l, t, r, b],
            "size": [w, h],
            "sensitive": sens,
        })
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    return results


def find_window(title_substring: str = "", hwnd: Optional[int] = None) -> Optional[Dict]:
    if hwnd is not None and user32.IsWindow(int(hwnd)):
        ihwnd = int(hwnd)
        title = get_window_title(ihwnd)
        l, t, r, b = get_window_rect(ihwnd)
        wid = get_window_identity(ihwnd)
        return {
            "hwnd": ihwnd,
            "pid": wid["source_pid"],
            "process_create_time": wid["source_process_create_time"],
            "capture_target_id": build_window_target_id(ihwnd, wid["source_pid"], wid["source_process_create_time"]),
            "title": title,
            "rect": [l, t, r, b],
            "size": [r - l, b - t],
        }
    if title_substring:
        matches = list_windows(title_substring)
        if matches:
            return matches[0]
    return None


def _is_mostly_black(im: Image.Image) -> bool:
    # Sparse text or icons on black can have a very low average brightness.
    # Reject flat black and tiny isolated noise, retain visible dark UI detail.
    with im.convert("L") as gray:
        hist = gray.histogram()
    count = sum(hist)
    return (sum(i*n for i,n in enumerate(hist)) < 4*count
            and sum(hist[16:]) < max(16, (count+1999)//2000))


def capture_window_printwindow(hwnd: int) -> Optional[Image.Image]:
    """Capture a single window via Win32 PrintWindow (never captures overlapping windows)."""
    l, t, r, b = get_window_rect(hwnd)
    w, h = r - l, b - t
    if w <= 0 or h <= 0:
        return None
    hwnd_dc = user32.GetWindowDC(hwnd)
    if not hwnd_dc:
        return None
    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    if not mem_dc:
        user32.ReleaseDC(hwnd, hwnd_dc)
        return None
    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
    if not bmp:
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)
        return None
    old_bmp = gdi32.SelectObject(mem_dc, bmp)
    try:
        if not old_bmp:
            return None
        PW_RENDERFULLCONTENT = 2
        ok = user32.PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT)
        if not ok:
            ok = user32.PrintWindow(hwnd, mem_dc, 0)
        if not ok:
            return None
        # GetDIBits requires the source bitmap to be deselected first.
        if not gdi32.SelectObject(mem_dc, old_bmp):
            return None
        old_bmp = None
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0
        buf = ctypes.create_string_buffer(w * h * 4)
        bits = gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
        if bits != h:
            return None
        return Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1).copy()
    finally:
        if old_bmp:
            gdi32.SelectObject(mem_dc, old_bmp)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)


def capture_target_with_identity(
    hwnd: Optional[int] = None,
    allow_screen_fallback: bool = False,
    visible_windows_fn=None,
    expected_pid: Optional[int] = None,
    expected_process_create_time: Optional[int] = None,
    authorize_grab=None,
) -> Tuple[Optional[Image.Image], str, str, Dict[str, Any]]:
    """Capture target window (or primary desktop if hwnd is None) with full verified source identity.

    Returns (RGB Image or None, title, capture_status, identity_meta).
    - Full-screen mode is ALWAYS explicitly marked capture_mode='desktop_capture',
      capture_target_id='desktop_capture' (NEVER pretends to be a single window!), while also
      recording & verifying foreground (source_hwnd, source_pid, source_process_create_time)
      before & after ImageGrab.
    - Single-window mode verifies (hwnd, pid, process_create_time) against expected_pid /
      expected_process_create_time before & after PrintWindow to detect HWND recycling!
    """
    if hwnd is None:
        fg_hwnd_before = user32.GetForegroundWindow()
        fg_id_before = get_window_identity(fg_hwnd_before) if fg_hwnd_before else {
            "source_hwnd": None, "source_pid": None, "source_process_create_time": None
        }
        meta_before = {
            "capture_mode": "desktop_capture",
            "capture_target_id": "desktop_capture",
            **fg_id_before,
            "window_id": (
                f"desktop_capture:{build_window_target_id(fg_id_before['source_hwnd'], fg_id_before['source_pid'], fg_id_before['source_process_create_time'])}"
                if fg_id_before["source_hwnd"] is not None else "desktop_capture:none"
            ),
        }
        if not fg_hwnd_before:
            return None, "WINDOW_IDENTITY_UNVERIFIABLE", "window_identity_unverifiable", meta_before
        if fg_id_before["source_pid"] is None or fg_id_before["source_process_create_time"] is None:
            return None, "WINDOW_IDENTITY_UNVERIFIABLE", "window_identity_unverifiable", meta_before
        ok_fg_b, fg_title_before = try_get_window_title(fg_hwnd_before)
        if not ok_fg_b:
            return None, "REDACTED_PRIVACY_BLOCKED", "privacy_blocked_before_grab", meta_before
        full_title_before = f"FULL_SCREEN ({fg_title_before})" if fg_title_before else "FULL_SCREEN"
        sens_before, category_before = is_sensitive_title(full_title_before)
        if sens_before:
            meta_before["_privacy_incident"] = hash(frozenset({(fg_hwnd_before, category_before)}))
            return None, "REDACTED_PRIVACY_BLOCKED", "privacy_blocked_before_grab", meta_before
        vis_blocked_before, vis_reason_before, marker_before = _probe_visible_windows_privacy(visible_windows_fn)
        if vis_blocked_before:
            meta_before["_privacy_incident"] = marker_before
            return None, "REDACTED_PRIVACY_BLOCKED", vis_reason_before, meta_before
        try:
            im = ImageGrab.grab().convert("RGB")
        except Exception:
            return None, full_title_before, "capture_failed", meta_before
        fg_hwnd_after = user32.GetForegroundWindow()
        fg_id_after = get_window_identity(fg_hwnd_after) if fg_hwnd_after else {
            "source_hwnd": None, "source_pid": None, "source_process_create_time": None
        }
        meta_after = {
            "capture_mode": "desktop_capture",
            "capture_target_id": "desktop_capture",
            **fg_id_after,
            "window_id": (
                f"desktop_capture:{build_window_target_id(fg_id_after['source_hwnd'], fg_id_after['source_pid'], fg_id_after['source_process_create_time'])}"
                if fg_id_after["source_hwnd"] is not None else "desktop_capture:none"
            ),
        }
        if not fg_hwnd_after:
            im.close()
            return None, "WINDOW_IDENTITY_UNVERIFIABLE", "window_identity_unverifiable", meta_after
        if fg_id_after["source_pid"] is None or fg_id_after["source_process_create_time"] is None:
            im.close()
            return None, "WINDOW_IDENTITY_UNVERIFIABLE", "window_identity_unverifiable", meta_after
        ok_fg_a, fg_title_after = try_get_window_title(fg_hwnd_after)
        if not ok_fg_a:
            im.close()
            return None, "REDACTED_PRIVACY_BLOCKED", "privacy_blocked_after_grab", meta_after
        full_title_after = f"FULL_SCREEN ({fg_title_after})" if fg_title_after else "FULL_SCREEN"
        sens_after, category_after = is_sensitive_title(full_title_after)
        if sens_after:
            im.close()
            meta_after["_privacy_incident"] = hash(frozenset({(fg_hwnd_after, category_after)}))
            return None, "REDACTED_PRIVACY_BLOCKED", "privacy_blocked_after_grab", meta_after
        vis_blocked_after, vis_reason_after, marker_after = _probe_visible_windows_privacy(visible_windows_fn)
        if vis_blocked_after:
            im.close()
            meta_after["_privacy_incident"] = marker_after
            return None, "REDACTED_PRIVACY_BLOCKED", vis_reason_after, meta_after
        if (
            fg_hwnd_after != fg_hwnd_before
            or fg_title_after != fg_title_before
            or fg_id_after != fg_id_before
        ):
            im.close()
            return None, "REDACTED_TITLE_MISMATCH", "title_window_mismatch", meta_after
        return im, full_title_after, "ok", meta_after

    ihwnd = int(hwnd)
    if not user32.IsWindow(ihwnd):
        empty_meta = {
            "capture_mode": "single_window",
            "capture_target_id": build_window_target_id(ihwnd, expected_pid, expected_process_create_time),
            "source_hwnd": ihwnd,
            "source_pid": None,
            "source_process_create_time": None,
            "window_id": build_window_target_id(ihwnd, expected_pid, expected_process_create_time),
        }
        return None, "WINDOW_CLOSED", "window_closed", empty_meta

    id_before = get_window_identity(ihwnd)
    target_id_before = build_window_target_id(ihwnd, id_before["source_pid"], id_before["source_process_create_time"])
    meta_before = {
        "capture_mode": "single_window",
        "capture_target_id": target_id_before,
        "window_id": target_id_before,
        **id_before,
    }
    # Conservative identity guard: NEVER deliver bound single-window pixels if PID or process_create_time is unreadable!
    if id_before["source_pid"] is None or id_before["source_process_create_time"] is None:
        return None, "WINDOW_IDENTITY_UNVERIFIABLE", "window_identity_unverifiable", meta_before
    if expected_pid is not None and id_before["source_pid"] != expected_pid:
        return None, "WINDOW_RECYCLED", "window_recycled_mismatch", meta_before
    if expected_process_create_time is not None and id_before["source_process_create_time"] != expected_process_create_time:
        return None, "WINDOW_RECYCLED", "window_recycled_mismatch", meta_before

    ok_tb, title_before = try_get_window_title(ihwnd)
    if not ok_tb:
        return None, "REDACTED_PRIVACY_BLOCKED", "privacy_blocked_before_grab", meta_before
    sens_before, category_before = is_sensitive_title(title_before)
    if sens_before:
        meta_before["_privacy_incident"] = hash(frozenset({(ihwnd, category_before)}))
        return None, "REDACTED_PRIVACY_BLOCKED", "privacy_blocked_before_grab", meta_before

    if authorize_grab is not None and not authorize_grab():
        return None, "REDACTED", "authorization_revoked", meta_before
    im = capture_window_printwindow(ihwnd)
    if not user32.IsWindow(ihwnd):
        if im is not None:
            im.close()
        return None, "WINDOW_CLOSED", "window_closed", meta_before

    id_after = get_window_identity(ihwnd)
    target_id_after = build_window_target_id(ihwnd, id_after["source_pid"], id_after["source_process_create_time"])
    meta_after = {
        "capture_mode": "single_window",
        "capture_target_id": target_id_after,
        "window_id": target_id_after,
        **id_after,
    }
    if id_after["source_pid"] is None or id_after["source_process_create_time"] is None:
        if im is not None:
            im.close()
        return None, "WINDOW_IDENTITY_UNVERIFIABLE", "window_identity_unverifiable", meta_after
    if id_after != id_before:
        if im is not None:
            im.close()
        return None, "WINDOW_RECYCLED", "window_recycled_mismatch", meta_after

    ok_ta, title_after = try_get_window_title(ihwnd)
    if not ok_ta:
        if im is not None:
            im.close()
        return None, "REDACTED_PRIVACY_BLOCKED", "privacy_blocked_after_grab", meta_after
    sens_after, category_after = is_sensitive_title(title_after)
    if sens_after:
        if im is not None:
            im.close()
        meta_after["_privacy_incident"] = hash(frozenset({(ihwnd, category_after)}))
        return None, "REDACTED_PRIVACY_BLOCKED", "privacy_blocked_after_grab", meta_after
    if title_after != title_before:
        if im is not None:
            im.close()
        return None, "REDACTED_TITLE_MISMATCH", "title_window_mismatch", meta_after

    if im is not None and not _is_mostly_black(im):
        return im, title_after, "ok", meta_after

    # Privacy guardrail: NEVER silently grab desktop bbox over a single window unless explicitly enabled!
    if allow_screen_fallback:
        l, t, r, b = get_window_rect(ihwnd)
        if r > l and b > t:
            try:
                im2 = ImageGrab.grab(bbox=(l, t, r, b)).convert("RGB")
                ok_tc, t_check = try_get_window_title(ihwnd)
                id_check = get_window_identity(ihwnd)
                if not ok_tc or is_sensitive_title(t_check)[0] or t_check != title_after or id_check != id_after:
                    im2.close()
                    return None, "REDACTED_TITLE_MISMATCH", "title_window_mismatch", meta_after
                return im2, title_after, "ok", meta_after
            except Exception:
                return None, title_after, "capture_failed", meta_after
    if im is not None:
        im.close()
        if authorize_grab is not None:
            return None, title_after, "window_black_frame", meta_after
    return None, title_after, "hw_black_no_fallback", meta_after


def capture_target(
    hwnd: Optional[int] = None,
    allow_screen_fallback: bool = False,
    visible_windows_fn=None,
) -> Tuple[Optional[Image.Image], str, str]:
    """Backward-compatible 3-tuple wrapper around capture_target_with_identity()."""
    im, title, status, _meta = capture_target_with_identity(
        hwnd=hwnd,
        allow_screen_fallback=allow_screen_fallback,
        visible_windows_fn=visible_windows_fn,
    )
    return im, title, status
