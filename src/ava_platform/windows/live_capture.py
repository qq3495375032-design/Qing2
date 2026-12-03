"""Safe zero-injection Windows window capture implementing AVA FrameSource."""

from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Iterator
from ctypes import wintypes
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ava_core.contracts.models import DomainType, Frame
from ava_core.hashing import sha256_bytes
from ava_core.perception.masking import PrivacyMask
from ava_core.sources.base import LoadedFrame

PW_RENDERFULLCONTENT = 0x00000002
DIB_RGB_COLORS = 0
BI_RGB = 0


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    width: int
    height: int


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


_DPI_INITIALIZED = False
_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)


def _ensure_dpi_aware() -> None:
    """Enable Per-Monitor V2 DPI awareness so GetWindowRect returns physical pixels."""
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED or sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    try:
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if not user32.SetProcessDpiAwarenessContext(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
            user32.SetProcessDPIAware()
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
    _DPI_INITIALIZED = True


def _require_windows() -> None:
    if sys.platform != "win32":
        raise RuntimeError("ava_platform.windows.live_capture requires Windows (win32)")
    _ensure_dpi_aware()


def list_visible_windows(min_size: int = 100) -> list[WindowInfo]:
    """Enumerate visible top-level desktop windows with non-empty titles."""
    _require_windows()
    user32 = ctypes.windll.user32
    results: list[WindowInfo] = []

    enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w >= min_size and h >= min_size:
            results.append(WindowInfo(hwnd=int(hwnd), title=title, width=w, height=h))
        return True

    user32.EnumWindows(enum_proc_t(_cb), 0)
    return results


def find_window_by_title(substring: str) -> WindowInfo:
    """Find the first visible window whose title contains substring (case-insensitive)."""
    needle = substring.strip().lower()
    if not needle:
        raise ValueError("Window title substring cannot be empty")
    matches = [w for w in list_visible_windows() if needle in w.title.lower()]
    if not matches:
        raise LookupError(f"No visible window matching title substring: {substring!r}")
    return matches[0]


def _configure_win32_prototypes() -> tuple[ctypes.WinDLL, ctypes.WinDLL]:
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowDC.argtypes = [wintypes.HWND]
    user32.GetWindowDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL

    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.POINTER(_BITMAPINFO),
        wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    return user32, gdi32


def capture_window_rgb(hwnd: int, max_width: int | None = 960) -> np.ndarray:
    """Capture a single window frame via PrintWindow(PW_RENDERFULLCONTENT) as RGB uint8."""
    _require_windows()
    user32, gdi32 = _configure_win32_prototypes()

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError(f"Failed to query window rect for hwnd={hwnd}")
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Window hwnd={hwnd} has invalid size {w}x{h}")

    hwnd_dc = user32.GetWindowDC(hwnd)
    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
    old_bmp = gdi32.SelectObject(mem_dc, bmp)
    try:
        ok = user32.PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT)
        if not ok:
            ok = user32.PrintWindow(hwnd, mem_dc, 0)
        if not ok:
            raise RuntimeError(f"PrintWindow failed for hwnd={hwnd}")

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        raw = ctypes.create_string_buffer(w * h * 4)
        lines = gdi32.GetDIBits(mem_dc, bmp, 0, h, raw, ctypes.byref(bmi), DIB_RGB_COLORS)
        if lines == 0:
            raise RuntimeError(f"GetDIBits failed for hwnd={hwnd}")

        bgra = np.frombuffer(raw.raw, dtype=np.uint8).reshape((h, w, 4))
        rgb = np.ascontiguousarray(bgra[:, :, 2::-1], dtype=np.uint8)
    finally:
        gdi32.SelectObject(mem_dc, old_bmp)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)

    if max_width is not None and w > max_width:
        scale = max_width / float(w)
        new_h = max(1, int(round(h * scale)))
        pil_img = Image.fromarray(rgb, mode="RGB").resize((max_width, new_h), Image.Resampling.BILINEAR)
        rgb = np.asarray(pil_img, dtype=np.uint8)
    return rgb


class LiveWindowSource:
    """Windows FrameSource capturing a user-selected window at controlled FPS and resolution."""

    def __init__(
        self,
        window_title: str,
        recording_id: str,
        domain: DomainType = "game_screen",
        fps: float = 2.0,
        duration_s: float = 60.0,
        max_width: int | None = 960,
        privacy_mask: PrivacyMask | None = None,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        if duration_s <= 0:
            raise ValueError("duration_s must be > 0")
        self.window = find_window_by_title(window_title)
        self._recording_id = recording_id
        self.domain = domain
        self.fps = float(fps)
        self.duration_s = float(duration_s)
        self.max_width = max_width
        self.privacy_mask = privacy_mask if privacy_mask is not None else PrivacyMask()
        self._last_rel_ms = 0

    @property
    def recording_id(self) -> str:
        return self._recording_id

    @property
    def duration_ms(self) -> int:
        return self._last_rel_ms

    def frames(self) -> Iterator[LoadedFrame]:
        interval_s = 1.0 / self.fps
        start_mono = time.monotonic()
        end_mono = start_mono + self.duration_s
        idx = 0

        while True:
            now = time.monotonic()
            if idx > 0 and now >= end_mono:
                break

            rgb = capture_window_rgb(self.window.hwnd, max_width=self.max_width)
            if self.privacy_mask.active:
                rgb = self.privacy_mask.apply(rgb)

            cap_mono = time.monotonic()
            rel_ms = int(round((cap_mono - start_mono) * 1000.0))
            mono_ms = int(round(cap_mono * 1000.0))
            self._last_rel_ms = rel_ms
            h, w = rgb.shape[:2]

            frame = Frame(
                frame_id=f"{self._recording_id}:f{idx:06d}",
                recording_id=self._recording_id,
                source_id=f"win32_hwnd:{self.window.hwnd}",
                domain=self.domain,
                source_frame_index=idx,
                timestamp_relative_ms=rel_ms,
                timestamp_monotonic_ms=mono_ms,
                width=w,
                height=h,
                pixel_format="RGB",
                image_ref=f"frame_{idx:06d}.png",
                image_sha256=sha256_bytes(rgb.tobytes()),
                source_metadata={
                    "window_title": self.window.title,
                    "capture_api": "PrintWindow_PW_RENDERFULLCONTENT",
                    "target_fps": self.fps,
                    "max_width": self.max_width,
                    "privacy_mask_applied": self.privacy_mask.active,
                },
            )
            yield LoadedFrame(frame=frame, image=rgb)
            idx += 1

            next_tick = start_mono + idx * interval_s
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0 and next_tick < end_mono:
                time.sleep(sleep_s)
            elif next_tick >= end_mono:
                break
