"""Optional Windows OCR for stable foreground frames. Pixels go through an anonymous pipe."""
import os,re,subprocess,threading
from pathlib import Path
COMMAND=r"""
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$method=[System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation' + [char]96 + '1' } | Select-Object -First 1
function ReadOperation($op,[type]$type){
 $job=$method.MakeGenericMethod($type).Invoke($null,@($op))
 $job.GetAwaiter().GetResult()
}
$engine=[Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if(!$engine){exit 2}
$mem=New-Object IO.MemoryStream
[Console]::OpenStandardInput().CopyTo($mem)
$mem.Position=0
$stream=[System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($mem)
$dec=ReadOperation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$img=ReadOperation ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$r=ReadOperation ($engine.RecognizeAsync($img)) ([Windows.Media.Ocr.OcrResult])
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
foreach($line in $r.Lines){
 $x=$line.Text -replace '\s',''
 if($x -match '^(第[一二三四五六七八九十百0-9]{1,4}[题章页]|例题[0-9]{1,3}|(?:Error|错误码)[:：]?[0-9]{2,5})(?![0-9])'){
   [Console]::Write($Matches[1]);break
 }
}
"""

def recognize(data,stop):
    exe=Path(os.environ['WINDIR'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
    if stop.is_set():return ''
    with subprocess.Popen([str(exe),'-NoProfile','-NonInteractive','-Command',COMMAND],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        try:
            for i in range(32):
                if stop.is_set():return ''
                try:
                    out,_=proc.communicate(data if not i else None,timeout=.25)
                    if proc.returncode:raise RuntimeError('OCR unavailable')
                    val=out.decode('utf8').strip()
                    return val if re.fullmatch(r'(第[一二三四五六七八九十百0-9]{1,4}[题章页]|例题[0-9]{1,3}|(?:Error|错误码)[:：]?[0-9]{2,5})',val,re.I) else ''
                except subprocess.TimeoutExpired:pass
            raise RuntimeError('OCR timeout')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()

def schedule(d,s,t,valid):
    b=s.book
    if not (b and b.ocr and b.live and b.still is not None and t-b.still>=3000 and not b.scanned
            and t-b.scan_at>=20000 and t-getattr(d,'_scan_at',-100000)>=15000 and not getattr(d,'_scanning',False)
            and s.current and s.pos and not s.pos.covers):return
    if not valid():return
    d._scan_at=b.scan_at=t
    d._scanning=b.scanned=True
    b.scan_state='本机识别中'
    b.cancel_scan=cancel=threading.Event()
    generation=s.epoch
    still=b.still
    frame=s.current.frame_id
    def current():
        return (not d.stop.is_set() and not cancel.is_set() and not d.paused and d.sources.get(s.label) is s
                and s.epoch==generation and s.book is b and b.ocr and b.live and b.still==still
                and s.pos and not s.pos.covers and s.ring.get(frame) and b.spans and d.now()-s.seen<=1250 and valid())
    def scan():
        try:
            with d.lock:
                if not current():return
                data=s.ring.get(frame).jpeg_bytes
            result=recognize(data,cancel)
            with d.lock:
                if current():
                    b.scan_state='识别到局部文字' if result else '未识别到题号或错误码'
                    if result:b.spans[-1].note=result
        except Exception:
            with d.lock:
                if s.book is b:b.scan_state='识别不可用，已退回时间线';b.ocr=False
        finally:
            with d.lock:
                d._scanning=False
                if s.book is b and b.scan_state=='本机识别中':b.scan_state='画面变化，已丢弃'
    threading.Thread(target=scan,daemon=True).start()
