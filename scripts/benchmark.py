#!/usr/bin/env python3
"""Run the full KUH benchmark and write docs/BENCHMARKS.md.

Measures:
  1. environment and model files
  2. inference speed, memory and load time (F32 / Q8_0 / Q4_0)
  3. model accuracy on curated facts and math (model only, 60 questions)
  4. offline knowledge base: retrieval over all fact questions, agent with KB on/off
  5. calculator correctness and HTTP endpoint latency
  6. file extraction tools
  7. image OCR and speech (TTS + ASR) with local tesseract, whisper-cli, espeak-ng
  8. web search latency (network, one query)
  9. Blood knowledge-base port (tests, binary size, query latency, parity)
 10. Rattle calculator port (tests, proof, binary size, parity)

Usage: python3 scripts/benchmark.py [--out docs/BENCHMARKS.md]
Needs: built target/release/kuh, knowledge/kuh-facts.jsonl, numpy venv optional
(uses sys.executable). Blood, Rattle and media tools are optional; if missing,
those sections say "skipped". Local media tools can live in ./tools (see
tools/env.sh): the script adds them to the server environment automatically.
"""
import argparse
import atexit
import datetime
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
import zipfile
import zlib
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
import facts as factlib  # noqa: E402
import eval_facts as E  # noqa: E402

KUH = str(ROOT / "target/release/kuh")
PORT = 3099
BASE = "http://127.0.0.1:%d" % PORT
BLOOD = "/tmp/kit/blood"
CLANG = "/tmp/clang/usr/lib/llvm-18/bin/clang"
RATTLE_BIN = "/tmp/kit/rattle-x86_64-linux"
BLOOD_ENV = dict(os.environ)
BLOOD_ENV["BLOOD_CC"] = CLANG
BLOOD_ENV["LD_LIBRARY_PATH"] = "/tmp/clang/usr/lib/llvm-18/lib:/tmp/clang/usr/lib/x86_64-linux-gnu:" + os.environ.get("LD_LIBRARY_PATH", "")
RATTLE_ENV = dict(os.environ)
RATTLE_ENV["PATH"] = RATTLE_BIN + ":" + os.environ.get("PATH", "")

# Local media tools (tesseract, espeak-ng, whisper-cli) in ./tools.
SERVER_ENV = dict(os.environ)
TOOLS = ROOT / "tools"
TOOLS_ROOT = TOOLS / "root"
if TOOLS_ROOT.exists():
    _lib = str(TOOLS_ROOT / "usr/lib/x86_64-linux-gnu")
    _lib += ":" + _lib + "/pulseaudio"
    SERVER_ENV["LD_LIBRARY_PATH"] = _lib + (":" + SERVER_ENV["LD_LIBRARY_PATH"] if SERVER_ENV.get("LD_LIBRARY_PATH") else "")
    SERVER_ENV["PATH"] = str(TOOLS / "bin") + ":" + str(TOOLS_ROOT / "usr/bin") + ":" + SERVER_ENV.get("PATH", "")
    _tess = TOOLS_ROOT / "usr/bin/tesseract"
    _espeak = TOOLS_ROOT / "usr/bin/espeak-ng"
    _whisper = TOOLS / "bin/whisper-cli"
    _wmodel = TOOLS / "models/ggml-tiny.en.bin"
    if _tess.exists():
        SERVER_ENV.setdefault("KUH_TESSERACT_BIN", str(_tess))
        SERVER_ENV.setdefault("TESSDATA_PREFIX", str(TOOLS_ROOT / "usr/share/tesseract-ocr/5/tessdata"))
    if _espeak.exists():
        SERVER_ENV.setdefault("KUH_ESPEAK_BIN", str(_espeak))
        SERVER_ENV.setdefault("ESPEAK_DATA_PATH", str(TOOLS_ROOT / "usr/lib/x86_64-linux-gnu/espeak-ng-data"))
    if _whisper.exists():
        SERVER_ENV.setdefault("KUH_WHISPER_BIN", str(_whisper))
    if _wmodel.exists():
        SERVER_ENV.setdefault("KUH_WHISPER_MODEL", str(_wmodel))
for _k, _v in SERVER_ENV.items():
    os.environ[_k] = _v


def run(cmd, cwd=ROOT, env=None, timeout=300):
    t = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr, time.perf_counter() - t


def http(method, path, body=None, timeout=60):
    data = None
    headers = {}
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            data = body
        else:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        raw = e.read()
        status = e.code
    dt = time.perf_counter() - t
    try:
        return dt, status, json.loads(raw.decode("utf-8"))
    except Exception:
        return dt, status, raw


def rss_kb(pid):
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def stats(xs):
    if not xs:
        return {"avg": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0}
    return {
        "avg": statistics.mean(xs),
        "min": min(xs),
        "max": max(xs),
        "p50": statistics.median(xs),
    }


def ms(x):
    return x * 1000.0


out = []
w = out.append


def section(title):
    w("")
    w("## " + title)
    w("")


# ------------------------------------------------------------------ start server
server = subprocess.Popen(
    [KUH, "serve", "--model", "models/kuh-tiny.kuh", "--host", "127.0.0.1", "--port", str(PORT)],
    cwd=str(ROOT), env=SERVER_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
)
t_start = time.perf_counter()
server_ready = False
while time.perf_counter() - t_start < 20:
    try:
        dt, st, data = http("GET", "/api/status", timeout=1)
        if st == 200:
            server_ready = True
            break
    except Exception:
        time.sleep(0.02)
server_start_s = time.perf_counter() - t_start
server_rss = rss_kb(server.pid)


def stop_server():
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()


atexit.register(stop_server)

# ------------------------------------------------------------------ 1. environment
w("# بنچمارک کامل کوه (KUH)")
w("")
now = datetime.date.today().isoformat()
w("تاریخ اجرا: %s. این فایل با `python3 scripts/benchmark.py` ساخته می‌شود." % now)
w("")
w("روش: هر عدد از اجرای واقعی در همین محیط گرفته شده است. آزمون‌های دانش و ریاضی کوچک و ساختگی‌اند و کیفیت عمومی را نمی‌سنجند. سرعت وب به شبکه وابسته است.")
section("۱. محیط و فایل‌های مدل")
cpu_model = "نامشخص"
try:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break
except OSError:
    pass
mem_kb = 0
for line in Path("/proc/meminfo").read_text().splitlines():
    if line.startswith("MemTotal:"):
        mem_kb = int(line.split()[1])
        break
rustc_bin = shutil.which("rustc") or str(Path.home() / ".cargo/bin/rustc")
_, rustc_v, _, _ = run([rustc_bin, "--version"]) if Path(rustc_bin).exists() else (1, "نامشخص", "", 0)
_, pyv, _, _ = run([sys.executable, "--version"])
try:
    import numpy
    npv = numpy.__version__
except Exception:
    npv = "ندارد"
w("- سیستم: %s، %s هسته، %d مگابایت رم، %s" % (platform.platform(), os.cpu_count(), mem_kb // 1024, cpu_model))
w("- Rust: %s · Python: %s · numpy: %s" % (rustc_v.strip(), pyv.strip().replace("Python ", ""), npv))
w("- مدل سرور: `models/kuh-tiny.kuh` · پایگاه دانش: %d سند" % len(factlib.kb_docs()))


def tool_path(env_key, names):
    v = os.environ.get(env_key, "").strip()
    if v and Path(v).exists():
        return v
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    return None


tess_bin = tool_path("KUH_TESSERACT_BIN", ["tesseract"])
whisper_bin = tool_path("KUH_WHISPER_BIN", ["whisper-cli", "whisper"])
espeak_bin = tool_path("KUH_ESPEAK_BIN", ["espeak-ng", "espeak"])
whisper_model = os.environ.get("KUH_WHISPER_MODEL", "models/ggml-base.bin")
media_desc = []
for label, binary, ver_cmd in [
    ("tesseract", tess_bin, [tess_bin, "--version"] if tess_bin else None),
    ("espeak-ng", espeak_bin, [espeak_bin, "--version"] if espeak_bin else None),
    ("whisper-cli", whisper_bin, None),
]:
    if not binary:
        media_desc.append("%s: ندارد" % label)
        continue
    ver = ""
    if ver_cmd:
        _, vo, ve, _ = run(ver_cmd)
        first = (vo or ve).strip().splitlines()
        ver = first[0].strip() if first else ""
        if " Data at:" in ver:
            ver = ver.split(" Data at:", 1)[0].strip()
    if label == "whisper-cli" and not ver:
        ver = "ساخته‌شده از کد منبع 1.7.6"
    media_desc.append("%s: %s" % (label, ver if ver else "موجود"))
if whisper_bin and Path(whisper_model).exists():
    media_desc.append("مدل whisper: `%s` (%.0f مگابایت)" % (Path(whisper_model).name, Path(whisper_model).stat().st_size / 1e6))
w("- ابزارهای محلی تصویر/صوت: %s" % " · ".join(media_desc))
w("")
w("| فایل | حجم (مگابایت) |")
w("|---|---|")
for f in ["kuh-tiny.kuh", "kuh-tiny-q8_0.kuh", "kuh-tiny-q4_0.kuh", "kuh-tiny-mixed.q8_0.kuh"]:
    p = ROOT / "models" / f
    w("| `%s` | %.2f |" % (f, p.stat().st_size / 1e6))
w("")
kb_file = ROOT / "knowledge/kuh-facts.jsonl"
w("- حجم `knowledge/kuh-facts.jsonl`: %.1f کیلوبایت (%d سند)" % (kb_file.stat().st_size / 1024, len(kb_file.read_text(encoding="utf-8").splitlines())))

# ------------------------------------------------------------------ 2. engine
section("۲. سرعت و حافظه‌ی موتور استنتاج (CPU، ۶۴ توکن، سه اجرا)")
_, info_out, _, _ = run([KUH, "info", "--model", "models/kuh-tiny.kuh"])
w("```")
for line in info_out.splitlines()[:10]:
    w(line)
w("```")
w("")
w("| کوانتیزاسیون | میانگین توکن/ثانیه | بهترین | بیشینه‌ی حافظه (VmHWM) | زمان بارگذاری |")
w("|---|---|---|---|---|")
load_ms = {}
for f in ["kuh-tiny.kuh", "kuh-tiny-q8_0.kuh", "kuh-tiny-q4_0.kuh", "kuh-tiny-mixed.q8_0.kuh"]:
    code, o, e, _ = run([KUH, "bench", "--model", "models/" + f, "--tokens", "64"])
    avg = re.search(r"tok/s\s*:\s*([\d.]+) avg, ([\d.]+) best", o)
    mems = re.findall(r"memory\s*:\s+(\d+) kB", o)
    hwm = mems[0] if mems else None
    _, io, _, _ = run([KUH, "info", "--model", "models/" + f])
    lt = re.search(r"load time\s*:\s*([\d.]+) ms", io)
    load_ms[f] = float(lt.group(1)) if lt else 0.0
    if avg:
        w("| %s | %s | %s | %.1f MB | %.1f ms |" % (
            f.replace("kuh-tiny", "").replace(".kuh", "").strip("-") or "F32",
            avg.group(1), avg.group(2),
            (int(hwm) / 1024.0) if hwm else 0.0,
            load_ms[f]))
w("")
w("**حالت کم‌حافظه (ماندن وزن کارشناس‌ها روی دیسک و خواندن در لحظه‌ی نیاز، مثل LookAtMyQuant):**")
w("")
w("| مدل | حالت | میانگین توکن/ثانیه | بیشینه‌ی حافظه (VmHWM) | خواندن از دیسک (گرم‌کردن + ۳ اجرا) |")
w("|---|---|---|---|---|")
for f in ["kuh-tiny.kuh", "kuh-tiny-q4_0.kuh"]:
    for label, extra in [("کامل (همه در رم)", []), ("کم‌حافظه (`--low-ram`)", ["--low-ram"]), ("سریع (`--fast`، ۲ کارشناس داغ در رم)", ["--fast"])]:
        code, o, e, _ = run([KUH, "bench", "--model", "models/" + f, "--tokens", "64"] + extra)
        avg = re.search(r"tok/s\s*:\s*([\d.]+) avg, ([\d.]+) best", o)
        mems = re.findall(r"memory\s*:\s+(\d+) kB", o)
        hwm = int(mems[-1]) if mems else 0
        disk = re.search(r"disk\s*:\s*(\d+) reads, ([\d.]+) MB", o)
        if avg:
            w("| %s | %s | %s | %.1f MB | %s |" % (
                f.replace("kuh-tiny", "").replace(".kuh", "").strip("-") or "F32",
                label, avg.group(1), hwm / 1024.0,
                ("%s خواندن، %s MB" % (disk.group(1), disk.group(2))) if disk else "۰"))
w("")
w("در حالت کم‌حافظه، وزن‌های کارشناس‌ها در فایل مدل می‌مانند و با هر بار استفاده از دیسک خوانده می‌شوند؛ وزن‌های جاسازی، توجه، نرمال‌سازی، مسیریاب و سر خروجی در رم می‌مانند. در حالت `--fast` دو کارشناس اول هر لایه در رم می‌مانند و حافظه‌ی نهان بزرگ‌تر است، پس خواندن از دیسک تقریباً حذف می‌شود. خروجی سه حالت یکی است (آزمون واحد `offload_modes_match_full`). مدل کوچک این مخزن فقط ۲٫۲ میلیون پارامتر دارد و بخش زیادی از حافظه‌ی اندازه‌گیری‌شده مربوط به خود برنامه‌ی Rust است؛ سود این روش روی مدل‌های چند گیگابایتی دیده می‌شود، نه این‌جا.")

# ------------------------------------------------------------------ 3. accuracy (model)
section("۳. دقت مدل تنها (آزمون ۶۰ پرسش کوتاه از `train/facts.py` و تمرین‌های ریاضی)")
_, ev_out, _, _ = run([sys.executable, "train/eval_facts.py", "--model", "models/kuh-tiny.kuh", "--n", "15"], timeout=600)
w("دستور: `python3 train/eval_facts.py --model models/kuh-tiny.kuh --n 15` (پاسخ حریصانه، تطابق سست روی واژه‌ی کلیدی پاسخ).")
w("")
w("```")
w(ev_out.strip())
w("```")
w("")
w("این آزمون فقط واقعیت‌های کوتاه آموزش‌دیده را می‌سنجد. پرسش‌ها شکل‌های آموزشی دارند و پاسخ به پرسش هم‌معنا تضمینی نیست.")

# question sets shared by later sections
N = 15
step = max(1, len(factlib.FACTS) // N)
sample = factlib.FACTS[::step][:N]
question_set = []
for f in sample:
    question_set.append(("en", f["en"][0], f["en"][1]))
    question_set.append(("fa", f["fa"][0], f["fa"][1]))
drills = factlib.math_drills()
dstep = max(1, len(drills) // N)
for d in drills[::dstep][:N]:
    question_set.append(("math-en", d[0], d[1]))
    question_set.append(("math-fa", d[2], d[3]))


def key_token(expected):
    toks = [t for t in E.norm(expected).split() if len(t) > 1]
    return toks[-1] if toks else ""


def answer_ok(got, expected):
    k = key_token(expected)
    return bool(k) and k in E.norm(got)


# ------------------------------------------------------------------ 4. knowledge base
section("۴. پایگاه دانش آفلاین")
all_q = []
for f in factlib.FACTS:
    all_q.append(("en", f["en"][0], f["en"][1], f["topic_en"]))
    all_q.append(("fa", f["fa"][0], f["fa"][1], f["topic_fa"]))

lat = []
top1_ok = 0
strong_n = 0
strong_ok = 0
for lang, q, exp, topic in all_q:
    dt, st, res = http("POST", "/api/kb", {"query": q, "max": 3})
    lat.append(dt)
    hits = res.get("results", []) if isinstance(res, dict) else []
    if not hits:
        continue
    top = hits[0]
    ok = E.norm(exp) in E.norm(top["text"])
    top1_ok += int(ok)
    strong = top["coverage"] >= 0.66 and top["matched"] >= 1
    if strong:
        strong_n += 1
        strong_ok += int(ok)
st = stats(lat)
w("- %d پرسش (همه‌ی %d واقعیت در دو زبان) از `/api/kb`:" % (len(all_q), len(all_q) // 2))
w("  - سند درست در جایگاه اول: **%d/%d (%.0f%%)**" % (top1_ok, len(all_q), 100.0 * top1_ok / len(all_q)))
w("  - پاسخ قوی (پوشش ≥ ۰٫۶۶): **%d/%d**؛ از این تعداد، پاسخ درست: **%d/%d**" % (strong_n, len(all_q), strong_ok, max(1, strong_n)))
w("  - زمان جست‌وجو: میانگین %.2f میلی‌ثانیه، میانه %.2f، بیشینه %.2f" % (ms(st["avg"]), ms(st["p50"]), ms(st["max"])))
w("")

# agent with kb on/off
w("عامل (`/api/chat`) روی همان ۶۰ پرسش بخش ۳:")
w("")
w("| حالت | پاسخ درست | پاسخ مستقیم از پایگاه دانش | میانگین زمان (میلی‌ثانیه) |")
w("|---|---|---|---|")
for label, kb_flag in [("پایگاه دانش خاموش (`kb:false`)", False), ("پایگاه دانش روشن (پیش‌فرض)", None)]:
    ok = 0
    kb_used = 0
    times = []
    for kind, q, exp in question_set:
        body = {"messages": [{"role": "user", "content": q}], "max_tokens": 48}
        if kb_flag is not None:
            body["kb"] = kb_flag
        dt, stc, res = http("POST", "/api/chat", body)
        times.append(dt)
        if isinstance(res, dict):
            ok += int(answer_ok(res.get("answer", ""), exp))
            kb_used += int(res.get("grounding") == "kb")
    w("| %s | %d/%d | %d/%d | %.1f |" % (label, ok, len(question_set), kb_used, len(question_set), ms(statistics.mean(times))))
w("")
w("پاسخ مستقیم از پایگاه دانش دقیق است، اما فقط وقتی کار می‌کند که پرسش بیشتر واژه‌های سند را داشته باشد. مدل با این روش باهوش‌تر نمی‌شود.")

# ------------------------------------------------------------------ 5. calculator + endpoints
section("۵. ماشین‌حساب و زمان پاسخ مسیرهای سرور")
calc_cases = [
    ("2 + 3 * 4", 14.0),
    ("(2 + 3) * 4", 20.0),
    ("2 ^ 10", 1024.0),
    ("-5 + 10 / 2", 0.0),
    ("7 % 4", 3.0),
    ("10 ÷ 4", 2.5),
]
calc_ok = 0
calc_lat = []
for expr, want in calc_cases:
    dt, stc, res = http("POST", "/api/calc", {"expr": expr})
    calc_lat.append(dt)
    if stc == 200 and abs(res.get("value", 1e9) - want) < 1e-9:
        calc_ok += 1
_, stc, res0 = http("POST", "/api/calc", {"expr": "1 / 0"})
deny_zero = stc == 400
w("- ماشین‌حساب: %d/%d درست؛ تقسیم بر صفر خطای ۴۰۰ داد: %s؛ میانگین زمان %.2f میلی‌ثانیه" % (
    calc_ok, len(calc_cases), "بله" if deny_zero else "خیر", ms(statistics.mean(calc_lat))))
w("")
w("| مسیر | تعداد | میانگین (میلی‌ثانیه) | میانه | بیشینه |")
w("|---|---|---|---|---|")
endpoint_cases = [
    ("GET /api/status", lambda: http("GET", "/api/status"), 20),
    ("POST /api/kb", lambda: http("POST", "/api/kb", {"query": "پایتخت فرانسه کجاست؟", "max": 3}), 20),
    ("POST /api/calc", lambda: http("POST", "/api/calc", {"expr": "2 + 3 * 4"}), 20),
    ("POST /api/chat (پاسخ از پایگاه دانش)", lambda: http("POST", "/api/chat", {"messages": [{"role": "user", "content": "پایتخت فرانسه کجاست؟"}]}), 10),
    ("POST /api/chat (مدل، kb:false، ۱۶ توکن)", lambda: http("POST", "/api/chat", {"messages": [{"role": "user", "content": "سلام! چطور می‌توانم کمک کنم؟"}], "kb": False, "max_tokens": 16}), 5),
    ("POST /v1/chat/completions (مدل، ۱۶ توکن)", lambda: http("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Hello"}], "kuh_kb": False, "max_tokens": 16}), 5),
]
for name, fn, n in endpoint_cases:
    ts = []
    for _ in range(n):
        dt, _, _ = fn()
        ts.append(dt)
    s = stats(ts)
    w("| %s | %d | %.2f | %.2f | %.2f |" % (name, n, ms(s["avg"]), ms(s["p50"]), ms(s["max"])))
w("")
w("- زمان آماده‌شدن سرور از اجرا تا نخستین پاسخ `/api/status`: %.0f میلی‌ثانیه" % ms(server_start_s))
w("- حافظه‌ی سرور در حالت بی‌کار (F32 + پایگاه دانش): %.1f مگابایت" % (server_rss / 1024.0))
w("- زمان فرمان `kuh kb` (بارگذاری %d سند + جست‌وجو، بدون مدل):" % len(factlib.kb_docs()))
_, _, _, kb_t = run([KUH, "kb", "پایتخت فرانسه کجاست؟", "--max", "1"])
w("  - %.0f میلی‌ثانیه شامل اجرای برنامه" % ms(kb_t))

# ------------------------------------------------------------------ 6. extraction tools
section("۶. ابزار استخراج فایل")
tmpd = Path("/tmp/kuh-bench-files")
shutil.rmtree(tmpd, ignore_errors=True)
tmpd.mkdir(parents=True)
(tmpd / "note.txt").write_text("پروژه کوه یک هوش مصنوعی لوکال است که آفلاین کار می‌کند.\n", encoding="utf-8")
(tmpd / "page.html").write_text("<html><body><h1>KUH</h1><p>Local AI in Rust.</p><script>x()</script></body></html>", encoding="utf-8")
(tmpd / "data.json").write_text('{"name":"KUH","offline":true}', encoding="utf-8")
with zipfile.ZipFile(tmpd / "doc.docx", "w") as z:
    z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
    z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>سلام از سند ورد کوه</w:t></w:r></w:p></w:body></w:document>')
(tmpd / "book.pdf").write_bytes(b"%PDF-1.4\n1 0 obj<<>>stream\nBT /F1 12 Tf (Hello KUH PDF) Tj ET\nendstream\nendobj\n%%EOF\n")
w("| فایل | حجم | زمان | نویسه‌ی استخراج‌شده | نتیجه |")
w("|---|---|---|---|---|")
for name in ["note.txt", "page.html", "data.json", "doc.docx", "book.pdf"]:
    data = (tmpd / name).read_bytes()
    dt, stc, res = http("POST", "/api/extract?name=" + name, body=data)
    if stc == 200 and isinstance(res, dict):
        text = res.get("text", "")
        ok = "yes" if text.strip() else "empty"
        w("| %s | %d بایت | %.2f ms | %d | %s |" % (name, len(data), ms(dt), res.get("chars", 0), ok))
    else:
        msg = res.get("error", "") if isinstance(res, dict) else str(stc)
        w("| %s | %d بایت | %.2f ms | 0 | خطا: %s |" % (name, len(data), ms(dt), str(msg)[:60]))
w("")
w("- تصویر (OCR) و صوت (ASR/TTS) در بخش ۷ اندازه‌گیری شده‌اند.")

# ------------------------------------------------------------------ 7. image + speech
section("۷. پردازش تصویر (OCR) و صوت (ASR/TTS) با ابزارهای محلی")
w("ابزارها بیرون از مدل‌اند و در همین پوشه‌ی `tools/` نصب شده‌اند: `tesseract` (از بسته‌های رسمی Ubuntu استخراج‌شده)، `espeak-ng` (همان روش) و `whisper-cli` (از کد منبع whisper.cpp 1.7.6 ساخته‌شده) با مدل `ggml-tiny.en.bin`.")
w("")


def make_ocr_png(path, text="KUH LOCAL 2027"):
    """Make a clean PNG with large text. Uses Pillow if present, else a 5x7 bitmap font."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.load_default(size=72)
        img = Image.new("RGB", (1400, 220), "white")
        ImageDraw.Draw(img).text((50, 60), text, fill="black", font=font)
        img.save(path, format="PNG")
        return
    except Exception:
        pass
    glyphs = {
        "K": "10001100101010011000101001001010001", "U": "10001100011000110001100011000101110",
        "H": "10001100011000111111100011000110001", "L": "10000100001000010000100001000011111",
        "O": "01110100011000110001100011000101110", "C": "01110100011000010000100001000101110",
        "A": "01110100011000111111100011000110001", " ": "0" * 35,
        "2": "01110100010000100010001000100011111", "0": "01110100011001110101110011000101110",
        "7": "11111000010001000100010000100001000",
    }
    scale, gap, margin = 14, 2, 84
    width = len(text) * (5 + gap) * scale + 2 * margin
    height = 7 * scale + 2 * margin
    grid = [[255] * width for _ in range(height)]
    for i, ch in enumerate(text):
        rows = glyphs[ch]
        for y in range(7):
            for x in range(5):
                if rows[y * 5 + x] == "1":
                    for dy in range(scale):
                        for dx in range(scale):
                            grid[margin + y * scale + dy][margin + i * (5 + gap) * scale + x * scale + dx] = 0
    raw = b"".join(b"\x00" + bytes(row) for row in grid)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


ocr_text_expected = "KUH LOCAL 2027"
ocr_png = tmpd / "ocr-test.png"
make_ocr_png(ocr_png)
w("### تصویر (OCR)")
w("")
if tess_bin:
    ocr_text = ""
    ocr_lat = []
    for _ in range(3):
        dt, stc, res = http("POST", "/api/extract?name=ocr-test.png", body=ocr_png.read_bytes(), timeout=120)
        ocr_lat.append(dt)
        if stc == 200 and isinstance(res, dict):
            ocr_text = res.get("text", "")
    got_ocr = ocr_text.split("[ocr]", 1)[1].strip() if "[ocr]" in ocr_text else ""
    got_tokens = set(re.sub(r"[^a-z0-9]+", " ", got_ocr.lower()).split())
    want_tokens = ocr_text_expected.lower().split()
    ocr_hits = sum(1 for tok in want_tokens if tok in got_tokens)
    _png = ocr_png.read_bytes()
    _pw, _ph = struct.unpack(">II", _png[16:24])
    w("- تصویر ساختگی %dx%d با متن «%s» از مسیر `/api/extract` (سه اجرا):" % (_pw, _ph, ocr_text_expected))
    w("  - متن OCR: `%s`" % (got_ocr.replace("\n", " ") or "خالی"))
    if got_ocr:
        w("  - واژه‌های درست: **%d/%d**" % (ocr_hits, len(want_tokens)))
    else:
        w("  - نتیجه: خطا یا متن خالی")
    s = stats(ocr_lat)
    w("  - زمان کل (رمزگشایی تصویر + اجرای tesseract): میانگین %.0f میلی‌ثانیه، بیشینه %.0f" % (ms(s["avg"]), ms(s["max"])))
else:
    w("- رد شد: `tesseract` پیدا نشد.")
w("")
w("### صوت (TTS با espeak-ng و ASR با whisper-cli)")
w("")
tts_text = "Hello from KUH. This is a local speech test."
wav_bytes = None
if espeak_bin:
    tts_lat = []
    tts_status = 0
    for _ in range(3):
        dt, stc, res = http("POST", "/api/speak", {"text": tts_text, "lang": "en"}, timeout=60)
        tts_lat.append(dt)
        tts_status = stc
        if stc == 200 and isinstance(res, (bytes, bytearray)):
            wav_bytes = bytes(res)
    if wav_bytes and wav_bytes[:4] == b"RIFF":
        wav_path = tmpd / "tts.wav"
        wav_path.write_bytes(wav_bytes)
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
        s = stats(tts_lat)
        w("- TTS (`/api/speak`، زبان انگلیسی، سه اجرا): فایل WAV معتبر، %d کیلوبایت، %d هرتز، %d کانال، %.1f ثانیه صدا" % (
            len(wav_bytes) // 1024, rate, channels, frames / float(rate)))
        w("  - زمان: میانگین %.0f میلی‌ثانیه، بیشینه %.0f" % (ms(s["avg"]), ms(s["max"])))
    else:
        w("- TTS (`/api/speak`): خطا یا خروجی WAV نامعتبر (کد %d)" % tts_status)
else:
    w("- TTS رد شد: `espeak-ng` پیدا نشد.")
w("")
if whisper_bin and Path(whisper_model).exists() and wav_bytes:
    asr_text = ""
    asr_lat = []
    asr_status = 0
    for _ in range(2):
        dt, stc, res = http("POST", "/api/speech?name=tts.wav", body=wav_bytes, timeout=180)
        asr_lat.append(dt)
        asr_status = stc
        if stc == 200 and isinstance(res, dict):
            asr_text = res.get("text", "")
    got_asr = asr_text.split("[transcript]", 1)[1].strip() if "[transcript]" in asr_text else asr_text.strip()
    got_tokens = re.sub(r"[^a-z0-9]+", " ", got_asr.lower()).split()
    want_tokens = [t for t in re.sub(r"[^a-z0-9]+", " ", tts_text.lower()).split()]
    asr_hits = sum(1 for tok in want_tokens if tok in got_tokens)
    w("- ASR (`/api/speech`، همان صدای ساخته‌شده با espeak-ng، دو اجرا):")
    w("  - متن گفته‌شده: `%s`" % tts_text)
    w("  - متن شنیده‌شده: `%s`" % (got_asr.replace("\n", " ") or "خالی"))
    if asr_status == 200 and got_asr:
        w("  - واژه‌های درست (تطابق سست): **%d/%d**" % (asr_hits, len(want_tokens)))
    else:
        w("  - نتیجه: خطا یا متن خالی (کد %d)" % asr_status)
    s = stats(asr_lat)
    w("  - زمان کل (اجرای whisper-cli): میانگین %.0f میلی‌ثانیه (%.2f ثانیه)، بیشینه %.0f" % (ms(s["avg"]), s["avg"], ms(s["max"])))
else:
    if not whisper_bin:
        w("- ASR رد شد: `whisper-cli` پیدا نشد.")
    elif not Path(whisper_model).exists():
        w("- ASR رد شد: مدل whisper در `%s` پیدا نشد." % whisper_model)
    else:
        w("- ASR رد شد: خروجی TTS برای آزمون موجود نبود.")
w("")
w("- این آزمون‌ها فقط اتصال ابزارهای بیرونی را می‌سنجند: OCR روی یک تصویر ساختگی انگلیسی و صوت روی صدای ماشینی espeak-ng. مدل هیچ بینایی یا شنوایی ندارد؛ تصویر را نمی‌بیند و صدا را نمی‌فهمد. OCR فارسی و گفتار واقعی انسان آزمون نشده است.")

# ------------------------------------------------------------------ 7. web search
section("۸. جست‌وجوی وب (شبکه‌ی واقعی، یک پرسش)")
code, so, se, ws_t = run([KUH, "search", "Rust programming language", "--max", "3"], timeout=60)
n_results = len(re.findall(r"^\[\d+\]", so, re.M))
w("- دستور: `kuh search \"Rust programming language\" --max 3`")
w("- زمان: %.2f ثانیه · نتیجه: %s · تعداد نتیجه: %d" % (ws_t, "موفق" if code == 0 and n_results else "ناموفق/خالی", n_results))
w("- زمان جست‌وجو به شبکه و سایت‌ها وابسته است و در هر اجرا تغییر می‌کند. در این محیط DuckDuckGo گاهی چالش ربات می‌دهد و fallback بینگ RSS جواب می‌دهد.")

# ------------------------------------------------------------------ 8. Blood
section("۹. بخش Blood (پایگاه دانش) — نسخه‌ی ۰.۰.۳۰")
blood_pkg = ROOT / "extensions/blood/kuh-kb"
blood_bin = Path("/tmp/kuh-blood")
if Path(BLOOD).exists():
    code, co, ce, _ = run([BLOOD, "test"], cwd=blood_pkg, env=BLOOD_ENV, timeout=300)
    passed = re.search(r"passed=(\d+)", co + ce)
    failed = re.search(r"failed=(\d+)", co + ce)
    _, ck, _, _ = run([BLOOD, "check"], cwd=blood_pkg, env=BLOOD_ENV, timeout=120)
    _, ln, _, _ = run([BLOOD, "lint"], cwd=blood_pkg, env=BLOOD_ENV, timeout=120)
    w("- `blood test`: %s موفق، %s ناموفق (کد خروج %d)" % (passed.group(1) if passed else "?", failed.group(1) if failed else "?", code))
    w("- `blood check`: %s · `blood lint`: %s" % (ck.strip().splitlines()[-1] if ck.strip() else "?", ln.strip().splitlines()[-1] if ln.strip() else "?"))
    if not blood_bin.exists():
        run([BLOOD, "build", "-o", str(blood_bin)], cwd=blood_pkg, env=BLOOD_ENV, timeout=180)
    if blood_bin.exists():
        w("- فایل اجرایی بومی: %d کیلوبایت" % (blood_bin.stat().st_size // 1024))
        # parity and latency on the 60-question set's fact questions (30 en/fa)
        fact_qs = [(q, exp) for kind, q, exp in question_set if kind in ("en", "fa")]
        b_ok = 0
        b_lat = []
        same_title = 0
        rust_ok = 0
        for q, exp in fact_qs:
            t0 = time.perf_counter()
            rc, bo, be, _ = run([str(blood_bin), "knowledge/kuh-facts.jsonl", q], cwd=ROOT, timeout=30)
            b_lat.append(time.perf_counter() - t0)
            # top hit text is on the line after "[1] ..."
            lines = bo.splitlines()
            top_text = lines[2].strip() if len(lines) > 2 else ""
            if E.norm(exp) in E.norm(top_text):
                b_ok += 1
            b_title = ""
            m2 = re.match(r"\[1\] (.*?) \(", lines[1]) if len(lines) > 1 else None
            if m2:
                b_title = m2.group(1)
            _, _, rres = http("POST", "/api/kb", {"query": q, "max": 1})
            rhits = rres.get("results", []) if isinstance(rres, dict) else []
            if rhits:
                rust_ok += int(E.norm(exp) in E.norm(rhits[0]["text"]))
                same_title += int(rhits[0]["title"] == b_title)
        s = stats(b_lat)
        w("- سند درست در جایگاه اول روی %d پرسش واقعیت (فارسی/انگلیسی): **%d/%d** (Rust روی همان پرسش‌ها: %d/%d)" % (len(fact_qs), b_ok, len(fact_qs), rust_ok, len(fact_qs)))
        w("- سند اول Blood با سند اول Rust در **%d/%d** پرسش یکی بود" % (same_title, len(fact_qs)))
        w("- زمان هر اجرا (شامل بارگذاری %d سند و جست‌وجو): میانگین %.2f میلی‌ثانیه، بیشینه %.2f" % (len(factlib.kb_docs()), ms(s["avg"]), ms(s["max"])))
        w("- تفاوت با Rust: در Blood تابع لگاریتم استفاده نشده و `idf` تقریبی است؛ پس امتیازها یکی نیستند و ممکن است رتبه‌ها در پرسش‌های دیگر فرق کنند.")
else:
    w("- رد شد: فایل اجرایی Blood در `/tmp/kit/blood` پیدا نشد.")

# ------------------------------------------------------------------ 9. Rattle
section("۱۰. بخش Rattle (ماشین‌حساب) — نسخه‌ی 0.1.0-preview.4")
rattle_pkg = ROOT / "extensions/rattle/kuh-calc"
rattle_bin = rattle_pkg / "target/prove/bin/kuh_calc"
if Path(RATTLE_BIN + "/rattle").exists():
    _, to, te, _ = run(["cargo-rattle", "test"], cwd=rattle_pkg, env=RATTLE_ENV, timeout=180)
    m = re.search(r"test result: ok\. (\d+) passed; (\d+) failed", to)
    w("- `cargo-rattle test`: %s موفق، %s ناموفق" % (m.group(1) if m else "?", m.group(2) if m else "?"))
    t0 = time.perf_counter()
    _, po, pe, _ = run(["cargo-rattle", "prove"], cwd=rattle_pkg, env=RATTLE_ENV, timeout=600)
    prove_s = time.perf_counter() - t0
    proved = "Proved" in (po + pe)
    w("- `cargo-rattle prove`: %s در %.0f ثانیه" % ("موفق (Proved)" if proved else "ناموفق", prove_s))
    _, so, _, _ = run(["cargo-rattle", "status"], cwd=rattle_pkg, env=RATTLE_ENV, timeout=120)
    sm = re.search(r"(\d+) proved, (\d+) proved up to assumptions, (\d+) unproved, (\d+) with no contract", so)
    if sm:
        w("- وضعیت قراردادها: %s اثبات‌شده، %s بدون قرارداد، %s اثبات‌نشده با قرارداد" % (sm.group(1), sm.group(4), sm.group(3)))
    if rattle_bin.exists():
        w("- فایل اجرایی اثبات‌شده: %d کیلوبایت" % (rattle_bin.stat().st_size // 1024))
        calc_parity_ok = 0
        r_lat = []
        for expr, want in calc_cases:
            t0 = time.perf_counter()
            rc, ro, re_, _ = run([str(rattle_bin), expr], cwd=rattle_pkg, timeout=30)
            r_lat.append(time.perf_counter() - t0)
            try:
                got = float(ro.strip().splitlines()[-1])
                calc_parity_ok += int(abs(got - want) < 1e-9)
            except Exception:
                pass
        _, ro, _, _ = run([str(rattle_bin), "1 / 0"], cwd=rattle_pkg, timeout=30)
        w("- دقت روی %d عبارت حساب: **%d/%d**؛ تقسیم بر صفر: %s" % (len(calc_cases), calc_parity_ok, len(calc_cases), "خطای زمان اجرا" if "division by zero" in ro else "پاسخ نامعتبر"))
        w("- زمان هر اجرا: میانگین %.2f میلی‌ثانیه" % ms(statistics.mean(r_lat)))
        w("- اثبات فقط برای سه تابع هسته‌ی حساب است. تجزیه‌گر و توکن‌ساز قرارداد ندارند و آزمون‌اند، نه اثبات‌شده.")
else:
    w("- رد شد: فایل اجرایی Rattle در `/tmp/kit/rattle-x86_64-linux` پیدا نشد.")

# ------------------------------------------------------------------ 10. summary
section("۱۱. خلاصه و محدودیت‌ها")
w("- قوی‌ترین بخش‌ها: سرعت موتور کوانتیزه (Q8 و Q4 صدها توکن در ثانیه با حدود ۱۲ تا ۱۳ مگابایت حافظه)، جست‌وجوی پایگاه دانش (میلی‌ثانیه) و دقت پاسخ مستقیم از پایگاه دانش.")
w("- حالت کم‌حافظه و حالت سریع خروجی را تغییر نمی‌دهند و فقط حافظه را با سرعت معامله می‌کنند؛ روی مدل ۲٫۲ میلیون پارامتری، حافظه‌ی خود برنامه بخش زیادی از اندازه‌گیری را می‌سازد.")
w("- زمان‌های میلی‌ثانیه‌ای به بار سیستم و شبکه حساس‌اند؛ در هر اجرا کمی تغییر می‌کنند.")
w("- ضعیف‌ترین بخش: خود مدل ۲٫۲ میلیون پارامتری. دقت آن روی واقعیت‌های کوتاه در همین آزمون کوچک محدود است و دانش عمومی ندارد.")
w("- پایگاه دانش یک راه‌حل بازیابی است، نه دانش آموزش‌دیده در وزن‌ها؛ فقط سندهای موجود را پیدا می‌کند.")
w("- آزمون‌های Blood و Rattle فقط برای دو بخش آزمایشی‌اند و به هسته‌ی Rust وصل نیستند.")
w("- OCR و صوت به ابزارهای بیرونی وابسته‌اند (tesseract، espeak-ng، whisper-cli) و با نمونه‌های ساختگی و کوچک سنجیده شدند؛ مدل خودش تصویر یا صدا را درک نمی‌کند.")
w("- «آزمون کامل» به معنی آزمون استاندارد مدل‌های زبانی نیست: پیکره و پرسش‌ها ساختگی و کوچک‌اند، پیکره‌ی ارزیابی مستقل و بنچمارک فارسی/چندزبانه‌ی عمومی اجرا نشده است.")
w("")

md = "\n".join(out) + "\n"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="docs/BENCHMARKS.md")
args = ap.parse_args()
dst = ROOT / args.out
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(md, encoding="utf-8")
print(md)
print("wrote", dst)
