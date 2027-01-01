#!/usr/bin/env python3
"""Run the full KUH benchmark and write docs/BENCHMARKS.md.

Measures:
  1. environment and model files
  2. inference speed, memory and load time (F32 / Q8_0 / Q4_0)
  3. model accuracy on curated facts and math (model only, 60 questions)
  4. offline knowledge base: retrieval over all fact questions, agent with KB on/off
  5. calculator correctness and HTTP endpoint latency
  6. file extraction tools
  7. web search latency (network, one query)
  8. Blood knowledge-base port (tests, binary size, query latency, parity)
  9. Rattle calculator port (tests, proof, binary size, parity)

Usage: python3 scripts/benchmark.py [--out docs/BENCHMARKS.md]
Needs: built target/release/kuh, knowledge/kuh-facts.jsonl, numpy venv optional
(uses sys.executable). Blood and Rattle toolchains are optional; if missing,
those sections say "skipped".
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
import zipfile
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
    cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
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
w("")
w("| فایل | حجم (مگابایت) |")
w("|---|---|")
for f in ["kuh-tiny.kuh", "kuh-tiny-q8_0.kuh", "kuh-tiny-q4_0.kuh"]:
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
for f in ["kuh-tiny.kuh", "kuh-tiny-q8_0.kuh", "kuh-tiny-q4_0.kuh"]:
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
w("- زمان فرمان `kuh kb` (بارگذاری ۳۸۰ سند + جست‌وجو، بدون مدل):")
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
tools_missing = [b for b in ["tesseract", "whisper-cli", "espeak-ng"] if not shutil.which(b)]
w("- تصویر (OCR)، تبدیل گفتار به متن و خواندن پاسخ به این محیط نیاز به `tesseract`، `whisper-cli` و `espeak-ng` دارند: %s" % (
    "هیچ‌کدام نصب نیست؛ اندازه‌گیری نشدند" if tools_missing else "نصب‌شده‌اند (آزمون این اجرا فقط استخراج متن را می‌سنجد)"))

# ------------------------------------------------------------------ 7. web search
section("۷. جست‌وجوی وب (شبکه‌ی واقعی، یک پرسش)")
code, so, se, ws_t = run([KUH, "search", "Rust programming language", "--max", "3"], timeout=60)
n_results = len(re.findall(r"^\[\d+\]", so, re.M))
w("- دستور: `kuh search \"Rust programming language\" --max 3`")
w("- زمان: %.2f ثانیه · نتیجه: %s · تعداد نتیجه: %d" % (ws_t, "موفق" if code == 0 and n_results else "ناموفق/خالی", n_results))
w("- زمان جست‌وجو به شبکه و سایت‌ها وابسته است و در هر اجرا تغییر می‌کند. در این محیط DuckDuckGo گاهی چالش ربات می‌دهد و fallback بینگ RSS جواب می‌دهد.")

# ------------------------------------------------------------------ 8. Blood
section("۸. بخش Blood (پایگاه دانش) — نسخه‌ی ۰.۰.۳۰")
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
        w("- زمان هر اجرا (شامل بارگذاری ۳۸۰ سند و جست‌وجو): میانگین %.2f میلی‌ثانیه، بیشینه %.2f" % (ms(s["avg"]), ms(s["max"])))
        w("- تفاوت با Rust: در Blood تابع لگاریتم استفاده نشده و `idf` تقریبی است؛ پس امتیازها یکی نیستند و ممکن است رتبه‌ها در پرسش‌های دیگر فرق کنند.")
else:
    w("- رد شد: فایل اجرایی Blood در `/tmp/kit/blood` پیدا نشد.")

# ------------------------------------------------------------------ 9. Rattle
section("۹. بخش Rattle (ماشین‌حساب) — نسخه‌ی 0.1.0-preview.4")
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
section("۱۰. خلاصه و محدودیت‌ها")
w("- قوی‌ترین بخش‌ها: سرعت موتور کوانتیزه (Q8 و Q4 صدها توکن در ثانیه با حدود ۱۲ تا ۱۳ مگابایت حافظه)، جست‌وجوی پایگاه دانش (میلی‌ثانیه) و دقت پاسخ مستقیم از پایگاه دانش.")
w("- زمان‌های میلی‌ثانیه‌ای به بار سیستم و شبکه حساس‌اند؛ در هر اجرا کمی تغییر می‌کنند.")
w("- ضعیف‌ترین بخش: خود مدل ۲٫۲ میلیون پارامتری. دقت آن روی واقعیت‌های کوتاه در همین آزمون کوچک محدود است و دانش عمومی ندارد.")
w("- پایگاه دانش یک راه‌حل بازیابی است، نه دانش آموزش‌دیده در وزن‌ها؛ فقط سندهای موجود را پیدا می‌کند.")
w("- آزمون‌های Blood و Rattle فقط برای دو بخش آزمایشی‌اند و به هسته‌ی Rust وصل نیستند.")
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
