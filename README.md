<p align="center">
  <img src="assets/logo.svg" alt="KUH logo" width="220">
</p>

<h1 align="center">کوه (KUH)</h1>
<p align="center">هوش مصنوعی لوکال، چندوجهی و آفلاین — نوشته‌شده با Rust</p>

<p align="center">
  <a href="#شروع-سریع">شروع سریع</a> ·
  <a href="docs/ARCHITECTURE.md">معماری</a> ·
  <a href="docs/MODEL_CARD.md">کارت مدل</a> ·
  <a href="docs/TRAINING.md">آموزش و بازتولید</a> ·
  <a href="docs/FRONTIER_NOTES.md">الهام از مدل‌های پیشرو</a>
</p>

---

## این پروژه چیست؟

**کوه** یک پشته‌ی کامل هوش مصنوعی لوکال است:

- **هسته‌ی استنتاج (Rust):** ترنسفورمر هیبریدی با توجه سراسری/محلی (پنجره‌ی لغزان)، GQA، RoPE، لایه‌های **Mixture-of-Experts**، کش KV کوانتیزه‌شده و کوانتیزاسیون بلوکی وزن‌ها (F32 / Q8_0 / Q4_0).
- **فرمت بومی `.kuh`:** یک فایل، شامل پیکربندی، توکنایزر و وزن‌ها؛ به‌علاوه ابزار کوانتیزاسیون.
- **توکنایزر بایت‌سطح BPE:** بدون توکن ناشناس؛ پوشش کامل همه‌ی زبان‌ها از جمله فارسی، انگلیسی، عربی، هندی، چینی، روسی و اسپانیایی.
- **ابزارها:** جست‌وجوی وب (DuckDuckGo + fallback اخبار RSS بینگ، بدون کلید)، استخراج متن از PDF/DOCX/XLSX/PPTX/HTML/MD/کد، پردازش تصویر (متادیتا + OCR با tesseract)، صوت (ASR با whisper.cpp، TTS با espeak-ng)، ماشین‌حساب.
- **سرور و رابط:** HTTP API سازگار با OpenAI (`/v1/chat/completions`)، API داخلی، رابط وب فارسی RTL با پشتیبانی از «تفکر»، «جست‌وجوی وب»، افزودن فایل/تصویر/صدا و خواندن پاسخ.
- **آموزش کامل و بازتولیدپذیر:** ساخت پیکره، توکنایزر، آموزش numpy (با گرادیان‌چک)، خروجی `.kuh`، ارزیابی و استنتاج مرجع.

## وضعیت صادقانه (این را بخوانید)

این مخزن یک **سیستم واقعی و اجراشدنی** است، اما یک مدل هم‌سطح GPT-5 نیست و نمی‌تواند باشد. چند نکته‌ی روشن:

| موضوع | وضعیت واقعی |
|---|---|
| موتور استنتاج، کوانتیزاسیون، ابزارها، سرور، رابط وب | پیاده‌سازی شده و تست شده |
| مدل آموزشی این مخزن (`KUH-Tiny`) | ۲٫۲ میلیون پارامتر کل، ۱٫۲ میلیون فعال در هر توکن؛ از صفر روی پیکره‌ی کوچک چندزبانه‌ی `data/seed.jsonl` آموزش دیده است |
| کیفیت مدل | در حد یک دموی کوچک: به چند پرسش پرتکرار خوب پاسخ می‌دهد، اما در استدلال و دانش عمومی ضعیف است |
| مدل‌های هدف `KUH-Nano` (۰٫۵–۱B فعال) و `KUH-Core` (۳B فعال) | معماری، اسکریپت‌ها و کد آماده‌اند؛ آموزش آن‌ها به GPU، پیکره‌ی میلیارد توکنی و ساعت‌ها/روزها محاسبه نیاز دارد و در این محیط (۲ هسته CPU، ۴ گیگابایت رم) ممکن نیست |
| تصویر | رمزگشایی، ابعاد، رنگ میانگین و OCR (در صورت نصب tesseract). مدل بینایی آموزش‌دیده وجود ندارد |
| صوت | تبدیل گفتار به نوشتار با whisper.cpp و گفتار از متن با espeak-ng (در صورت نصب). موتورها خارج از این مخزن‌اند |
| وب | جست‌وجو و خواندن صفحه واقعی است؛ در این محیط داکر، DuckDuckGo چالش ربات داد و fallback بینگ RSS جواب داد |
| Blood و Rattel | به لینک‌های داده‌شده در این محیط دسترسی نبود؛ هسته با Rust پایدار نوشته شد و مرز جایگزینی هسته‌های محاسباتی در `docs/ARCHITECTURE.md` مستند شده است |
| Hugging Face | مدل‌ها آماده‌ی انتشار هستند، اما کلید Hugging Face در این محیط نبود؛ راهنمای آپلود در `docs/HF_UPLOAD.md` است |

## شروع سریع

نیازمندی‌ها: Rust پایدار (نسخه‌ی ۱٫۷۵ یا بالاتر). برای آموزش: Python 3.10+ و numpy. برای OCR/صوت: اختیاری (tesseract، whisper.cpp، espeak-ng).

```bash
# ۱) ساخت و اجرای رابط وب + API
./scripts/run.sh 8080
# سپس http://127.0.0.1:8080 را باز کنید

# ۲) یا مستقیم:
cargo build --release -p kuh-cli
./target/release/kuh serve --model models/kuh-tiny.kuh --port 8080

# ۳) گفت‌وگو در ترمینال
./target/release/kuh chat --model models/kuh-tiny.kuh
# دستورهای داخل چت: /web  /think  /clear  /exit

# ۴) تولید یک‌باره
./target/release/kuh generate --model models/kuh-tiny.kuh \
  --prompt "سلام! چطور می‌توانم کمک کنم؟" --temperature 0

# ۵) اطلاعات و کوانتیزاسیون
./target/release/kuh info --model models/kuh-tiny.kuh
./target/release/kuh quantize --in models/kuh-tiny.kuh \
  --out models/kuh-tiny-q4_0.kuh --dtype q4_0

# ۶) ابزارها
./target/release/kuh search "Rust programming language"
./target/release/kuh extract report.pdf
./target/release/kuh calc "2 + 3 * 4"
```

آموزش از صفر (پیکره → توکنایزر → مدل → کوانتیزه):

```bash
./scripts/train.sh                # خروجی: models/kuh-tiny.kuh و نسخه‌های q8_0 و q4_0
```

یک‌بار که یک مدل بزرگ‌تر با همین معماری و همین اسکریپت‌ها آموزش دادید، فقط فایل `.kuh` را به `--model` بدهید؛ هیچ تغییری در کد لازم نیست.

## API

| متد | مسیر | کار |
|---|---|---|
| GET | `/` | رابط وب فارسی |
| GET | `/api/status` | پیکربندی، آمار پارامترها و ابزارها |
| POST | `/api/chat` | `{messages:[{role,content}], web, think, temperature, max_tokens}` → `{answer, thinking, sources, ...}` |
| POST | `/api/extract?name=file.pdf` | بدنه‌ی خام فایل → `{text}` (متن، HTML، PDF، DOCX، XLSX، PPTX، تصویر، صوت) |
| POST | `/api/speech?name=rec.webm` | صوت خام → متن (whisper.cpp) |
| POST | `/api/speak` | `{text, lang}` → WAV (espeak-ng) |
| POST | `/api/search` | `{query, max}` → نتایج وب |
| POST | `/api/calc` | `{expr}` → مقدار |
| POST | `/v1/chat/completions` | سازگار با OpenAI (برای اتصال به کلاینت‌های موجود) |
| GET | `/v1/models` | فهرست مدل‌ها |

نمونه:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"سلام! چطور می‌توانم کمک کنم؟"}],"max_tokens":64}'
```

## متغیرهای محیطی

| متغیر | کار |
|---|---|
| `KUH_MODEL` | مسیر پیش‌فرض مدل |
| `KUH_WHISPER_BIN` | مسیر `whisper-cli` (پیش‌فرض: `whisper-cli` یا `whisper`) |
| `KUH_WHISPER_MODEL` | مسیر مدل GGML وسیپر (پیش‌فرض: `models/ggml-base.bin`) |
| `KUH_ESPEAK_BIN` | مسیر `espeak-ng` |
| `KUH_TESSERACT_BIN` | مسیر `tesseract` |

## ساختار مخزن

```
crates/kuh-core/     توکنایزر BPE، تنسورهای کوانتیزه، فرمت .kuh، مدل و تولید
crates/kuh-tools/    وب، استخراج فایل‌ها، تصویر، صوت، ماشین‌حساب
crates/kuh-server/   سرور HTTP، عامل (agent)، رابط وب تعبیه‌شده
crates/kuh-cli/      فرمان `kuh`
train/               ساخت پیکره، توکنایزر، مدل numpy، آموزش، استنتاج مرجع
scripts/             اجرا و آموزش یک‌خطی
models/              مدل‌های آموزش‌دیده (.kuh)
assets/              لوگوی کوه
docs/                معماری، آموزش، کارت مدل، یادداشت مدل‌های پیشرو
data/                پیکره‌ی seed (با اسکریپت ساخته می‌شود)
```

## مجوز

MIT — فایل [LICENSE](LICENSE). هیچ وزن یا داده‌ی اختصاصی از مدل‌های دیگر استفاده نشده است.
