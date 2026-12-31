# آموزش و بازتولید

همه‌ی مراحل با numpy و Rust انجام می‌شود؛ نه PyTorch لازم است و نه داده‌ی خارجی.

## ۱. آماده‌سازی محیط

```bash
python3 -m venv train/.venv
train/.venv/bin/pip install -r train/requirements.txt   # فقط numpy
```

## ۲. پیکره

```bash
train/.venv/bin/python train/make_seed.py --out data/seed.jsonl
```

خروجی: ۱۰۳۴ مکالمه‌ی چندزبانه (فارسی، انگلیسی، عربی، هندی، چینی، روسی، اسپانیایی): هویت مدل، احوال‌پرسی، پایتخت‌ها، جمع اعداد با زنجیره‌ی تفکر، شمارش، ارقام فارسی، خلاصه‌سازی فایل، چند واقعیت کوتاه و تمرین ترجمه. قالب هر سطر:

```json
{"messages": [{"role": "user", "text": "..."}, {"role": "assistant", "text": "..."}]}
```

`<|think|>...<|endthink|>` در ابتدای پاسخ دستیار، حالت تفکر را آموزش می‌دهد.

برای پیکره‌ی واقعی، همین قالب JSONL را با هر منبع مجاز (داده‌های باز با مجوز سازگار، محتوای خودتان) جایگزین کنید. هیچ داده‌ی اختصاصی مدل‌های بزرگ در این مخزن نیست.

## ۳. توکنایزر

در `train/tokenizer.py`: BPE بایت‌سطح با فرکانس کلمه (فاصله‌ی ابتدایی بخشی از کلمه می‌ماند). توکنایزر در هدر فایل `.kuh` ذخیره می‌شود و پیاده‌سازی Rust در `crates/kuh-core/src/tokenizer.rs` دقیقاً همان ادغام‌ها را انجام می‌دهد.

## ۴. آموزش

```bash
train/.venv/bin/python train/train.py \
  --corpus data/seed.jsonl --out models/kuh-tiny.kuh \
  --merges 1500 --steps 1500 --batch 8 --seq 128 --lr 3e-3 --eval-every 250
```

- مدل: `train/model.py` (فوروارد و بک‌پاس دستی).
- اعتبارسنجی گرادیان: `train/train.py --grad-check` (۴۲۰ کاوش، خطای نسبی < ۲e-5).
- بهینه‌ساز: Adam با warmup ۵٪ و کاهش کسینوسی تا ۱۰٪ نرخ اولیه؛ برش نُرم گرادیان ۱٫۰؛ weight decay ۰٫۰۱ روی ماتریس‌ها.
- تابع هزینه: cross-entropy فقط روی توکن‌های دستیار (پاسخ‌ها)، با ماسک روی نشانه‌های نقش.
- ادامه‌ی آموزش: `--init-from models/kuh-tiny.kuh --tokenizer-from models/kuh-tiny.kuh --lr 1.5e-3`.
- ثبت: هر ۱۰ گام loss و نُرم گرادیان، هر `--eval-every` گام loss روی ۶۴ مکالمه.

روی این ماشین (۲ هسته، ۴ گیگابایت رم): حدود ۰٫۷ ثانیه برای هر گام `seq=128`؛ ۱۸ دقیقه برای ۱۵۰۰ گام.

مدل منتشرشده در این مخزن دو مرحله دارد: ۱۵۰۰ گام با `lr=3e-3` (loss نهایی دسته ۰٫۵۸) و سپس ۹۰۰ گام ادامه با `lr=1.5e-3` (loss نهایی دسته ۰٫۱۱، loss زیرمجموعه‌ی ارزیابی ۰٫۱۲). آموزش دوم با `--init-from models/kuh-tiny.kuh --tokenizer-from models/kuh-tiny.kuh --steps 900 --lr 1.5e-3 --eval-every 150` اجرا شد. هر `--eval-every` گام یک checkpoint در `--out` ذخیره می‌کند.

## ۵. استنتاج مرجع و مقایسه

```bash
train/.venv/bin/python train/infer.py models/kuh-tiny.kuh "سلام! چطور می‌توانم کمک کنم؟"
```

برای مقایسه با موتور Rust روی همان پرامپت:

```bash
./target/release/kuh generate --model models/kuh-tiny.kuh --prompt "سلام! چطور می‌توانم کمک کنم؟" --temperature 0
```

## ۶. کوانتیزاسیون

```bash
cargo build --release -p kuh-cli
./target/release/kuh quantize --in models/kuh-tiny.kuh --out models/kuh-tiny-q8_0.kuh --dtype q8_0
./target/release/kuh quantize --in models/kuh-tiny.kuh --out models/kuh-tiny-q4_0.kuh --dtype q4_0
./target/release/kuh bench --model models/kuh-tiny-q4_0.kuh
```

## ۷. مقیاس‌دهی به KUH-Nano و KUH-Core

همان اسکریپت با پرچم‌های بزرگ‌تر:

| مدل | فعال / کل (هدف) | پیکربندی نمونه (`train.py`) | سخت‌افزار |
|---|---|---|---|
| KUH-Tiny (این مخزن) | ۱٫۲M / ۲٫۲M | `--dim 128 --layers 4 --heads 4 --kv-heads 2 --ffn-dim 256 --experts 4 --top-k 2` | CPU، گوشی |
| KUH-Nano | ~۰٫۵–۱B / ~۴–۸B | `--dim 1024 --layers 24 --heads 16 --kv-heads 4 --ffn-dim 1024 --experts 32 --top-k 4 --seq 4096` | GPU ۸×A100 برای آموزش؛ گوشی برای اجرا (Q4، ~۲–۴GB) |
| KUH-Core | ~۳B / ~۱۵–۳۰B | `--dim 2048 --layers 32 --heads 16 --kv-heads 4 --ffn-dim 2048 --experts 64 --top-k 4 --seq 8192` | cluster؛ اجرا روی PC با ۸–۱۶GB |

نکته‌های لازم برای مقیاس بزرگ (خارج از محدوده‌ی این مخزن):

- جایگزینی بک‌پاس numpy با PyTorch/JAX و موازی‌سازی داده/خبره؛
- بسته‌بندی داده‌ی چندزبانه‌ی متوازن با تأکید بر فارسی و نرمال‌سازی متن؛
- SFT → DPO/RLHF سبک → تقطیر از مدل‌های مجاز؛
- ارزیابی روی بنچمارک‌های چندزبانه و فارسی.

این موارد در `docs/FRONTIER_NOTES.md` توضیح داده شده‌اند.
