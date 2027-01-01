# پیاده‌سازی‌های آزمایشی با Blood و Rattle

هسته‌ی اصلی کوه همان Rust است. این پوشه دو بخش از کوه را به دو زبان سیستمی جدید پیاده می‌کند تا مرز جایگزینی هسته روشن شود. این دو بخش به بسته‌ی Rust وصل نیستند و خودشان اجرا می‌شوند.

## ۱. Blood — جست‌وجوی پایگاه دانش (`extensions/blood/kuh-kb/`)

پورت `crates/kuh-tools/src/kb.rs` به Blood نسخه‌ی `0.0.30`:
- نرمال‌سازی فارسی/عربی (ی/ک، ارقام فارسی و عربی، اعراب، نیم‌فاصله)، حذف واژه‌های ایست، تشخیص زبان پرسش؛
- رتبه‌بندی BM25 با `tf`، طول سند و `df`؛ عنوان هر سند دو بار شمرده می‌شود؛
- پاسخ مستقیم از سند وقتی پوشش واژه‌ها دست‌کم ۰٫۶۶ باشد؛
- ورودی: `knowledge/kuh-facts.jsonl`؛ خروجی: سه نتیجه‌ی برتر با برچسب `strong` یا `weak`.

تفاوت با Rust: در Blood تابع لگاریتم استفاده نشده و `idf` تقریب `(N+1)/(df+1)` است؛ پس امتیازها با Rust یکی نیستند، اما ترتیب نتایج در آزمون‌ها یکی بود.

```bash
# ۱) نصب Blood (نسخه‌ی ۰.۰.۳۰) و Clang 16 یا بالاتر
curl -fsSL https://blood-lang.org/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"

# ۲) آزمون‌ها (۵ آزمون، شامل خواندن پایگاه دانش واقعی کوه)
cd extensions/blood/kuh-kb
blood test
blood check
blood lint

# ۳) ساخت فایل اجرایی و اجرا
blood build -o /tmp/kuh-blood
cd ../../..
/tmp/kuh-blood knowledge/kuh-facts.jsonl "پایتخت فرانسه کجاست؟"
/tmp/kuh-blood knowledge/kuh-facts.jsonl What is the chemical symbol of gold?
```

نتیجه‌ی اجراشده در این محیط: `blood test` برابر ۵/۵، `blood check` سالم، `blood lint` صفر یافته، فایل اجرایی ۲۷۵ کیلوبایت. برای مثال‌های آزمون‌شده، سند «فرانسه»، «Gold» و «Ferdowsi» درست انتخاب شدند و پرسش بی‌ربط «Hello how are you» نتیجه نداد.

نکته‌ها:
- Blood در مرحله‌ی پیش‌آلفا است و سازگاری عقب‌رو ندارد.
- لینک اولیه‌ی `github.com/blood-lang/blood` وجود ندارد (۴۰۴). مخزن واقعی `github.com/anomalyco/blood` است.
- برای ساخت بومی به Clang 16+ و کتابخانه‌ی `lld` نیاز است. اگر Clang نباشد، `blood test --engine vm` آزمون‌ها را بدون آن اجرا می‌کند.

## ۲. Rattle — ماشین‌حساب با قرارداد (`extensions/rattle/kuh-calc/`)

پورت `crates/kuh-tools/src/calc.rs` به Rattle نسخه‌ی `0.1.0-preview.4` در گویش Rust (`#![dialect(Rust)]`):
- عملگرهای `+ - * / % ^`، پرانتز، منفی یکانی، `×` و `÷`، و خطاهای فارسی‌پسند؛
- سه تابع هسته‌ی حساب با قرارداد و اثبات‌شده: `add_bounded`، `sub_bounded` و `digit_value`؛
- بقیه‌ی کد (توکن‌ساز و تجزیه‌گر) آزمون دارد، اما قرارداد ندارد و اثبات‌نشده است. این تفاوت را در نظر بگیرید.

```bash
# ۱) Rattle: بسته‌ی پیش‌ساخته‌ی x86-64 Linux (یا ساخت از منبع، ۴ تا ۶ ساعت)
#    منبع رسمی: https://github.com/anthropics/rattle
#    بسته‌ی این آزمون از آینه‌ی جامعه‌ی rattle-foundation گرفته شد (وابسته به Anthropic نیست).
export PATH="/path/to/rattle-x86_64-linux:$PATH"

cd extensions/rattle/kuh-calc
cargo-rattle test
cargo-rattle prove
cargo-rattle run -- "2 + 3 * 4"
```

نتیجه‌ی اجراشده در این محیط:
- `cargo-rattle test`: ۴/۴ آزمون موفق؛
- `cargo-rattle prove`: پیام `Proved kuh_calc`؛ برنامه‌ی اثبات‌شده در `target/prove/bin/kuh_calc`؛
- `cargo-rattle status`: ۳ تابع اثبات‌شده، ۰ اثبات‌نشده با قرارداد، ۹ تابع بدون قرارداد؛
- خروجی: `6 × 7` برابر `42`، `2 + 3 * 4` برابر `14`، و `1 / 0` خطای «division by zero» با کد خروج ۱.

نکته‌ها:
- Rattle یک «پیش‌نمایش پژوهشی» است و بازبینی امنیتی نشده است. طبق مستنداتش، ابزار رسمی فقط از منبع و در ۴ تا ۶ ساعت ساخته می‌شود؛ برای همین از بسته‌ی پیش‌ساخته‌ی `rattle-foundation/rattle` استفاده شد که خودش را وابسته به Anthropic نمی‌داند.
- اثبات فقط برای قراردادهایی است که نوشته شده‌اند. `cargo-rattle prove` خودش هم می‌گوید که ماشین بررسی‌کننده اثبات تأیید نشده است.
- در گویش Rust، سرریز عدد و اندیس بیرون از محدوده هنوز در زمان اجرا بررسی می‌شوند و برنامه ممکن است متوقف شود.

## چرا به هسته‌ی Rust وصل نیستند؟

- Blood و Rattle هر دو هنوز پیش‌نمایش هستند و کتابخانه‌ها و رابط FFI پایدار ندارند.
- اتصال آن‌ها به سرور فعلی یعنی وابستگی به Clang، Cargo/Bazel یا زنجیره‌ی Rattle برای هر کاربر؛ این با هدف «اجرای ساده روی گوشی و کامپیوتر» تضاد دارد.
- مرز FFI در `docs/ARCHITECTURE.md` آمده است: `matvec`، نرمال‌سازی و جست‌وجوی پایگاه دانش می‌توانند اولین گزینه‌های جایگزینی باشند.
