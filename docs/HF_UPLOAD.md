# انتشار در Hugging Face

مدل و کارت مدل آماده‌اند. چون در محیط ساخت این مخزن کلید Hugging Face در دسترس نبود، آپلود انجام نشده است. با حساب خودتان در چند دقیقه انجام می‌شود:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli login          # توکن با دسترسی write

# یک مخزن بسازید (نام را دلخواه انتخاب کنید، مثلاً kuh-tiny)
huggingface-cli repo create kuh-tiny --type model

# فایل‌ها را آپلود کنید
huggingface-cli upload kuh-tiny models/kuh-tiny.kuh kuh-tiny.kuh
huggingface-cli upload kuh-tiny models/kuh-tiny-q8_0.kuh kuh-tiny-q8_0.kuh
huggingface-cli upload kuh-tiny models/kuh-tiny-q4_0.kuh kuh-tiny-q4_0.kuh
huggingface-cli upload kuh-tiny docs/MODEL_CARD.md README.md
huggingface-cli upload kuh-tiny assets/logo.svg logo.svg
```

سپس در Hugging Face:

- در فایل `README.md` مخزن مدل، بخش بالای کارت را با YAML زیر شروع کنید تا مدل در فهرست نمایش داده شود:

```yaml
---
license: mit
language:
  - fa
  - en
  - ar
  - hi
  - zh
  - ru
  - es
library_name: kuh
tags:
  - local-ai
  - moe
  - rust
  - offline
---
```

- متن `docs/MODEL_CARD.md` را زیر آن قرار دهید.

## استفاده‌کنندگان

```bash
git clone https://github.com/MRAVLM/KUH
cd KUH && cargo build --release -p kuh-cli
./target/release/kuh serve --model kuh-tiny-q4_0.kuh --port 8080
```
