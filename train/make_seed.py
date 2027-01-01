#!/usr/bin/env python3
"""Build the KUH seed corpus (multilingual chat SFT data).

The corpus is generated from templates so the training pipeline can be
reproduced from scratch without downloading anything.  Each line is a JSON
object: {"messages": [{"role": "user"|"assistant"|"system", "text": "..."}]}.

Usage: python3 train/make_seed.py [--out data/seed.jsonl]
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import facts as factlib  # noqa: E402

random.seed(1337)

LANGS = {
    "en": {
        "hi": "Hello! How can I help you?",
        "hi_a": "Hello! I am KUH. How can I help you?",
        "hey": "Hi! I am here. Ask me anything.",
        "name_q": "Who are you?",
        "name_a": "I am KUH (کوه), a small local AI model that runs on your device.",
        "how": "How are you?",
        "how_a": "I am fine, thank you. I am ready to help.",
        "thanks": "Thank you.",
        "thanks_a": "You are welcome.",
        "bye": "Goodbye.",
        "bye_a": "Goodbye! Take care.",
        "help": "What can you do?",
        "help_a": "I can chat, answer simple questions, read files, search the web when allowed, and work offline.",
        "local": "Do you work offline?",
        "local_a": "Yes. KUH runs fully on your device and does not need the internet.",
        "who_made": "Who made you?",
        "who_made_a": "KUH is an open-source local AI project written in Rust.",
        "cap": "What is the capital of {c}?",
        "cap_a": "The capital of {c} is {cap}.",
    },
    "fa": {
        "hi": "سلام! چطور می‌توانم کمک کنم؟",
        "hi_a": "سلام! من کوه هستم. چطور می‌توانم کمک کنم؟",
        "hey": "سلام! من اینجا هستم. هر چیزی بپرسید.",
        "name_q": "تو کی هستی؟",
        "name_a": "من کوه هستم، یک هوش مصنوعی کوچک و لوکال که روی دستگاه شما اجرا می‌شود.",
        "how": "حالت چطور است؟",
        "how_a": "خوبم، ممنون. آماده‌ی کمک هستم.",
        "thanks": "ممنون.",
        "thanks_a": "خواهش می‌کنم.",
        "bye": "خداحافظ.",
        "bye_a": "خداحافظ! مراقب خودت باش.",
        "help": "چه کارهایی می‌توانی انجام بدهی؟",
        "help_a": "می‌توانم گفتگو کنم، به پرسش‌های ساده پاسخ دهم، فایل بخوانم، در صورت اجازه در وب جستجو کنم و آفلاین کار کنم.",
        "local": "آفلاین کار می‌کنی؟",
        "local_a": "بله. کوه کاملاً روی دستگاه شما اجرا می‌شود و به اینترنت نیاز ندارد.",
        "who_made": "تو را چه کسی ساخته است؟",
        "who_made_a": "کوه یک پروژه‌ی متن‌باز هوش مصنوعی لوکال است که با زبان راست نوشته شده است.",
        "cap": "پایتخت {c} کجاست؟",
        "cap_a": "پایتخت {c} {cap} است.",
    },
    "ar": {
        "hi": "مرحباً! كيف يمكنني مساعدتك؟",
        "hi_a": "مرحباً! أنا كوه. كيف يمكنني مساعدتك؟",
        "hey": "أهلاً! أنا هنا. اسألني أي شيء.",
        "name_q": "من أنت؟",
        "name_a": "أنا كوه (KUH)، نموذج ذكاء اصطناعي محلي صغير يعمل على جهازك.",
        "how": "كيف حالك؟",
        "how_a": "أنا بخير، شكراً لك. أنا مستعد للمساعدة.",
        "thanks": "شكراً.",
        "thanks_a": "على الرحب والسعة.",
        "bye": "مع السلامة.",
        "bye_a": "مع السلامة! اعتن بنفسك.",
        "help": "ماذا تستطيع أن تفعل؟",
        "help_a": "أستطيع المحادثة والإجابة عن الأسئلة البسيطة وقراءة الملفات والبحث في الويب عند السماح والعمل دون اتصال.",
        "local": "هل تعمل دون اتصال؟",
        "local_a": "نعم. يعمل كوه بالكامل على جهازك ولا يحتاج إلى الإنترنت.",
        "who_made": "من صنعك؟",
        "who_made_a": "كوه مشروع مفتوح المصدر للذكاء الاصطناعي المحلي مكتوب بلغة راست.",
        "cap": "ما هي عاصمة {c}؟",
        "cap_a": "عاصمة {c} هي {cap}.",
    },
    "hi": {
        "hi": "नमस्ते! मैं आपकी कैसे मदद कर सकता हूँ?",
        "hi_a": "नमस्ते! मैं कूह हूँ। मैं आपकी कैसे मदद कर सकता हूँ?",
        "hey": "नमस्ते! मैं यहाँ हूँ। कुछ भी पूछिए।",
        "name_q": "तुम कौन हो?",
        "name_a": "मैं कूह (KUH) हूँ, एक छोटा लोकल एआई मॉडल जो आपके डिवाइस पर चलता है।",
        "how": "आप कैसे हैं?",
        "how_a": "मैं ठीक हूँ, धन्यवाद। मैं मदद के लिए तैयार हूँ।",
        "thanks": "धन्यवाद।",
        "thanks_a": "आपका स्वागत है।",
        "bye": "अलविदा।",
        "bye_a": "अलविदा! अपना ख्याल रखें।",
        "help": "आप क्या कर सकते हैं?",
        "help_a": "मैं बातचीत कर सकता हूँ, सरल सवालों के जवाब दे सकता हूँ, फ़ाइलें पढ़ सकता हूँ और अनुमति मिलने पर वेब खोज सकता हूँ।",
        "local": "क्या आप ऑफ़लाइन काम करते हैं?",
        "local_a": "हाँ। कूह पूरी तरह आपके डिवाइस पर चलता है और इंटरनेट की ज़रूरत नहीं है।",
        "who_made": "तुम्हें किसने बनाया?",
        "who_made_a": "कूह एक ओपन-सोर्स लोकल एआई प्रोजेक्ट है जो रस्ट में लिखा गया है।",
        "cap": "{c} की राजधानी क्या है?",
        "cap_a": "{c} की राजधानी {cap} है।",
    },
    "zh": {
        "hi": "你好！我能帮你什么？",
        "hi_a": "你好！我是 KUH。我能帮你什么？",
        "hey": "你好！我在这里。有什么都可以问我。",
        "name_q": "你是谁？",
        "name_a": "我是 KUH（کوه），一个在你的设备上运行的小型本地人工智能模型。",
        "how": "你好吗？",
        "how_a": "我很好，谢谢。我准备好帮忙了。",
        "thanks": "谢谢。",
        "thanks_a": "不客气。",
        "bye": "再见。",
        "bye_a": "再见！保重。",
        "help": "你能做什么？",
        "help_a": "我可以聊天、回答简单问题、读取文件、在允许时搜索网页，并离线工作。",
        "local": "你能离线工作吗？",
        "local_a": "可以。KUH 完全在你的设备上运行，不需要互联网。",
        "who_made": "谁创造了你？",
        "who_made_a": "KUH 是一个用 Rust 编写的开源本地人工智能项目。",
        "cap": "{c}的首都是哪里？",
        "cap_a": "{c}的首都是{cap}。",
    },
    "ru": {
        "hi": "Привет! Чем я могу помочь?",
        "hi_a": "Привет! Я KUH. Чем я могу помочь?",
        "hey": "Привет! Я здесь. Спрашивай что угодно.",
        "name_q": "Кто ты?",
        "name_a": "Я KUH (کوه), небольшая локальная модель ИИ, которая работает на твоём устройстве.",
        "how": "Как дела?",
        "how_a": "У меня всё хорошо, спасибо. Я готов помочь.",
        "thanks": "Спасибо.",
        "thanks_a": "Пожалуйста.",
        "bye": "До свидания.",
        "bye_a": "До свидания! Береги себя.",
        "help": "Что ты умеешь?",
        "help_a": "Я умею общаться, отвечать на простые вопросы, читать файлы, искать в интернете с разрешения и работать офлайн.",
        "local": "Ты работаешь офлайн?",
        "local_a": "Да. KUH работает полностью на твоём устройстве и не нуждается в интернете.",
        "who_made": "Кто тебя создал?",
        "who_made_a": "KUH — это открытый проект локального ИИ, написанный на Rust.",
        "cap": "Какая столица у страны {c}?",
        "cap_a": "Столица страны {c} — {cap}.",
    },
    "es": {
        "hi": "¡Hola! ¿Cómo puedo ayudarte?",
        "hi_a": "¡Hola! Soy KUH. ¿Cómo puedo ayudarte?",
        "hey": "¡Hola! Estoy aquí. Pregúntame lo que quieras.",
        "name_q": "¿Quién eres?",
        "name_a": "Soy KUH (کوه), un pequeño modelo de IA local que funciona en tu dispositivo.",
        "how": "¿Cómo estás?",
        "how_a": "Estoy bien, gracias. Estoy listo para ayudar.",
        "thanks": "Gracias.",
        "thanks_a": "De nada.",
        "bye": "Adiós.",
        "bye_a": "¡Adiós! Cuídate.",
        "help": "¿Qué puedes hacer?",
        "help_a": "Puedo conversar, responder preguntas simples, leer archivos, buscar en la web cuando se permite y trabajar sin conexión.",
        "local": "¿Funcionas sin conexión?",
        "local_a": "Sí. KUH funciona completamente en tu dispositivo y no necesita internet.",
        "who_made": "¿Quién te creó?",
        "who_made_a": "KUH es un proyecto de IA local de código abierto escrito en Rust.",
        "cap": "¿Cuál es la capital de {c}?",
        "cap_a": "La capital de {c} es {cap}.",
    },
}

COUNTRIES = [
    ("Iran", "Tehran", "ایران", "تهران", "إيران", "طهران", "ईरान", "तेहरान", "伊朗", "德黑兰", "Иран", "Тегеран", "Irán", "Teherán"),
    ("France", "Paris", "فرانسه", "پاریس", "فرنسا", "باريس", "फ़्रांस", "पेरिस", "法国", "巴黎", "Франция", "Париж", "Francia", "París"),
    ("Japan", "Tokyo", "ژاپن", "توکیو", "اليابان", "طوكيو", "जापान", "टोक्यो", "日本", "东京", "Япония", "Токио", "Japón", "Tokio"),
    ("Germany", "Berlin", "آلمان", "برلین", "ألمانيا", "برلين", "जर्मनी", "बर्लिन", "德国", "柏林", "Германия", "Берлин", "Alemania", "Berlín"),
    ("China", "Beijing", "چین", "پکن", "الصين", "بكين", "चीन", "बीजिंग", "中国", "北京", "Китай", "Пекин", "China", "Pekín"),
    ("India", "New Delhi", "هند", "دهلی نو", "الهند", "نيودلهي", "भारत", "नई दिल्ली", "印度", "新德里", "Индия", "Нью-Дели", "India", "Nueva Delhi"),
    ("Russia", "Moscow", "روسیه", "مسکو", "روسيا", "موسكو", "रूस", "मॉस्को", "俄罗斯", "莫斯科", "Россия", "Москва", "Rusia", "Moscú"),
    ("Italy", "Rome", "ایتالیا", "رم", "إيطاليا", "روما", "इटली", "रोम", "意大利", "罗马", "Италия", "Рим", "Italia", "Roma"),
    ("Turkey", "Ankara", "ترکیه", "آنکارا", "تركيا", "أنقرة", "तुर्की", "अंकारा", "土耳其", "安卡拉", "Турция", "Анкара", "Turquía", "Ankara"),
    ("Egypt", "Cairo", "مصر", "قاهره", "مصر", "القاهرة", "मिस्र", "काहिरा", "埃及", "开罗", "Египет", "Каир", "Egipto", "El Cairo"),
    ("Brazil", "Brasilia", "برزیل", "برازیلیا", "البرازيل", "برازيليا", "ब्राज़ील", "ब्रासीलिया", "巴西", "巴西利亚", "Бразилия", "Бразилиа", "Brasil", "Brasilia"),
    ("Spain", "Madrid", "اسپانیا", "مادرید", "إسبانيا", "مدريد", "स्पेन", "मैड्रिड", "西班牙", "马德里", "Испания", "Мадрид", "España", "Madrid"),
    ("Canada", "Ottawa", "کانادا", "اتاوا", "كندا", "أوتاوا", "कनाडा", "ओटावा", "加拿大", "渥太华", "Канада", "Оттава", "Canadá", "Ottawa"),
    ("Australia", "Canberra", "استرالیا", "کانبرا", "أستراليا", "كانبرا", "ऑस्ट्रेलिया", "कैनबरा", "澳大利亚", "堪培拉", "Австралия", "Канберра", "Australia", "Canberra"),
    ("Saudi Arabia", "Riyadh", "عربستان", "ریاض", "السعودية", "الرياض", "सऊदी अरब", "रियाद", "沙特阿拉伯", "利雅得", "Саудовская Аравия", "Эр-Рияд", "Arabia Saudita", "Riad"),
    ("South Korea", "Seoul", "کره جنوبی", "سئول", "كوريا الجنوبية", "سيول", "दक्षिण कोरिया", "सियोल", "韩国", "首尔", "Южная Корея", "Сеул", "Corea del Sur", "Seúl"),
    ("UK", "London", "بریتانیا", "لندن", "المملكة المتحدة", "لندن", "ब्रिटेन", "लंदन", "英国", "伦敦", "Великобритания", "Лондон", "Reino Unido", "Londres"),
]

THINK_FA = "حساب می‌کنم: {a} + {b} = {c}."
THINK_EN = "Let me calculate: {a} + {b} = {c}."


def chat(user, assistant, system=None, think=None):
    msgs = []
    if system:
        msgs.append({"role": "system", "text": system})
    msgs.append({"role": "user", "text": user})
    if think:
        msgs.append({"role": "assistant", "text": "<|think|>" + think + "<|endthink|>" + assistant})
    else:
        msgs.append({"role": "assistant", "text": assistant})
    return {"messages": msgs}


def build():
    rows = []
    for lang, t in LANGS.items():
        for key in ("hi", "hey", "name_q", "how", "thanks", "bye", "help", "local", "who_made"):
            if key + "_a" not in t:
                continue
            rows.append(chat(t[key], t[key + "_a"]))
            rows.append(chat(t[key], t[key + "_a"].lower()))
    for c in COUNTRIES:
        en, encap, fa, facap, ar, arcap, hi, hicap, zh, zhcap, ru, rucap, es, escap = c
        rows.append(chat(LANGS["en"]["cap"].format(c=en), LANGS["en"]["cap_a"].format(c=en, cap=encap)))
        rows.append(chat(LANGS["fa"]["cap"].format(c=fa), LANGS["fa"]["cap_a"].format(c=fa, cap=facap)))
        rows.append(chat(LANGS["ar"]["cap"].format(c=ar), LANGS["ar"]["cap_a"].format(c=ar, cap=arcap)))
        rows.append(chat(LANGS["hi"]["cap"].format(c=hi), LANGS["hi"]["cap_a"].format(c=hi, cap=hicap)))
        rows.append(chat(LANGS["zh"]["cap"].format(c=zh), LANGS["zh"]["cap_a"].format(c=zh, cap=zhcap)))
        rows.append(chat(LANGS["ru"]["cap"].format(c=ru), LANGS["ru"]["cap_a"].format(c=ru, cap=rucap)))
        rows.append(chat(LANGS["es"]["cap"].format(c=es), LANGS["es"]["cap_a"].format(c=es, cap=escap)))
        rows.append(chat("Capital of %s?" % en, "The capital of %s is %s." % (en, encap)))
        rows.append(chat("پایتخت %s؟" % fa, "پایتخت %s %s است." % (fa, facap)))
    # Small arithmetic with a visible thinking trace.
    for a in range(0, 21):
        for b in range(0, 11):
            c = a + b
            rows.append(chat("%d + %d = ?" % (a, b), str(c), think=THINK_EN.format(a=a, b=b, c=c)))
            rows.append(chat("%d + %d چند است؟" % (a, b), str(c).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")), think=THINK_FA.format(a=a, b=b, c=c)))
            rows.append(chat("What is %d + %d?" % (a, b), "%d + %d = %d." % (a, b, c)))
    # Counting and simple facts across scripts.
    for i in range(31):
        rows.append(chat("Count to %d." % i, " ".join(str(n) for n in range(i + 1))))
        rows.append(chat("Write the number %d in Persian digits." % i, str(i).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))))
    # File / tool oriented turns.
    file_samples = [
        ("Summarize this file: The project KUH is a local AI written in Rust. It runs offline on phones and computers.", "This file says that KUH is a local AI written in Rust that runs offline."),
        ("خلاصه کن: پروژه کوه یک هوش مصنوعی لوکال است که با زبان راست نوشته شده و آفلاین کار می‌کند.", "این متن درباره‌ی پروژه‌ی کوه است: یک هوش مصنوعی لوکال نوشته‌شده با راست که آفلاین کار می‌کند."),
        ("Extract the keywords: rust, local ai, offline, multilingual, audio, image", "rust, local ai, offline, multilingual, audio, image"),
    ]
    for u, a in file_samples:
        rows.append(chat(u, a))
    # Short facts in English and Persian.
    facts = [
        ("What is the largest planet?", "Jupiter is the largest planet."),
        ("What is the smallest prime number?", "The smallest prime number is 2."),
        ("How many days are in a week?", "There are 7 days in a week."),
        ("How many hours are in a day?", "There are 24 hours in a day."),
        ("What color is the sky on a clear day?", "The sky is blue on a clear day."),
        ("What is water made of?", "Water is made of hydrogen and oxygen."),
        ("بزرگ‌ترین سیاره کدام است؟", "مشتری بزرگ‌ترین سیاره است."),
        ("کوچک‌ترین عدد اول کدام است؟", "کوچک‌ترین عدد اول ۲ است."),
        ("یک هفته چند روز است؟", "یک هفته ۷ روز است."),
        ("یک روز چند ساعت است؟", "یک روز ۲۴ ساعت است."),
        ("آسمان در روز صاف چه رنگی است؟", "آسمان در روز صاف آبی است."),
    ]
    for u, a in facts:
        rows.append(chat(u, a))
    # Language switching drills.
    pairs = [("Hello", "سلام"), ("Thank you", "ممنون"), ("Goodbye", "خداحافظ"), ("Good morning", "صبح بخیر"), ("Good night", "شب بخیر"), ("Yes", "بله"), ("No", "نه")]
    for en, fa in pairs:
        rows.append(chat("Translate to Persian: %s" % en, fa))
        rows.append(chat("Translate to English: %s" % fa, en))
    # Curated knowledge facts (fa + en) from train/facts.py.
    for f in factlib.FACTS:
        en_q, en_a = f["en"]
        fa_q, fa_a = f["fa"]
        rows.append(chat(en_q, en_a))
        rows.append(chat(fa_q, fa_a))
    # Arithmetic drills: multiplication table, subtraction, squares.
    for en_q, en_a, fa_q, fa_a in factlib.math_drills():
        rows.append(chat(en_q, en_a))
        rows.append(chat(fa_q, fa_a))
    random.shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/seed.jsonl")
    args = ap.parse_args()
    rows = build()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote %d conversations to %s" % (len(rows), args.out))


if __name__ == "__main__":
    main()
