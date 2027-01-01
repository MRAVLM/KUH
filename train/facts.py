#!/usr/bin/env python3
"""Curated short facts for KUH (fa + en).

Single source of truth used by:
  - train/make_seed.py   -> question/answer pairs for SFT training
  - train/build_kb.py    -> offline knowledge base (knowledge/kuh-facts.jsonl)

Every fact is tiny on purpose: the context window of KUH-Tiny is 128 tokens.
"""
import re

FACTS = []  # dicts: topic, en, fa, lang_topic


def F(topic_en, topic_fa, en_q, en_a, fa_q, fa_a):
    FACTS.append({
        "topic_en": topic_en,
        "topic_fa": topic_fa,
        "en": (en_q, en_a),
        "fa": (fa_q, fa_a),
    })


# ---------------------------------------------------------------- capitals
CAPITALS = [
    ("France", "Paris", "فرانسه", "پاریس"),
    ("Japan", "Tokyo", "ژاپن", "توکیو"),
    ("Germany", "Berlin", "آلمان", "برلین"),
    ("China", "Beijing", "چین", "پکن"),
    ("India", "New Delhi", "هند", "دهلی نو"),
    ("Russia", "Moscow", "روسیه", "مسکو"),
    ("Italy", "Rome", "ایتالیا", "رم"),
    ("Turkey", "Ankara", "ترکیه", "آنکارا"),
    ("Egypt", "Cairo", "مصر", "قاهره"),
    ("Brazil", "Brasilia", "برزیل", "برازیلیا"),
    ("Spain", "Madrid", "اسپانیا", "مادرید"),
    ("Canada", "Ottawa", "کانادا", "اتاوا"),
    ("Australia", "Canberra", "استرالیا", "کانبرا"),
    ("Saudi Arabia", "Riyadh", "عربستان", "ریاض"),
    ("South Korea", "Seoul", "کره جنوبی", "سئول"),
    ("United Kingdom", "London", "بریتانیا", "لندن"),
    ("Afghanistan", "Kabul", "افغانستان", "کابل"),
    ("Iraq", "Baghdad", "عراق", "بغداد"),
    ("Pakistan", "Islamabad", "پاکستان", "اسلام‌آباد"),
    ("Azerbaijan", "Baku", "آذربایجان", "باکو"),
    ("Armenia", "Yerevan", "ارمنستان", "ایروان"),
    ("United Arab Emirates", "Abu Dhabi", "امارات", "ابوظبی"),
    ("Qatar", "Doha", "قطر", "دوحه"),
    ("Kuwait", "Kuwait City", "کویت", "کویت"),
    ("Oman", "Muscat", "عمان", "مسقط"),
    ("Jordan", "Amman", "اردن", "امان"),
    ("Lebanon", "Beirut", "لبنان", "بیروت"),
    ("Syria", "Damascus", "سوریه", "دمشق"),
    ("Sweden", "Stockholm", "سوئد", "استکهلم"),
    ("Norway", "Oslo", "نروژ", "اسلو"),
    ("Finland", "Helsinki", "فنلاند", "هلسینکی"),
    ("Denmark", "Copenhagen", "دانمارک", "کپنهاگ"),
    ("Poland", "Warsaw", "لهستان", "ورشو"),
    ("Greece", "Athens", "یونان", "آتن"),
    ("Netherlands", "Amsterdam", "هلند", "آمستردام"),
    ("Switzerland", "Bern", "سوئیس", "برن"),
    ("Austria", "Vienna", "اتریش", "وین"),
    ("Belgium", "Brussels", "بلژیک", "بروکسل"),
    ("Portugal", "Lisbon", "پرتغال", "لیسبون"),
    ("Ireland", "Dublin", "ایرلند", "دوبلین"),
    ("Czechia", "Prague", "چک", "پراگ"),
    ("Hungary", "Budapest", "مجارستان", "بوداپست"),
    ("Romania", "Bucharest", "رومانی", "بخارست"),
    ("Ukraine", "Kyiv", "اوکراین", "کی‌یف"),
    ("Mexico", "Mexico City", "مکزیک", "مکزیکوسیتی"),
    ("Argentina", "Buenos Aires", "آرژانتین", "بوئنوس آیرس"),
    ("Chile", "Santiago", "شیلی", "سانتیاگو"),
    ("Peru", "Lima", "پرو", "لیما"),
    ("Colombia", "Bogota", "کلمبیا", "بوگوتا"),
    ("South Africa", "Pretoria", "آفریقای جنوبی", "پرتوریا"),
    ("Nigeria", "Abuja", "نیجریه", "آبوجا"),
    ("Kenya", "Nairobi", "کنیا", "نایروبی"),
    ("Morocco", "Rabat", "مراکش", "رباط"),
    ("Tunisia", "Tunis", "تونس", "تونس"),
    ("Algeria", "Algiers", "الجزایر", "الجزیره"),
    ("Sudan", "Khartoum", "سودان", "خارطوم"),
    ("Kazakhstan", "Astana", "قزاقستان", "آستانه"),
    ("Indonesia", "Jakarta", "اندونزی", "جاکارتا"),
    ("Thailand", "Bangkok", "تایلند", "بانکوک"),
    ("Vietnam", "Hanoi", "ویتنام", "هانوی"),
    ("Malaysia", "Kuala Lumpur", "مالزی", "کوالالامپور"),
    ("New Zealand", "Wellington", "نیوزیلند", "ولینگتون"),
]
for en_c, en_cap, fa_c, fa_cap in CAPITALS:
    F(en_c, fa_c,
      "What is the capital of %s?" % en_c, "The capital of %s is %s." % (en_c, en_cap),
      "پایتخت %s کجاست؟" % fa_c, "پایتخت %s %s است." % (fa_c, fa_cap))

# ---------------------------------------------------------------- planets
PLANETS = [
    ("Mercury", "ماه", "closest to the Sun", "نزدیک‌ترین سیاره به خورشید"),
    ("Venus", "ناهید", "the hottest planet", "گرم‌ترین سیاره"),
    ("Earth", "زمین", "the planet where we live", "سیاره‌ای که ما در آن زندگی می‌کنیم"),
    ("Mars", "مریخ", "called the red planet", "سیاره‌ی سرخ"),
    ("Jupiter", "مشتری", "the largest planet", "بزرگ‌ترین سیاره"),
    ("Saturn", "کیوان", "famous for its rings", "معروف به حلقه‌هایش"),
    ("Uranus", "اورانوس", "an ice giant that rotates on its side", "غول یخی که روی پهلو می‌چرخد"),
    ("Neptune", "نپتون", "the farthest planet from the Sun", "دورترین سیاره از خورشید"),
]
for en_p, fa_p, en_d, fa_d in PLANETS:
    F(en_p, fa_p,
      "What is special about the planet %s?" % en_p, "%s is %s." % (en_p, en_d),
      "%s چه ویژگی دارد؟" % fa_p, "%s %s است." % (fa_p, fa_d))
F("Solar System", "منظومه شمسی",
  "How many planets are in the solar system?", "There are 8 planets in the solar system.",
  "منظومه‌ی شمسی چند سیاره دارد؟", "منظومه‌ی شمسی ۸ سیاره دارد.")
F("Solar System", "منظومه شمسی",
  "Which planet do we live on?", "We live on Earth.",
  "ما روی کدام سیاره زندگی می‌کنیم؟", "ما روی زمین زندگی می‌کنیم.")
F("Moon", "ماه",
  "What is the natural satellite of Earth?", "The Moon is the natural satellite of Earth.",
  "قمر طبیعی زمین چیست؟", "ماه قمر طبیعی زمین است.")

# ---------------------------------------------------------------- elements
ELEMENTS = [
    ("Hydrogen", "هیدروژن", "H", 1), ("Helium", "هلیم", "He", 2),
    ("Carbon", "کربن", "C", 6), ("Nitrogen", "نیتروژن", "N", 7),
    ("Oxygen", "اکسیژن", "O", 8), ("Neon", "نئون", "Ne", 10),
    ("Sodium", "سدیم", "Na", 11), ("Magnesium", "منیزیم", "Mg", 12),
    ("Aluminium", "آلومینیوم", "Al", 13), ("Silicon", "سیلیکون", "Si", 14),
    ("Chlorine", "کلر", "Cl", 17), ("Potassium", "پتاسیم", "K", 19),
    ("Calcium", "کلسیم", "Ca", 20), ("Iron", "آهن", "Fe", 26),
    ("Copper", "مس", "Cu", 29), ("Zinc", "روی", "Zn", 30),
    ("Silver", "نقره", "Ag", 47), ("Gold", "طلا", "Au", 79),
    ("Mercury", "جیوه", "Hg", 80), ("Lead", "سرب", "Pb", 82),
]
for en_e, fa_e, sym, z in ELEMENTS:
    F(en_e, fa_e,
      "What is the chemical symbol of %s?" % en_e.lower(), "The chemical symbol of %s is %s." % (en_e.lower(), sym),
      "نماد شیمیایی %s چیست؟" % fa_e, "نماد شیمیایی %s %s است." % (fa_e, sym))
    F(en_e, fa_e,
      "What is the atomic number of %s?" % en_e.lower(), "The atomic number of %s is %d." % (en_e.lower(), z),
      "عدد اتمی %s چند است؟" % fa_e, "عدد اتمی %s %s است." % (fa_e, str(z).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))))

# ---------------------------------------------------------------- Persian knowledge
PERSIAN = [
    ("Ferdowsi", "فردوسی", "Who wrote the Shahnameh?", "Ferdowsi wrote the Shahnameh.", "شاهنامه را چه کسی نوشت؟", "فردوسی شاهنامه را نوشت."),
    ("Hafez", "حافظ", "Who wrote the Divan of Hafez?", "Hafez wrote the Divan of Hafez.", "دیوان حافظ را چه کسی نوشت؟", "حافظ دیوان حافظ را نوشت."),
    ("Saadi", "سعدی", "Who wrote Golestan and Bustan?", "Saadi wrote Golestan and Bustan.", "گلستان و بوستان را چه کسی نوشت؟", "سعدی گلستان و بوستان را نوشت."),
    ("Rumi", "مولوی", "Who wrote the Masnavi?", "Rumi wrote the Masnavi.", "مثنوی را چه کسی نوشت؟", "مولوی مثنوی را نوشت."),
    ("Omar Khayyam", "خیام", "Who wrote the Rubaiyat?", "Omar Khayyam wrote the Rubaiyat.", "رباعیات را چه کسی سرود؟", "عمر خیام رباعیات را سرود."),
    ("Cyrus the Great", "کوروش بزرگ", "Who founded the Achaemenid Empire?", "Cyrus the Great founded the Achaemenid Empire.", "بنیان‌گذار شاهنشاهی هخامنشی که بود؟", "کوروش بزرگ بنیان‌گذار شاهنشاهی هخامنشی بود."),
    ("Persepolis", "تخت جمشید", "What was the ceremonial capital of the Achaemenid Empire?", "Persepolis was the ceremonial capital of the Achaemenid Empire.", "پایتخت تشریفاتی هخامنشیان چه بود؟", "تخت جمشید پایتخت تشریفاتی هخامنشیان بود."),
    ("Nowruz", "نوروز", "When is Nowruz?", "Nowruz is on the first day of spring, the first of Farvardin.", "نوروز چه زمانی است؟", "نوروز در نخستین روز بهار، اول فروردین است."),
    ("Iran", "ایران", "What is the official language of Iran?", "The official language of Iran is Persian.", "زبان رسمی ایران چیست؟", "زبان رسمی ایران فارسی است."),
    ("Iran", "ایران", "How many provinces does Iran have?", "Iran has 31 provinces.", "ایران چند استان دارد؟", "ایران ۳۱ استان دارد."),
    ("Iran", "ایران", "What is the currency of Iran?", "The currency of Iran is the rial.", "واحد پول ایران چیست؟", "واحد پول ایران ریال است."),
    ("Mount Damavand", "دماوند", "What is the highest mountain in Iran?", "Mount Damavand is the highest mountain in Iran.", "بلندترین قله‌ی ایران کدام است؟", "دماوند بلندترین قله‌ی ایران است."),
    ("Caspian Sea", "دریای خزر", "What sea is north of Iran?", "The Caspian Sea is north of Iran.", "کدام دریا در شمال ایران است؟", "دریای خزر در شمال ایران است."),
    ("Persian Gulf", "خلیج فارس", "What water body is south of Iran?", "The Persian Gulf is south of Iran.", "کدام آب در جنوب ایران است؟", "خلیج فارس در جنوب ایران است."),
    ("Zagros", "زاگرس", "Where are the Zagros mountains?", "The Zagros mountains are in western Iran.", "رشته‌کوه زاگرس کجاست؟", "رشته‌کوه زاگرس در غرب ایران است."),
    ("Alborz", "البرز", "Where are the Alborz mountains?", "The Alborz mountains are in northern Iran.", "رشته‌کوه البرز کجاست؟", "رشته‌کوه البرز در شمال ایران است."),
    ("Isfahan", "اصفهان", "Is Isfahan a city in Iran?", "Yes, Isfahan is a historic city in Iran.", "آیا اصفهان شهری در ایران است؟", "بله، اصفهان شهری تاریخی در ایران است."),
    ("Shiraz", "شیراز", "Is Shiraz a city in Iran?", "Yes, Shiraz is a historic city in Iran.", "آیا شیراز شهری در ایران است؟", "بله، شیراز شهری تاریخی در ایران است."),
    ("Mashhad", "مشهد", "Is Mashhad a city in Iran?", "Yes, Mashhad is a large city in Iran.", "آیا مشهد شهری در ایران است؟", "بله، مشهد شهری بزرگ در ایران است."),
    ("Tabriz", "تبریز", "Is Tabriz a city in Iran?", "Yes, Tabriz is a large city in Iran.", "آیا تبریز شهری در ایران است؟", "بله، تبریز شهری بزرگ در ایران است."),
    ("Tehran", "تهران", "What is the capital of Iran?", "Tehran is the capital of Iran.", "پایتخت ایران کجاست؟", "تهران پایتخت ایران است."),
    ("Persian alphabet", "الفبای فارسی", "How many letters are in the Persian alphabet?", "The Persian alphabet has 32 letters.", "الفبای فارسی چند حرف دارد؟", "الفبای فارسی ۳۲ حرف دارد."),
]
for tp_en, tp_fa, en_q, en_a, fa_q, fa_a in PERSIAN:
    F(tp_en, tp_fa, en_q, en_a, fa_q, fa_a)

# ---------------------------------------------------------------- world facts
WORLD = [
    ("Pacific Ocean", "اقیانوس آرام", "What is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth.", "بزرگ‌ترین اقیانوس زمین کدام است؟", "اقیانوس آرام بزرگ‌ترین اقیانوس زمین است."),
    ("Nile", "نیل", "What is the longest river in the world?", "The Nile is often called the longest river in the world.", "بلندترین رودخانه‌ی جهان کدام است؟", "رود نیل بلندترین رودخانه‌ی جهان شناخته می‌شود."),
    ("Mount Everest", "اورست", "What is the highest mountain in the world?", "Mount Everest is the highest mountain in the world.", "بلندترین کوه جهان کدام است؟", "کوه اورست بلندترین کوه جهان است."),
    ("Sahara", "صحرای آفریقا", "What is the largest hot desert?", "The Sahara is the largest hot desert.", "بزرگ‌ترین بیابان گرم کدام است؟", "صحرای آفریقا بزرگ‌ترین بیابان گرم است."),
    ("Russia", "روسیه", "What is the largest country by area?", "Russia is the largest country by area.", "بزرگ‌ترین کشور از نظر مساحت کدام است؟", "روسیه بزرگ‌ترین کشور از نظر مساحت است."),
    ("Vatican City", "واتیکان", "What is the smallest country in the world?", "Vatican City is the smallest country in the world.", "کوچک‌ترین کشور جهان کدام است؟", "واتیکان کوچک‌ترین کشور جهان است."),
    ("Greenland", "گرینلند", "What is the largest island in the world?", "Greenland is the largest island in the world.", "بزرگ‌ترین جزیره‌ی جهان کدام است؟", "گرینلند بزرگ‌ترین جزیره‌ی جهان است."),
    ("Continents", "قاره‌ها", "How many continents are there on Earth?", "There are 7 continents on Earth.", "زمین چند قاره دارد؟", "زمین ۷ قاره دارد."),
    ("Lake Baikal", "دریاچه بایکال", "What is the deepest lake in the world?", "Lake Baikal is the deepest lake in the world.", "عمیق‌ترین دریاچه‌ی جهان کدام است؟", "دریاچه‌ی بایکال عمیق‌ترین دریاچه‌ی جهان است."),
    ("Cheetah", "یوزپلنگ", "What is the fastest land animal?", "The cheetah is the fastest land animal.", "سریع‌ترین جانور خشکی کدام است؟", "یوزپلنگ سریع‌ترین جانور خشکی است."),
    ("Blue whale", "نهنگ آبی", "What is the largest animal on Earth?", "The blue whale is the largest animal on Earth.", "بزرگ‌ترین جانور زمین کدام است؟", "نهنگ آبی بزرگ‌ترین جانور زمین است."),
    ("Diamond", "الماس", "What is the hardest natural substance?", "Diamond is the hardest natural substance.", "سخت‌ترین ماده‌ی طبیعی کدام است؟", "الماس سخت‌ترین ماده‌ی طبیعی است."),
    ("Water", "آب", "What is the chemical formula of water?", "The chemical formula of water is H2O.", "فرمول شیمیایی آب چیست؟", "فرمول شیمیایی آب H2O است."),
    ("Carbon dioxide", "کربن دی‌اکسید", "What is the chemical formula of carbon dioxide?", "The chemical formula of carbon dioxide is CO2.", "فرمول شیمیایی کربن دی‌اکسید چیست؟", "فرمول شیمیایی کربن دی‌اکسید CO2 است."),
    ("Water", "آب", "At what temperature does water boil?", "Water boils at 100 degrees Celsius.", "آب در چه دمایی می‌جوشد؟", "آب در ۱۰۰ درجه‌ی سانتی‌گراد می‌جوشد."),
    ("Water", "آب", "At what temperature does water freeze?", "Water freezes at 0 degrees Celsius.", "آب در چه دمایی یخ می‌زند؟", "آب در ۰ درجه‌ی سانتی‌گراد یخ می‌زند."),
    ("Light", "نور", "What is the speed of light?", "The speed of light is about 300,000 kilometers per second.", "سرعت نور چقدر است؟", "سرعت نور حدود ۳۰۰٬۰۰۰ کیلومتر بر ثانیه است."),
    ("Pi", "عدد پی", "What is the value of pi?", "Pi is about 3.14159.", "مقدار عدد پی چقدر است؟", "عدد پی حدود ۳٫۱۴۱۵۹ است."),
    ("English alphabet", "الفبای انگلیسی", "How many letters are in the English alphabet?", "The English alphabet has 26 letters.", "الفبای انگلیسی چند حرف دارد؟", "الفبای انگلیسی ۲۶ حرف دارد."),
    ("Chess", "شطرنج", "How many pieces are on a chess board at the start?", "A chess game starts with 32 pieces.", "بازی شطرنج در ابتدا چند مهره دارد؟", "بازی شطرنج در ابتدا ۳۲ مهره دارد."),
    ("Human body", "بدن انسان", "How many bones does an adult human body have?", "An adult human body has 206 bones.", "بدن انسان بزرگسال چند استخوان دارد؟", "بدن انسان بزرگسال ۲۰۶ استخوان دارد."),
    ("Moon landing", "فرود روی ماه", "When did humans first land on the Moon?", "Humans first landed on the Moon in 1969.", "انسان نخستین بار چه سالی روی ماه فرود آمد؟", "انسان نخستین بار در سال ۱۹۶۹ روی ماه فرود آمد."),
    ("Apollo 11", "آپولو ۱۱", "Who was the first person to walk on the Moon?", "Neil Armstrong was the first person to walk on the Moon.", "نخستین فردی که روی ماه قدم گذاشت که بود؟", "نیل آرمسترانگ نخستین فردی بود که روی ماه قدم گذاشت."),
    ("World Wide Web", "وب جهانی", "Who invented the World Wide Web?", "Tim Berners-Lee invented the World Wide Web in 1989.", "وب جهانی را چه کسی اختراع کرد؟", "تیم برنرز-لی وب جهانی را در سال ۱۹۸۹ اختراع کرد."),
    ("Rust", "راست", "What is Rust?", "Rust is a programming language for fast and memory-safe software.", "زبان راست چیست؟", "راست یک زبان برنامه‌نویسی برای نرم‌افزار سریع و امن از نظر حافظه است."),
    ("Linux", "لینوکس", "Who created Linux?", "Linus Torvalds created Linux in 1991.", "لینوکس را چه کسی ساخت؟", "لینوس توروالدز لینوکس را در سال ۱۹۹۱ ساخت."),
    ("Python", "پایتون", "Who created the Python programming language?", "Guido van Rossum created Python.", "زبان برنامه‌نویسی پایتون را چه کسی ساخت؟", "گیدو ون روسوم زبان پایتون را ساخت."),
    ("Year", "سال", "How many days are in a normal year?", "A normal year has 365 days.", "یک سال معمولی چند روز است؟", "یک سال معمولی ۳۶۵ روز است."),
    ("Leap year", "سال کبیسه", "How many days are in a leap year?", "A leap year has 366 days.", "سال کبیسه چند روز است؟", "سال کبیسه ۳۶۶ روز است."),
    ("Year", "سال", "How many months are in a year?", "There are 12 months in a year.", "یک سال چند ماه دارد؟", "یک سال ۱۲ ماه دارد."),
    ("Week", "هفته", "How many days are in a week?", "There are 7 days in a week.", "یک هفته چند روز است؟", "یک هفته ۷ روز است."),
    ("Day", "روز", "How many hours are in a day?", "There are 24 hours in a day.", "یک روز چند ساعت است؟", "یک روز ۲۴ ساعت است."),
    ("Hour", "ساعت", "How many minutes are in an hour?", "There are 60 minutes in an hour.", "یک ساعت چند دقیقه است؟", "یک ساعت ۶۰ دقیقه است."),
    ("Minute", "دقیقه", "How many seconds are in a minute?", "There are 60 seconds in a minute.", "یک دقیقه چند ثانیه است؟", "یک دقیقه ۶۰ ثانیه است."),
]
for tp_en, tp_fa, en_q, en_a, fa_q, fa_a in WORLD:
    F(tp_en, tp_fa, en_q, en_a, fa_q, fa_a)

# ---------------------------------------------------------------- translation drills
WORDS = [
    ("day", "روز"), ("night", "شب"), ("morning", "صبح"), ("evening", "عصر"),
    ("book", "کتاب"), ("water", "آب"), ("bread", "نان"), ("friend", "دوست"),
    ("family", "خانواده"), ("city", "شهر"), ("country", "کشور"), ("mountain", "کوه"),
    ("sea", "دریا"), ("sun", "خورشید"), ("moon", "ماه"), ("star", "ستاره"),
    ("tree", "درخت"), ("flower", "گل"), ("road", "جاده"), ("house", "خانه"),
    ("school", "مدرسه"), ("teacher", "معلم"), ("student", "دانش‌آموز"), ("love", "عشق"),
    ("peace", "صلح"), ("hope", "امید"), ("light", "نور"), ("dark", "تاریکی"),
    ("big", "بزرگ"), ("small", "کوچک"), ("new", "جدید"), ("old", "قدیمی"),
    ("fast", "سریع"), ("slow", "آهسته"), ("good", "خوب"), ("bad", "بد"),
    ("one", "یک"), ("two", "دو"), ("three", "سه"), ("four", "چهار"),
    ("five", "پنج"), ("six", "شش"), ("seven", "هفت"), ("eight", "هشت"),
    ("nine", "نه"), ("ten", "ده"),
]
for en_w, fa_w in WORDS:
    F("Word: " + en_w, "واژه: " + fa_w,
      "Translate to Persian: %s" % en_w, fa_w,
      "ترجمه به انگلیسی: %s" % fa_w, en_w)

WEEKDAYS = [
    ("Saturday", "شنبه"), ("Sunday", "یکشنبه"), ("Monday", "دوشنبه"),
    ("Tuesday", "سه‌شنبه"), ("Wednesday", "چهارشنبه"), ("Thursday", "پنجشنبه"),
    ("Friday", "جمعه"),
]
for en_d, fa_d in WEEKDAYS:
    F("Weekday", "روز هفته",
      "Translate to Persian: %s" % en_d, fa_d,
      "ترجمه به انگلیسی: %s" % fa_d, en_d)

MONTHS = [
    ("January", "ژانویه"), ("February", "فوریه"), ("March", "مارس"),
    ("April", "آپریل"), ("May", "مه"), ("June", "ژوئن"),
    ("July", "ژوئیه"), ("August", "اوت"), ("September", "سپتامبر"),
    ("October", "اکتبر"), ("November", "نوامبر"), ("December", "دسامبر"),
]
for en_m, fa_m in MONTHS:
    F("Month", "ماه سال",
      "Translate to Persian: %s" % en_m, fa_m,
      "ترجمه به انگلیسی: %s" % fa_m, en_m)

# ---------------------------------------------------------------- math facts
MATH = [
    ("How many sides does a triangle have?", "A triangle has 3 sides.", "مثلث چند ضلع دارد؟", "مثلث ۳ ضلع دارد."),
    ("How many sides does a square have?", "A square has 4 sides.", "مربع چند ضلع دارد؟", "مربع ۴ ضلع دارد."),
    ("How many degrees are in a right angle?", "A right angle is 90 degrees.", "زاویه‌ی قائمه چند درجه است؟", "زاویه‌ی قائمه ۹۰ درجه است."),
    ("How many degrees are in a circle?", "A circle has 360 degrees.", "دایره چند درجه است؟", "دایره ۳۶۰ درجه است."),
    ("What is an even number?", "An even number can be divided by 2 with no remainder.", "عدد زوج چیست؟", "عدد زوج عددی است که بر ۲ بخش‌پذیر است."),
    ("What is a prime number?", "A prime number has only two divisors: 1 and itself.", "عدد اول چیست؟", "عدد اول فقط بر ۱ و خودش بخش‌پذیر است."),
    ("What is the smallest prime number?", "The smallest prime number is 2.", "کوچک‌ترین عدد اول کدام است؟", "کوچک‌ترین عدد اول ۲ است."),
]
for en_q, en_a, fa_q, fa_a in MATH:
    F("Math", "ریاضی", en_q, en_a, fa_q, fa_a)


def _fa_digits(s):
    return str(s).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))


def math_drills():
    """Return (en_user, en_assistant, fa_user, fa_assistant) tuples for arithmetic."""
    out = []
    for a in range(1, 11):
        for b in range(1, 11):
            p = a * b
            out.append(("%d * %d = ?" % (a, b), "%d * %d = %d." % (a, b, p),
                        "%d × %d چند است؟" % (a, b), "%s × %s = %s" % (_fa_digits(a), _fa_digits(b), _fa_digits(p))))
    for a in range(0, 21):
        for b in range(0, a + 1):
            d = a - b
            out.append(("What is %d - %d?" % (a, b), "%d - %d = %d." % (a, b, d),
                        "%d منهای %d چند است؟" % (a, b), "%s - %s = %s" % (_fa_digits(a), _fa_digits(b), _fa_digits(d))))
    for n in range(1, 16):
        out.append(("%d squared?" % n, "%d squared is %d." % (n, n * n),
                    "مربع %d چند است؟" % n, "مربع %s برابر %s است." % (_fa_digits(n), _fa_digits(n * n))))
    return out


def kb_docs():
    """Build offline knowledge-base documents grouped by topic (fa + en)."""
    topics = {}
    for f in FACTS:
        topics.setdefault(("en", f["topic_en"]), []).append(f["en"][1])
        topics.setdefault(("fa", f["topic_fa"]), []).append(f["fa"][1])
    docs = []
    seen = set()
    for (lang, title), texts in sorted(topics.items()):
        uniq = []
        for t in texts:
            if t not in uniq:
                uniq.append(t)
        text = " ".join(uniq)
        doc = {
            "id": re.sub(r"\s+", "-", title.strip().lower()),
            "title": title,
            "lang": lang,
            "text": text,
            "source": "kuh-curated",
        }
        key = (doc["id"], lang)
        if key in seen:
            continue
        seen.add(key)
        docs.append(doc)
    return docs


if __name__ == "__main__":
    pairs = sum(2 for _ in FACTS)
    print("facts: %d (%d qa pairs), kb docs: %d, math drills: %d"
          % (len(FACTS), pairs, len(kb_docs()), len(math_drills())))
