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
    ("Mercury", "عطارد", "closest to the Sun", "نزدیک‌ترین سیاره به خورشید"),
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
    ("nine", "نه"), ("ten", "ده"), ("hello", "سلام"), ("goodbye", "خداحافظ"),
    ("thanks", "ممنون"), ("yes", "بله"), ("no", "خیر"), ("please", "لطفاً"),
    ("sorry", "ببخشید"), ("cat", "گربه"), ("dog", "سگ"), ("horse", "اسب"),
    ("bird", "پرنده"), ("fish", "ماهی"), ("snow", "برف"), ("rain", "باران"),
    ("wind", "باد"), ("cloud", "ابر"), ("river", "رودخانه"), ("lake", "دریاچه"),
    ("brother", "برادر"), ("sister", "خواهر"), ("mother", "مادر"), ("father", "پدر"),
    ("child", "کودک"), ("man", "مرد"), ("woman", "زن"), ("red", "سرخ"),
    ("blue", "آبی"), ("green", "سبز"), ("yellow", "زرد"), ("black", "سیاه"),
    ("white", "سفید"), ("hot", "داغ"), ("cold", "سرد"), ("happy", "خوشحال"),
    ("sad", "غمگین"), ("easy", "آسان"), ("hard", "سخت"), ("question", "پرسش"),
    ("answer", "پاسخ"), ("work", "کار"), ("time", "زمان"), ("money", "پول"),
    ("health", "سلامت"),
]
for en_w, fa_w in WORDS:
    F("Translate to Persian: " + en_w, "ترجمه به انگلیسی: " + fa_w,
      "Translate to Persian: %s" % en_w, fa_w,
      "ترجمه به انگلیسی: %s" % fa_w, en_w)

WEEKDAYS = [
    ("Saturday", "شنبه"), ("Sunday", "یکشنبه"), ("Monday", "دوشنبه"),
    ("Tuesday", "سه‌شنبه"), ("Wednesday", "چهارشنبه"), ("Thursday", "پنجشنبه"),
    ("Friday", "جمعه"),
]
for en_d, fa_d in WEEKDAYS:
    F("Translate weekday: %s" % en_d, "ترجمه نام روز: %s" % fa_d,
      "Translate to Persian: %s" % en_d, fa_d,
      "ترجمه به انگلیسی: %s" % fa_d, en_d)

MONTHS = [
    ("January", "ژانویه"), ("February", "فوریه"), ("March", "مارس"),
    ("April", "آپریل"), ("May", "مه"), ("June", "ژوئن"),
    ("July", "ژوئیه"), ("August", "اوت"), ("September", "سپتامبر"),
    ("October", "اکتبر"), ("November", "نوامبر"), ("December", "دسامبر"),
]
for en_m, fa_m in MONTHS:
    F("Translate month: %s" % en_m, "ترجمه ماه: %s" % fa_m,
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


# ---------------------------------------------------------------- extended knowledge
MORE = [
    # science
    ("Gravity", "گرانش", "What is gravity?", "Gravity is the force that pulls objects toward each other.",
     "گرانش چیست؟", "گرانش نیرویی است که اجسام را به سوی هم می‌کشد."),
    ("Sound", "صوت", "What is the speed of sound in air?", "Sound travels at about 343 meters per second in air.",
     "سرعت صوت در هوا چقدر است؟", "صوت در هوا حدود ۳۴۳ متر بر ثانیه حرکت می‌کند."),
    ("Photosynthesis", "فتوسنتز", "What is photosynthesis?", "Photosynthesis is how plants make food from sunlight, water and carbon dioxide.",
     "فتوسنتز چیست؟", "فتوسنتز روش ساخت غذا در گیاهان با نور خورشید، آب و کربن دی‌اکسید است."),
    ("Chlorophyll", "کلروفیل", "What makes plants green?", "Chlorophyll makes plants green.",
     "چه چیزی گیاهان را سبز می‌کند؟", "کلروفیل گیاهان را سبز می‌کند."),
    ("DNA", "دی‌ان‌ای", "What carries genetic information in living things?", "DNA carries genetic information in living things.",
     "چه چیزی اطلاعات ژنتیکی موجودات زنده را حمل می‌کند؟", "دی‌ان‌ای اطلاعات ژنتیکی موجودات زنده را حمل می‌کند."),
    ("Cell", "سلول", "What is the basic unit of life?", "The cell is the basic unit of life.",
     "واحد پایه‌ی زندگی چیست؟", "سلول واحد پایه‌ی زندگی است."),
    ("Heart", "قلب", "Which organ pumps blood around the body?", "The heart pumps blood around the body.",
     "کدام اندام خون را در بدن پمپ می‌کند؟", "قلب خون را در بدن پمپ می‌کند."),
    ("Lungs", "شش‌ها", "Which organs help us breathe?", "The lungs help us breathe.",
     "کدام اندام‌ها به تنفس کمک می‌کنند؟", "شش‌ها به تنفس کمک می‌کنند."),
    ("Brain", "مغز", "Which organ controls the body?", "The brain controls the body.",
     "کدام اندام بدن را کنترل می‌کند؟", "مغز بدن را کنترل می‌کند."),
    ("Sun", "خورشید", "What is the closest star to Earth?", "The Sun is the closest star to Earth.",
     "نزدیک‌ترین ستاره به زمین کدام است؟", "خورشید نزدیک‌ترین ستاره به زمین است."),
    ("Sun", "خورشید", "What is the Sun?", "The Sun is a star at the center of our solar system.",
     "خورشید چیست؟", "خورشید ستاره‌ای در مرکز منظومه‌ی شمسی ماست."),
    ("Galaxy", "کهکشان", "What galaxy do we live in?", "We live in the Milky Way galaxy.",
     "ما در کدام کهکشان زندگی می‌کنیم؟", "ما در کهکشان راه شیری زندگی می‌کنیم."),
    ("Sky", "آسمان", "Why is the sky blue?", "The sky looks blue because air scatters blue light more than red light.",
     "چرا آسمان آبی است؟", "آسمان آبی دیده می‌شود چون هوا نور آبی را بیشتر از نور سرخ پراکنده می‌کند."),
    ("Rainbow", "رنگین‌کمان", "How many colors are in a rainbow?", "A rainbow has 7 colors.",
     "رنگین‌کمان چند رنگ دارد؟", "رنگین‌کمان ۷ رنگ دارد."),
    ("Magnet", "آهنربا", "What do magnets attract?", "Magnets attract iron and some other metals.",
     "آهنربا چه چیزهایی را جذب می‌کند؟", "آهنربا آهن و برخی فلزهای دیگر را جذب می‌کند."),
    ("Earth", "زمین", "How long does Earth take to orbit the Sun?", "Earth takes about 365 days to orbit the Sun.",
     "زمین در چه مدت به دور خورشید می‌گردد؟", "زمین حدود ۳۶۵ روز طول می‌کشد تا به دور خورشید بگردد."),
    ("Earth", "زمین", "What causes day and night?", "Earth rotates on its axis and causes day and night.",
     "روز و شب از چه چیزی ایجاد می‌شود؟", "چرخش زمین به دور محور خودش روز و شب را ایجاد می‌کند."),
    ("Season", "فصل", "What causes the seasons?", "The tilt of Earth's axis causes the seasons.",
     "فصل‌ها از چه چیزی ایجاد می‌شوند؟", "کج بودن محور زمین فصل‌ها را ایجاد می‌کند."),
    ("Moon", "ماه", "How long does the Moon take to orbit Earth?", "The Moon takes about 27 days to orbit Earth.",
     "ماه در چه مدت به دور زمین می‌گردد؟", "ماه حدود ۲۷ روز طول می‌کشد تا به دور زمین بگردد."),
    ("Blood", "خون", "What does blood carry through the body?", "Blood carries oxygen and nutrients through the body.",
     "خون چه چیزهایی را در بدن حمل می‌کند؟", "خون اکسیژن و ماده‌های مغذی را در بدن حمل می‌کند."),
    ("Vitamin D", "ویتامین D", "What vitamin does sunlight help the body make?", "Sunlight helps the body make vitamin D.",
     "نور خورشید به ساخت کدام ویتامین در بدن کمک می‌کند؟", "نور خورشید به ساخت ویتامین D در بدن کمک می‌کند."),
    ("Oxygen", "اکسیژن", "What gas do humans need to breathe?", "Humans need oxygen to breathe.",
     "انسان برای تنفس به کدام گاز نیاز دارد؟", "انسان برای تنفس به اکسیژن نیاز دارد."),
    # geography
    ("Asia", "آسیا", "What is the largest continent?", "Asia is the largest continent.",
     "بزرگ‌ترین قاره کدام است؟", "آسیا بزرگ‌ترین قاره است."),
    ("Africa", "آفریقا", "What is the second largest continent?", "Africa is the second largest continent.",
     "دومین قاره‌ی بزرگ کدام است؟", "آفریقا دومین قاره‌ی بزرگ است."),
    ("Australia", "استرالیا", "What is the smallest continent?", "Australia is the smallest continent.",
     "کوچک‌ترین قاره کدام است؟", "استرالیا کوچک‌ترین قاره است."),
    ("Equator", "خط استوا", "What is the equator?", "The equator is an imaginary line around the middle of Earth.",
     "خط استوا چیست؟", "خط استوا یک خط فرضی در میانه‌ی زمین است."),
    ("Amazon", "آمازون", "What is the largest rainforest in the world?", "The Amazon rainforest is the largest rainforest in the world.",
     "بزرگ‌ترین جنگل بارانی جهان کدام است؟", "جنگل بارانی آمازون بزرگ‌ترین جنگل بارانی جهان است."),
    ("Antarctica", "قطب جنوب", "Which continent is the coldest?", "Antarctica is the coldest continent.",
     "سردترین قاره کدام است؟", "قطب جنوب سردترین قاره است."),
    ("Spain", "اسپانیا", "What language is spoken in Spain?", "Spanish is the main language spoken in Spain.",
     "در اسپانیا چه زبانی صحبت می‌شود؟", "زبان اصلی اسپانیا اسپانیایی است."),
    ("Brazil", "برزیل", "What language is spoken in Brazil?", "Portuguese is the main language spoken in Brazil.",
     "در برزیل چه زبانی صحبت می‌شود؟", "زبان اصلی برزیل پرتغالی است."),
    ("Canada", "کانادا", "What are the two official languages of Canada?", "Canada has two official languages: English and French.",
     "دو زبان رسمی کانادا کدام‌اند؟", "کانادا دو زبان رسمی دارد: انگلیسی و فرانسوی."),
    ("Switzerland", "سوئیس", "What is the currency of Switzerland?", "The currency of Switzerland is the Swiss franc.",
     "واحد پول سوئیس چیست؟", "واحد پول سوئیس فرانک سوئیس است."),
    ("Japan", "ژاپن", "What is the currency of Japan?", "The currency of Japan is the yen.",
     "واحد پول ژاپن چیست؟", "واحد پول ژاپن ین است."),
    ("United States", "ایالات متحده", "What is the currency of the United States?", "The currency of the United States is the dollar.",
     "واحد پول ایالات متحده چیست؟", "واحد پول ایالات متحده دلار است."),
    ("Nordic countries", "کشورهای نوردیک", "Which countries are called Nordic?", "The Nordic countries are Denmark, Finland, Iceland, Norway and Sweden.",
     "کشورهای نوردیک کدام‌اند؟", "کشورهای نوردیک دانمارک، فنلاند، ایسلند، نروژ و سوئد هستند."),
    ("Island", "جزیره", "What is an island?", "An island is a piece of land surrounded by water.",
     "جزیره چیست؟", "جزیره خشکی است که آب دور آن را گرفته است."),
    ("Peninsula", "شبه‌جزیره", "What is a peninsula?", "A peninsula is land surrounded by water on most sides.",
     "شبه‌جزیره چیست؟", "شبه‌جزیره خشکی است که از بیشتر طرف‌ها آب دور آن است."),
    ("Desert", "بیابان", "What is a desert?", "A desert is a dry area with very little rain.",
     "بیابان چیست؟", "بیابان منطقه‌ای خشک با بارش بسیار کم است."),
    ("Population", "جمعیت", "Which country has the largest population?", "India has the largest population in the world.",
     "کدام کشور بیشترین جمعیت را دارد؟", "هند بیشترین جمعیت جهان را دارد."),
    ("India", "هند", "What is the currency of India?", "The currency of India is the rupee.",
     "واحد پول هند چیست؟", "واحد پول هند روپیه است."),
    ("China", "چین", "What is the currency of China?", "The currency of China is the yuan.",
     "واحد پول چین چیست؟", "واحد پول چین یوان است."),
    ("Russia", "روسیه", "What is the currency of Russia?", "The currency of Russia is the ruble.",
     "واحد پول روسیه چیست؟", "واحد پول روسیه روبل است."),
    ("Turkey", "ترکیه", "What is the currency of Turkey?", "The currency of Turkey is the lira.",
     "واحد پول ترکیه چیست؟", "واحد پول ترکیه لیر است."),
    ("Saudi Arabia", "عربستان", "What is the currency of Saudi Arabia?", "The currency of Saudi Arabia is the riyal.",
     "واحد پول عربستان چیست؟", "واحد پول عربستان ریال است."),
    ("Afghanistan", "افغانستان", "What is the currency of Afghanistan?", "The currency of Afghanistan is the afghani.",
     "واحد پول افغانستان چیست؟", "واحد پول افغانستان افغانی است."),
    ("Iraq", "عراق", "What is the currency of Iraq?", "The currency of Iraq is the dinar.",
     "واحد پول عراق چیست؟", "واحد پول عراق دینار است."),
    ("Egypt", "مصر", "What is the currency of Egypt?", "The currency of Egypt is the Egyptian pound.",
     "واحد پول مصر چیست؟", "واحد پول مصر پوند مصر است."),
    ("United Kingdom", "بریتانیا", "What is the currency of the United Kingdom?", "The currency of the United Kingdom is the pound sterling.",
     "واحد پول بریتانیا چیست؟", "واحد پول بریتانیا پوند استرلینگ است."),
    # history
    ("Egypt", "مصر", "What are the pyramids of Giza?", "The pyramids of Giza are ancient stone tombs in Egypt.",
     "اهرام جیزه چیستند؟", "اهرام جیزه آرامگاه‌های سنگی باستانی در مصر هستند."),
    ("Great Wall of China", "دیوار بزرگ چین", "Where is the Great Wall of China?", "The Great Wall of China is in China.",
     "دیوار بزرگ چین کجاست؟", "دیوار بزرگ چین در کشور چین است."),
    ("World War II", "جنگ جهانی دوم", "When did World War II end?", "World War II ended in 1945.",
     "جنگ جهانی دوم چه زمانی پایان یافت؟", "جنگ جهانی دوم در سال ۱۹۴۵ پایان یافت."),
    ("Industrial Revolution", "انقلاب صنعتی", "When did the Industrial Revolution begin?", "The Industrial Revolution began in the 18th century in Britain.",
     "انقلاب صنعتی چه زمانی آغاز شد؟", "انقلاب صنعتی در قرن هجدهم در بریتانیا آغاز شد."),
    ("Renaissance", "رنسانس", "Where did the Renaissance begin?", "The Renaissance began in Italy.",
     "رنسانس در کجا آغاز شد؟", "رنسانس در ایتالیا آغاز شد."),
    ("Silk Road", "جاده ابریشم", "What was the Silk Road?", "The Silk Road was an ancient trade route between Asia and Europe.",
     "جاده‌ی ابریشم چه بود؟", "جاده‌ی ابریشم مسیر تجاری باستانی میان آسیا و اروپا بود."),
    ("Pyramids", "اهرام", "Which ancient civilization built the pyramids of Giza?", "Ancient Egyptians built the pyramids of Giza.",
     "کدام تمدن باستانی اهرام جیزه را ساخت؟", "مصریان باستان اهرام جیزه را ساختند."),
    ("Alexander the Great", "اسکندر مقدونی", "Who was Alexander the Great?", "Alexander the Great was a king of Macedonia and a famous conqueror.",
     "اسکندر مقدونی که بود؟", "اسکندر مقدونی پادشاه مقدونیه و فاتحی مشهور بود."),
    ("Mongol Empire", "امپراتوری مغول", "Who founded the Mongol Empire?", "Genghis Khan founded the Mongol Empire.",
     "امپراتوری مغول را چه کسی بنیان گذاشت؟", "چنگیزخان امپراتوری مغول را بنیان گذاشت."),
    ("Ottoman Empire", "امپراتوری عثمانی", "When did the Ottoman Empire end?", "The Ottoman Empire ended after World War I, in 1922.",
     "امپراتوری عثمانی چه زمانی پایان یافت؟", "امپراتوری عثمانی پس از جنگ جهانی اول، در سال ۱۹۲۲ پایان یافت."),
    ("Writing", "خط", "Which ancient civilization invented writing?", "Ancient Sumerians in Mesopotamia invented writing.",
     "کدام تمدن باستانی خط را اختراع کرد؟", "سومری‌های باستان در میان‌رودان خط را اختراع کردند."),
    ("Wheel", "چرخ", "Which invention is one of the oldest?", "The wheel is one of the oldest inventions.",
     "کدام اختراع از کهن‌ترین اختراع‌ها است؟", "چرخ یکی از کهن‌ترین اختراع‌ها است."),
    ("Printing press", "چاپگر", "Who invented the printing press in Europe?", "Johannes Gutenberg invented the printing press in Europe.",
     "ماشین چاپ را در اروپا چه کسی اختراع کرد؟", "یوهانس گوتنبرگ ماشین چاپ را در اروپا اختراع کرد."),
    ("Telegraph", "تلگراف", "What was the telegraph used for?", "The telegraph sent messages over long distances using electrical signals.",
     "تلگراف برای چه کاری استفاده می‌شد؟", "تلگراف پیام‌ها را با سیگنال‌های الکتریکی در مسافت‌های دور می‌فرستاد."),
    ("Persia", "پارس", "What was the old name of Iran?", "Persia was the old name of Iran.",
     "نام قدیمی ایران چه بود؟", "پارس نام قدیمی ایران بود."),
    # Iran
    ("Cyrus Cylinder", "منشور کوروش", "What is the Cyrus Cylinder?", "The Cyrus Cylinder is an ancient clay document from the time of Cyrus the Great.",
     "منشور کوروش چیست؟", "منشور کوروش یک سند گِلی باستانی از زمان کوروش بزرگ است."),
    ("Naqsh-e Jahan Square", "میدان نقش جهان", "Where is Naqsh-e Jahan Square?", "Naqsh-e Jahan Square is in Isfahan, Iran.",
     "میدان نقش جهان کجاست؟", "میدان نقش جهان در اصفهان ایران است."),
    ("Tomb of Hafez", "آرامگاه حافظ", "Where is the Tomb of Hafez?", "The Tomb of Hafez is in Shiraz, Iran.",
     "آرامگاه حافظ کجاست؟", "آرامگاه حافظ در شیراز ایران است."),
    ("Yazd", "یزد", "Which Iranian city is famous for its adobe buildings?", "Yazd is famous for its adobe buildings.",
     "کدام شهر ایران به بناهای خشتی معروف است؟", "یزد به بناهای خشتی معروف است."),
    ("Persian language", "زبان فارسی", "Where is Persian spoken?", "Persian is spoken mainly in Iran, Afghanistan and Tajikistan.",
     "زبان فارسی در کجا صحبت می‌شود؟", "فارسی بیشتر در ایران، افغانستان و تاجیکستان صحبت می‌شود."),
    ("Iran", "ایران", "What colors are in the flag of Iran?", "The flag of Iran has three colors: green, white and red.",
     "پرچم ایران چه رنگ‌هایی دارد؟", "پرچم ایران سه رنگ دارد: سبز، سفید و سرخ."),
    ("Iran", "ایران", "What calendar does Iran use?", "Iran uses the Persian Solar Hijri calendar.",
     "ایران از کدام تقویم استفاده می‌کند؟", "ایران از تقویم هجری شمسی استفاده می‌کند."),
    ("Iran", "ایران", "What is the largest lake in Iran?", "Lake Urmia is the largest lake in Iran.",
     "بزرگ‌ترین دریاچه‌ی ایران کدام است؟", "دریاچه‌ی ارومیه بزرگ‌ترین دریاچه‌ی ایران است."),
    ("Iran", "ایران", "What is the longest river in Iran?", "The Karun is the longest river in Iran.",
     "بلندترین رودخانه‌ی ایران کدام است؟", "رود کارون بلندترین رودخانه‌ی ایران است."),
    # literature and arts
    ("Shahnameh", "شاهنامه", "What is the Shahnameh?", "The Shahnameh is an epic poem by Ferdowsi about Persian history and myths.",
     "شاهنامه چیست؟", "شاهنامه منظومه‌ای حماسی از فردوسی درباره‌ی تاریخ و اسطوره‌های ایران است."),
    ("Romeo and Juliet", "رومئو و ژولیت", "Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet.",
     "رومئو و ژولیت را چه کسی نوشت؟", "ویلیام شکسپیر رومئو و ژولیت را نوشت."),
    ("Shakespeare", "شکسپیر", "Who is William Shakespeare?", "William Shakespeare was an English playwright and poet.",
     "ویلیام شکسپیر که بود؟", "ویلیام شکسپیر نمایشنامه‌نویس و شاعر انگلیسی بود."),
    ("Mona Lisa", "مونالیزا", "Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa.",
     "مونالیزا را چه کسی نقاشی کرد؟", "لئوناردو داوینچی مونالیزا را نقاشی کرد."),
    ("Beethoven", "بتهوون", "Who composed the Ninth Symphony?", "Ludwig van Beethoven composed the Ninth Symphony.",
     "سمفونی نهم را چه کسی ساخت؟", "لودویگ ون بتهوون سمفونی نهم را ساخت."),
    ("Mozart", "موتسارت", "Who was a famous child prodigy composer?", "Wolfgang Amadeus Mozart was a famous child prodigy composer.",
     "کدام آهنگساز مشهور در کودکی نابغه بود؟", "ولفگانگ آمادئوس موتسارت آهنگسازی مشهور و نابغه در کودکی بود."),
    ("Novel", "رمان", "What is a novel?", "A novel is a long written story.",
     "رمان چیست؟", "رمان داستانی بلند و نوشته‌شده است."),
    ("Poetry", "شعر", "What is poetry?", "Poetry is writing that uses rhythm and imagery.",
     "شعر چیست؟", "شعر نوشته‌ای است که از وزن و تصویر استفاده می‌کند."),
    ("Calligraphy", "خطاطی", "What is calligraphy?", "Calligraphy is the art of beautiful writing.",
     "خطاطی چیست؟", "خطاطی هنر نوشتن زیبا است."),
    # technology
    ("Computer", "رایانه", "What is a computer?", "A computer is a machine that stores and processes data.",
     "رایانه چیست؟", "رایانه ماشینی است که داده‌ها را ذخیره و پردازش می‌کند."),
    ("CPU", "پردازنده", "What does a CPU do?", "A CPU carries out instructions in a computer.",
     "پردازنده چه کاری انجام می‌دهد؟", "پردازنده دستورها را در رایانه اجرا می‌کند."),
    ("RAM", "رم", "What is RAM?", "RAM is fast short-term memory that a computer uses while running programs.",
     "رم چیست؟", "رم حافظه‌ی کوتاه‌مدت و سریعی است که رایانه هنگام اجرای برنامه‌ها استفاده می‌کند."),
    ("Internet", "اینترنت", "What is the Internet?", "The Internet is a global network of connected computers.",
     "اینترنت چیست؟", "اینترنت شبکه‌ای جهانی از رایانه‌های متصل به هم است."),
    ("HTTP", "پروتکل HTTP", "What does HTTP do?", "HTTP is the protocol used to send web pages over the Internet.",
     "پروتکل HTTP چه کاری انجام می‌دهد؟", "HTTP پروتکلی است که برای فرستادن صفحه‌های وب در اینترنت استفاده می‌شود."),
    ("HTML", "اچ‌تی‌ام‌ال", "What is HTML?", "HTML is the language used to build web pages.",
     "زبان HTML چیست؟", "HTML زبانی است که برای ساختن صفحه‌های وب استفاده می‌شود."),
    ("Wi-Fi", "وای‌فای", "What is Wi-Fi?", "Wi-Fi is a wireless technology for connecting devices to a network.",
     "وای‌فای چیست؟", "وای‌فای فناوری بی‌سیمی برای اتصال دستگاه‌ها به شبکه است."),
    ("Smartphone", "گوشی هوشمند", "What is a smartphone?", "A smartphone is a phone that runs apps and connects to the Internet.",
     "گوشی هوشمند چیست؟", "گوشی هوشمند تلفنی است که برنامه‌ها را اجرا می‌کند و به اینترنت وصل می‌شود."),
    ("Open source", "متن‌باز", "What does open source mean?", "Open source means the source code is public and can be studied and shared.",
     "متن‌باز به چه معناست؟", "متن‌باز یعنی کد منبع عمومی است و می‌توان آن را بررسی و به اشتراک گذاشت."),
    ("Algorithm", "الگوریتم", "What is an algorithm?", "An algorithm is a step-by-step set of instructions.",
     "الگوریتم چیست؟", "الگوریتم مجموعه‌ای مرحله‌به‌مرحله از دستورها است."),
    ("Binary", "دودویی", "What is binary?", "Binary is a number system that uses only 0 and 1.",
     "دودویی چیست؟", "دودویی دستگاه شمارشی است که فقط از ۰ و ۱ استفاده می‌کند."),
    ("Byte", "بایت", "How many bits are in a byte?", "There are 8 bits in a byte.",
     "یک بایت چند بیت دارد؟", "یک بایت ۸ بیت دارد."),
    ("Kilobyte", "کیلوبایت", "How many bytes are in a kilobyte in common use?", "In common use, a kilobyte is about 1024 bytes.",
     "در کاربرد رایج یک کیلوبایت چند بایت است؟", "در کاربرد رایج یک کیلوبایت حدود ۱۰۲۴ بایت است."),
    ("AI", "هوش مصنوعی", "What is artificial intelligence?", "Artificial intelligence is the field of making machines perform tasks that need human intelligence.",
     "هوش مصنوعی چیست؟", "هوش مصنوعی حوزه‌ی ساخت ماشین‌هایی است که کارهای نیازمند هوش انسان را انجام می‌دهند."),
    ("Machine learning", "یادگیری ماشین", "What is machine learning?", "Machine learning is a way for computers to learn patterns from data.",
     "یادگیری ماشین چیست؟", "یادگیری ماشین روشی است که رایانه‌ها الگوها را از داده یاد می‌گیرند."),
    ("Free software", "نرم‌افزار آزاد", "Who started the free software movement?", "Richard Stallman started the free software movement.",
     "جنبش نرم‌افزار آزاد را چه کسی آغاز کرد؟", "ریچارد استالمن جنبش نرم‌افزار آزاد را آغاز کرد."),
    # health, food and nature
    ("Body water", "آب بدن", "How much of the human body is water?", "About 60 percent of the human body is water.",
     "حدود چند درصد بدن انسان آب است؟", "حدود ۶۰ درصد بدن انسان آب است."),
    ("Sleep", "خواب", "How many hours of sleep do adults need?", "Most adults need 7 to 8 hours of sleep per night.",
     "بیشتر بزرگسالان چند ساعت خواب در شب نیاز دارند؟", "بیشتر بزرگسالان به ۷ تا ۸ ساعت خواب در شب نیاز دارند."),
    ("Breakfast", "صبحانه", "What is breakfast?", "Breakfast is the first meal of the day.",
     "صبحانه چیست؟", "صبحانه نخستین وعده‌ی غذایی روز است."),
    ("Protein", "پروتئین", "What foods are rich in protein?", "Meat, fish, eggs, beans and nuts are rich in protein.",
     "کدام خوراکی‌ها پروتئین زیادی دارند؟", "گوشت، ماهی، تخم‌مرغ، حبوبات و مغزها پروتئین زیادی دارند."),
    ("Vitamin C", "ویتامین C", "Which fruit is a good source of vitamin C?", "Oranges are a good source of vitamin C.",
     "کدام میوه منبع خوب ویتامین C است؟", "پرتقال منبع خوب ویتامین C است."),
    ("Honey", "عسل", "What is honey?", "Honey is a sweet food made by bees.",
     "عسل چیست؟", "عسل خوراکی شیرینی است که زنبورها می‌سازند."),
    ("Milk", "شیر", "What is milk?", "Milk is a white drink produced by mammals for their young.",
     "شیر چیست؟", "شیر نوشیدنی سفیدی است که پستانداران برای بچه‌های خود تولید می‌کنند."),
    ("Rice", "برنج", "Which grain is a staple food in much of Asia?", "Rice is a staple food in much of Asia.",
     "در بخش بزرگی از آسیا کدام غله خوراک اصلی است؟", "برنج در بخش بزرگی از آسیا خوراک اصلی است."),
    ("Tea", "چای", "Which drink is made from dried leaves?", "Tea is made from dried tea leaves in hot water.",
     "کدام نوشیدنی از برگ‌های خشک درست می‌شود؟", "چای از برگ‌های خشک چای در آب داغ درست می‌شود."),
    ("Apple", "سیب", "What fruit is red or green and round?", "An apple is a round fruit that can be red or green.",
     "کدام میوه گرد است و می‌تواند سرخ یا سبز باشد؟", "سیب میوه‌ای گرد است که می‌تواند سرخ یا سبز باشد."),
    ("Antibiotic", "آنتی‌بیوتیک", "What do antibiotics treat?", "Antibiotics treat bacterial infections.",
     "آنتی‌بیوتیک‌ها چه چیزی را درمان می‌کنند؟", "آنتی‌بیوتیک‌ها عفونت‌های باکتریایی را درمان می‌کنند."),
    ("Vaccine", "واکسن", "What does a vaccine do?", "A vaccine trains the immune system to fight a disease.",
     "واکسن چه کاری انجام می‌دهد؟", "واکسن سیستم ایمنی را برای مبارزه با یک بیماری آموزش می‌دهد."),
    ("Exercise", "ورزش", "Why is exercise good for health?", "Exercise helps the heart, muscles and mood.",
     "چرا ورزش برای سلامت خوب است؟", "ورزش به قلب، ماهیچه‌ها و روحیه کمک می‌کند."),
    ("Forest", "جنگل", "What is a forest?", "A forest is a large area covered with trees.",
     "جنگل چیست؟", "جنگل ناحیه‌ی بزرگی است که با درختان پوشیده شده است."),
    ("Recycling", "بازیافت", "What is recycling?", "Recycling is turning waste into new materials.",
     "بازیافت چیست؟", "بازیافت تبدیل پسماند به ماده‌های جدید است."),
    ("Bee", "زنبور", "Why are bees important?", "Bees pollinate many plants and crops.",
     "چرا زنبورها مهم‌اند؟", "زنبورها بسیاری از گیاهان و محصول‌ها را گرده‌افشانی می‌کنند."),
    ("Water cycle", "چرخه آب", "What is the water cycle?", "The water cycle is the movement of water through evaporation, clouds and rain.",
     "چرخه‌ی آب چیست؟", "چرخه‌ی آب حرکت آب از راه تبخیر، ابر و باران است."),
    # sports
    ("Chess", "شطرنج", "How many players play a game of chess?", "Two players play a game of chess.",
     "چند بازیکن شطرنج بازی می‌کنند؟", "دو بازیکن شطرنج بازی می‌کنند."),
    ("Football", "فوتبال", "How many players are on a football team on the field?", "A football team has 11 players on the field.",
     "یک تیم فوتبال چند بازیکن در زمین دارد؟", "یک تیم فوتبال ۱۱ بازیکن در زمین دارد."),
    ("Olympics", "المپیک", "How often are the Summer Olympic Games held?", "The Summer Olympic Games are held every four years.",
     "بازی‌های المپیک تابستانی هر چند سال برگزار می‌شوند؟", "بازی‌های المپیک تابستانی هر چهار سال برگزار می‌شوند."),
    ("Marathon", "ماراتن", "How long is a marathon?", "A marathon is 42.195 kilometers long.",
     "ماراتن چند کیلومتر است؟", "ماراتن ۴۲٫۱۹۵ کیلومتر طول دارد."),
    ("Basketball", "بسکتبال", "How many players from each team are on the court in basketball?", "Each basketball team has 5 players on the court.",
     "در بسکتبال از هر تیم چند بازیکن در زمین هستند؟", "در بسکتبال از هر تیم ۵ بازیکن در زمین هستند."),
    ("Tennis", "تنیس", "How many players play singles tennis?", "Two players play singles tennis.",
     "تنیس انفرادی با چند بازیکن انجام می‌شود؟", "تنیس انفرادی با دو بازیکن انجام می‌شود."),
    # society, culture and math facts
    ("Friday", "جمعه", "What is the weekly holiday in Iran?", "Friday is the weekly holiday in Iran.",
     "روز تعطیل هفتگی در ایران کدام است؟", "جمعه روز تعطیل هفتگی در ایران است."),
    ("Library", "کتابخانه", "What is a library?", "A library is a place where books and other materials are kept for reading and borrowing.",
     "کتابخانه چیست؟", "کتابخانه جایی است که کتاب‌ها و منابع دیگر برای خواندن و امانت نگه‌داری می‌شوند."),
    ("Museum", "موزه", "What is a museum?", "A museum is a place that keeps and shows objects of art, history or science.",
     "موزه چیست؟", "موزه جایی است که اشیای هنری، تاریخی یا علمی را نگه می‌دارد و نشان می‌دهد."),
    ("University", "دانشگاه", "What is a university?", "A university is a place for higher education and research.",
     "دانشگاه چیست؟", "دانشگاه جایی برای آموزش عالی و پژوهش است."),
    ("Calendar", "تقویم", "How many months are in the Persian calendar?", "The Persian calendar has 12 months.",
     "تقویم شمسی چند ماه دارد؟", "تقویم شمسی ۱۲ ماه دارد."),
    ("Persian New Year", "سال نو ایرانی", "What is the first month of the Persian calendar?", "Farvardin is the first month of the Persian calendar.",
     "نخستین ماه تقویم شمسی کدام است؟", "فروردین نخستین ماه تقویم شمسی است."),
    ("Math", "ریاضی", "How many sides does a pentagon have?", "A pentagon has 5 sides.",
     "پنج‌ضلعی چند ضلع دارد؟", "پنج‌ضلعی ۵ ضلع دارد."),
    ("Math", "ریاضی", "How many sides does a hexagon have?", "A hexagon has 6 sides.",
     "شش‌ضلعی چند ضلع دارد؟", "شش‌ضلعی ۶ ضلع دارد."),
    ("Math", "ریاضی", "How many sides does an octagon have?", "An octagon has 8 sides.",
     "هشت‌ضلعی چند ضلع دارد؟", "هشت‌ضلعی ۸ ضلع دارد."),
    ("Math", "ریاضی", "What is an odd number?", "An odd number is not divisible by 2.",
     "عدد فرد چیست؟", "عدد فرد عددی است که بر ۲ بخش‌پذیر نیست."),
    ("Math", "ریاضی", "What is a numerator?", "The numerator is the top number of a fraction.",
     "صورت کسر چیست؟", "صورت کسر عدد بالایی در یک کسر است."),
    ("Math", "ریاضی", "What is the radius of a circle?", "The radius is the distance from the center of a circle to its edge.",
     "شعاع دایره چیست؟", "شعاع فاصله‌ی مرکز دایره تا لبه‌ی آن است."),
]
for tp_en, tp_fa, en_q, en_a, fa_q, fa_a in MORE:
    F(tp_en, tp_fa, en_q, en_a, fa_q, fa_a)

import facts_extra  # noqa: E402
_seen_extra = set()
for tp_en, tp_fa, en_q, en_a, fa_q, fa_a in facts_extra.EXTRA:
    if en_q in _seen_extra or fa_q in _seen_extra:
        continue
    _seen_extra.add(en_q)
    _seen_extra.add(fa_q)
    F(tp_en, tp_fa, en_q, en_a, fa_q, fa_a)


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
    """Build one offline knowledge-base document per fact and language.

    One fact per document keeps the answer short and stops unrelated facts
    with the same topic from competing during retrieval.
    """
    docs = []
    for i, f in enumerate(FACTS):
        docs.append({
            "id": "f%03d-en" % i,
            "title": f["topic_en"],
            "lang": "en",
            "text": f["en"][1],
            "source": "kuh-curated",
        })
        docs.append({
            "id": "f%03d-fa" % i,
            "title": f["topic_fa"],
            "lang": "fa",
            "text": f["fa"][1],
            "source": "kuh-curated",
        })
    return docs


if __name__ == "__main__":
    pairs = sum(2 for _ in FACTS)
    print("facts: %d (%d qa pairs), kb docs: %d, math drills: %d"
          % (len(FACTS), pairs, len(kb_docs()), len(math_drills())))
