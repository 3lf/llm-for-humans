<div dir="rtl">

<p align="center" dir="rtl"><!--
--><a href="../README.md"><img src="../images/front/switch-wide.webp" width="46.59%" align="top" alt="هر دو جلد"></a><!--
--><a href="../basics/README.md"><img src="../images/front/switch-1.webp" width="26.65%" align="top" alt="جلد اول، کاربردی"></a><!--
--><a href="../engineering/README.md"><img src="../images/front/switch-2.webp" width="26.65%" align="top" alt="جلد دوم، تخصصی"></a><!--
--></p>

# <a id="ico1"><img align="right" src="../images/ui/tools.svg" width="40" height="40" alt=""></a>ساخت PDF و EPUB کتاب‌ها

برای گوشی و کتاب‌خوان، خروجی EPUB بگیر. برای صفحه‌بندی ثابت، از همین متن‌ها PDF بساز. برای خوندن کتاب‌ها بهش نیازی نداری.

مقدمه و فهرست هر جلد توی `README.md` همون جلده. بقیهٔ کتاب رو به ترتیب از `part-01.md` تا آخر می‌خونیم. جلد اول ۹ بخش داره و جلد دوم ۸ بخش. مثلاً برای عوض کردن مثال فصل ۹ جلد دوم، [بخش سوم](../engineering/part-03.md) رو ویرایش کن. لازم نیست یه نسخهٔ جدا برای چاپ درست کنی.

اول Node.js (شاخهٔ ۲۲ از ۲۲٫۱۲٫۰ به بعد یا شاخهٔ ۲۴)، [uv](https://docs.astral.sh/uv/)، پایتون ۳٫۱۰ به بالا و [qpdf](https://github.com/qpdf/qpdf/releases/tag/v12.4.4) رو نصب کن. ما با نسخهٔ ۱۲٫۴٫۴ امتحان کردیم. با `qpdf --version` نسخه‌ت رو ببین. نسخهٔ ۱۱٫۹٫۰ اوبونتو ۲۴٫۰۴ برای جلد دوم فهرستی می‌سازه که نسخهٔ ۱۲٫۴٫۴ در آزمون بارگذاری سریع ردش می‌کنه. نسخهٔ [README Press](https://github.com/3lf/readme-press) توی فایل قفل به کامیت مشخصی از گیت‌هاب وصله. دستور نصب مرورگر پایین اومده. این دستورها برای مک و لینوکسن؛ روی ویندوز از WSL استفاده کن.

شکل‌ها رو مرورگر Playwright می‌کشه. یک بار نصبش کن؛ روی لینوکس <code dir="ltr">--with-deps</code> رو هم به آخر دستور دوم اضافه کن:

```bash
cd engineering/code
uv run --group figures playwright install chromium
```

برای اجرای `npm test` و ساخت بستهٔ انتشار، پروژه رو با Git بگیر. آزمون‌ها کامیت فعلی (`HEAD`) رو می‌خونن. فایل ZIP این اطلاعات رو نداره. اگه فقط EPUB می‌خوای، [راهنمای کتاب‌خوان](#reader) رو ببین.

برای ساخت از روی نسخهٔ Git، از پوشهٔ اصلی پروژه شروع کن.

```bash
cd press
npm ci --ignore-scripts
npx --no-install puppeteer browsers install chrome
npm test
npm run lint
node content.mjs
npm run figures
npm run basics
npm run engineering
```

دستور `npm run figures` فقط بار اول و بعد از تغییر شکل‌ها لازمه. فایل‌ها توی `dist/basics` و `dist/engineering` ساخته می‌شن و هر کتاب یکی دو دقیقه وقت می‌بره. وقتی فقط روی ظاهر کار می‌کنی، چند فصل رو جدا بساز. فصل اولی که اسم می‌بری باید شروع یه بخش باشه. توی جلد دوم، شماره‌های ۲۵ تا ۲۹ پیوست‌ها هستن:

```bash
SAMPLE="9-11" npm run basics
SAMPLE="4-6" npm run engineering
```

<a id="reader"></a>

## کتاب‌خوان و نمایه

برای EPUB مستقل لازم نیست PDF بسازی. دستور زیر هر سه EPUB رو با هم می‌سازه. برای نسخهٔ تصویری جلد دوم، Puppeteer با Chrome از فرمول‌ها عکس می‌گیره. پس حتی برای خروجی مستقل هم توی پوشهٔ `press` اول `npm ci --ignore-scripts` و بعد `npx --no-install puppeteer browsers install chrome` رو بزن. اگه بالا این کار رو کردی، تکرارش لازم نیست. `python3 --version` هم باید ۳٫۱۰ یا بالاتر باشه.

اگه پروژه رو با Git گرفتی، ابزار خودش کامیت رو پیدا می‌کنه. توی پوشه `press` دستور زیر رو بزن. پوشه مقصد باید تازه باشه.

```bash
node epub.mjs --out dist/reader
```

روی مک با حالت تیره، ممکنه عکس فرمول‌ها سیاه روی خاکستری تیره بیفته. برای خروجی با زمینه سفید، به‌جای دستور بالا از Chrome Headless Shell استفاده کن. خط اول فقط برای نصبه.

```bash
npx --no-install puppeteer browsers install chrome-headless-shell
shell_path="$(node --input-type=module -e 'import p from "puppeteer"; console.log(await p.executablePath({headless:"shell"}))')"
test -x "$shell_path" && PUPPETEER_EXECUTABLE_PATH="$shell_path" node epub.mjs --out dist/reader
```

برای ساخت بسته هر دو جلد روی مک، توی خط آخر به‌جای <code dir="ltr">--out dist/reader</code> گزینه <code dir="ltr">--pages</code> رو بذار. متغیر مرورگر رو فقط برای همین دستور تنظیم کن.

اگه فایل ZIP داری، شناسه کامیت رو هم به دستور ساخت EPUB بده. جای `COMMIT` شناسهٔ کامل ۴۰ کاراکتری همون کامیتی رو بذار که ZIP ازش ساخته شده. اگه نمی‌دونی ZIP مال کدوم کامیته، یه نسخهٔ مشخص رو با Git بگیر.

```bash
GITHUB_REPOSITORY=3lf/llm-for-humans GITHUB_SHA=COMMIT node epub.mjs --out dist/reader
```

جلد اول یه فایل داره. جلد دوم رو یک بار با فرمول‌های MathML و یک بار با عکس فرمول‌ها می‌سازیم. اگه کتاب‌خوانت فرمولی رو ناقص نشون داد، نسخه‌ای رو باز کن که اسمش به <code dir="ltr">-images.epub</code> ختم می‌شه. توی هر دو نسخه، یادداشت‌های کنار مثال جدا از متن کد می‌مونن.

دستور `node content.mjs` لینک‌ها، اندازهٔ فایل‌ها، نمایه و رفت‌وبرگشت تمرین‌ها رو چک می‌کنه. با `node content.mjs study` خود نمایه رو می‌بینی. اگه یه بخش زیادی بزرگ شد، دستور زیر پیشنهاد تقسیمش رو توی یه پوشهٔ تازه می‌ذاره. فایل‌های اصلی رو دست نمی‌زنه. قبل از انتقال، لینک‌ها و جای برش رو ببین.

```bash
node content.mjs split engineering/part-03.md .build/split
```

## لینک‌های داخل کتاب

روی نوار بالای مثال بزن تا فایل کامل یا همون چند خط کد توی گیت‌هاب باز بشه. برای مثال کوتاه لازم نیست یه فایل جدا درست کنی. اگه مثال از فایل دیگه‌ای میاد، درست بالای کادر کد مسیرش رو بنویس. مثلاً توی جلد اول برای فایل فرضی `basics/code/demo.py` بنویس <code dir="ltr">&lt;!-- src: code/demo.py --&gt;</code>. توی جلد دوم مسیرها از `engineering/code` شروع می‌شن و اسم بخش کد هم بعد از `#` میاد.

وقتی از یه بخش به بخش دیگه لینک می‌دی، اسم فایل رو هم بنویس. برای نمونه، [قیمت‌ها](../engineering/part-08.md#قیمت‌ها) توی پیوست جلد دومه. توی PDF وقتی از یه بخش به بخش دیگهٔ همون جلد می‌ری، صفحهٔ مقصد توی خود کتاب باز می‌شه. لینک مثال‌های کوتاه هم از روی شمارهٔ خط توی فایل هر بخش ساخته می‌شه. اگه چند جا یه تیتر یکسان داری، برای لینک به اون تیتر یه شناسهٔ جدا درست کن. مثلاً توی جلد دوم قبل از تیتر «کجا می‌شکنه؟» فصل ۱۰، <code dir="ltr">&lt;a id="trouble-10"&gt;&lt;/a&gt;</code> روی یه خط جدا اومده.

وقتی گیت‌هاب PDF رو می‌سازه، لینک‌ها به همون کامیت می‌رن. برای ساخت محلی هم می‌تونی `GITHUB_REPOSITORY` و `GITHUB_SHA` رو با هم تنظیم کنی. اگه شناسهٔ کامیت رو دادی، `check_pdf.py` با Git چک می‌کنه که فایل‌های لینک‌شده توی همون کامیت باشن و با نسخه‌ای که داری یکی باشن. بدون این دو متغیر، لینک‌ها به `main` می‌رن و برای این بررسی به Git نیازی نداری. برای انتشار، `RELEASE_VERSION` اولویت داره و لینک‌ها به تگ همون نسخه برمی‌گردن. آدرس پایین صفحه و کد QR همیشه صفحهٔ اصلی پروژه رو باز می‌کنن.

## نسخه چاپی

نسخه چاپی صفحه‌های سفید، خط‌های نازک و طرح‌های خطی داره تا جوهر کمتری ببره. صفحه‌بندیش با نسخه نمایشگر یکیه:

```bash
npm run basics print
npm run engineering print
```

## پیدا کردن متن یه صفحه

بعد از ساخت PDF کامل، دستور اول می‌گه صفحهٔ ۱۰ جلد اول از کجای متن شروع شده. دومی صفحهٔ مربوط به خط ۱۴۸ رو توی جلد دوم پیدا می‌کنه. برای نسخهٔ چاپی <code dir="ltr">--print</code> رو آخر دستور بذار.

```bash
node locations.mjs basics 10
node locations.mjs engineering engineering/part-01.md 148
```

اگه متن برای چاپ تغییر کرده باشه و نشه با اطمینان خطش رو پیدا کرد، فقط محدودهٔ بخش رو می‌گیری. بعضی صفحه‌ها مثل جلد اصلاً خط متن ندارن.

برای بررسی دقیق‌تر روی یه فصل، Poppler رو نصب کن و این دستورها رو بزن. پوشهٔ هر گزارش باید تازه باشه. نقشه‌ها و گزارش‌های بررسی متن ممکنه مسیر فایل‌ها و متن کتاب رو داشته باشن. خصوصی نگهشون دار.

```bash
SAMPLE=1 PROOF=1 npm run basics
npx --no-install readme-press proof --manifest dist/basics-sample/manifest.json --checks layout --out .build/layout
npx --no-install readme-press proof --manifest dist/basics-sample/manifest.json --checks text --out .build/text
```

اگه دستور آخر خطا داد، متن استخراج‌شده رو کنار خود صفحه ببین. گاهی موقع کپی، پرانتز یا علامت کنار یه کلمهٔ انگلیسی جابه‌جا می‌شه. فرمول‌ها، متن کنارشون و سلول‌های جدول رو هم دستی چک کن. برای مقایسهٔ دو ویرایش، پوشهٔ خروجی قبلی رو کامل نگه دار و مسیرش رو جای <code dir="ltr">../old/basics</code> بذار.

```bash
npx --no-install readme-press diff --from ../old/basics/manifest.json --to dist/basics/manifest.json --quality high --out .build/changes
```

## وقتی صفحه‌ای خالی می‌مونه

ساخت کتاب آخر کار می‌گه کدوم صفحه جای خالی داره و چی کار کنی. پیشنهادهاش مال این دو فهرست توی `basics.config.mjs` و `engineering.config.mjs` هستن:

- فهرست `floats`: شکلی که ته صفحه جا نمی‌شه، می‌ره بالای صفحه بعد و متن، جای خالی رو پر می‌کنه.
- فهرست `tight`: فصلی که صفحه آخرش فقط چند خط داره، یه کم فشرده‌تر می‌شه تا اون صفحه جمع بشه.

لازم نیست خودت دونه‌دونه واردشون کنی: `npm run settle basics` یا `npm run settle engineering` پیشنهادها رو توی این دو فهرست می‌نویسه و کتاب رو دوباره می‌سازه، تا وقتی دیگه پیشنهادی نمونه. آخرش با `git diff` ببین چی عوض شده.

فهرست `starts` توی [volumes.mjs](volumes.mjs) می‌گه هر بخش با چه تیتری شروع می‌شه. اگه اون تیتر توی متن عوض بشه، ساخت کتاب متوقف می‌شه تا توی این فهرست هم عوضش کنی.

قبل از ساخت PDF، `npm run lint` رو بزن تا لینک‌ها، ترتیب فصل‌ها و حجم هر فایل رو چک کنی. برای اینکه با بزرگ‌تر شدن کتاب هم هر بخش کامل باز بشه، نذار حجم هیچ فایل Markdown از ۳۰۰ هزار بایت بیشتر بشه.

## بستهٔ هر دو جلد

برای این مرحله یه نسخهٔ Git از پروژه لازمه. متن و کد رو کامیت کن. بعد از ساخت هر چهار PDF از همون کامیت، از پوشهٔ `press` این دستورها رو بزن:

```bash
node epub.mjs --pages
uv run check_epub.py basics
uv run check_epub.py engineering
npm run numbers -- --epub
node collection.mjs
cd dist/collection
shasum -a 256 -c SHA256SUMS.txt
```

اینجا `npm run numbers` با گزینهٔ <code dir="ltr">--epub</code> حجم هر هفت فایل رو با صفحه‌های دانلود تطبیق می‌ده. این بار فهرست شمارهٔ صفحه توی EPUB به شروع فصل‌ها در PDF مطالعه اشاره می‌کنه. شمارهٔ صفحهٔ وسط یه فصل رو حدس نمی‌زنیم. پوشه‌های `dist/epub` و `dist/collection` باید تازه باشن. برای ساخت دوباره، اول پوشه‌های قبلی رو کنار بذار.

توی `REPORT.md` لینک فایل‌ها رو می‌بینی. بسته شامل چهار PDF، سه EPUB، یک کپی از PDF اول با اسم قدیمی `llm-for-humans-book-high-quality.pdf`، گزارش، `collection.json` و فهرست هش‌هاست. ابزار کد مثال‌ها رو با کامیت کتاب تطبیق می‌ده. خود فایل‌های کد توی ریپو می‌مونن.

فایل مدل‌ها جزو این بسته نیست. اگه فایل آماده داری، برای بررسی محلی با `node collection.mjs --extras assets.json --out dist/with-models` یه بستهٔ جدا بساز. توی `assets.json` یه آرایه از پیوست‌ها بذار. هر مورد مسیر `file` نسبت به ریشهٔ پروژه، اسم عمومی `name` و هش معتبر `sha256` می‌خواد. اگه فایل نباشه یا هش نخونه، بسته ساخته نمی‌شه. گردش‌کار انتشار خودش فایل مدل رو نمی‌فرسته.

## چطور فایل‌های دانلودشده رو بررسی کنم؟

همهٔ فایل‌ها رو از صفحهٔ یک نسخه بگیر. برای هر نسخه یه پوشهٔ جدا بساز.

- **بستهٔ دو جلدی** شامل ۱۱ فایله. هفت فایل اصلی، کپی PDF مطالعهٔ جلد اول با اسم قدیمی، `REPORT.md`، `collection.json` و `SHA256SUMS.txt` رو بگیر. مشخصات فایل‌ها، هش و کامیت منبع توی `collection.json` هستن. قبلاً این اطلاعات توی `manifest.json` بودن.
- **[نسخهٔ قبلی جلد اول](https://github.com/3lf/llm-for-humans/releases/tag/v1.1.0)** سه PDF داره. هر سه رو با `manifest.json` و `SHA256SUMS.txt` همون نسخه بگیر. توی `manifest.json` زیر `outputs` می‌تونی هش هر PDF رو ببینی.

توی پوشهٔ همون نسخه، روی لینوکس `sha256sum -c SHA256SUMS.txt` یا روی مک `shasum -a 256 -c SHA256SUMS.txt` رو بزن. برای بستهٔ دو جلدی باید ۱۰ بار `OK` ببینی و برای نسخهٔ قبلی سه بار. فهرست جدید خود `collection.json` و گزارش رو هم بررسی می‌کنه. فهرست قدیمی فقط سه PDF رو بررسی می‌کنه. اگه فایل مدل رو جدا گرفتی، هش اون رو هم جدا چک کن.

## انتشار نسخه تازه

گیت‌هاب با هر Pull Request متن، مثال‌ها و کد رو چک می‌کنه. وقتی یکی از ورودی‌های کتاب تغییر کنه، می‌تونی از صفحهٔ اجرای `PDF and EPUB` بستهٔ `books` رو هم بگیری.

1. توی [صفحه اول](../README.md) روی دکمه دانلود هر جلد بزن. باید صفحه دانلود [جلد اول](../basics/download.md) یا [جلد دوم](../engineering/download.md) باز بشه. هم دکمه‌ها و هم لینک‌های متنی هر صفحه رو چک کن. این لینک‌ها و لینک‌های مستقیم [فهرست اول](../basics/README.md) و [فهرست دوم](../engineering/README.md) از مسیر `releases/latest/download` به هفت فایل می‌رسن. تا انتشار نسخه تازه، آخرین نسخه عمومی رو می‌گیری. قبل از ساخت، پیام انتظار رو بردار تا توی تگ هم لینک‌ها درست باشن.
2. تاریخ جلد (`DATE` در `book.mjs`) و اسم ویرایش هر جلد (`edition` در `volumes.mjs`) رو چک کن. برای انتشار اصلی، شماره تازه رو بدون حرف `v` توی `version` در `CITATION.cff` بنویس. تاریخ قبلی رو از `date-released` بردار و تا انتشار، خود فیلد رو هم نذار.
3. برای آزمون محلی، قبل از ساخت هر چهار PDF و هر سه EPUB، مثلاً `export RELEASE_VERSION=v2.0.1` رو بزن. شماره نسخه رو تا آخر ساخت بسته عوض نکن. برای پیش‌نمایش بدون تگ از `unset RELEASE_VERSION` استفاده کن.
4. اگه جلد عوض شده، حتی فقط تاریخش، با دستور اول پایتون پایین دوباره بکش و بعد EPUBها رو از نو بساز. تعداد صفحه‌ها و حجم گرد‌شده به نزدیک‌ترین نیم مگابایت رو توی `BOOKS` در [design.html](../images/front/source/design.html) و توی فهرست و صفحه دانلود هر جلد بررسی کن. اگه عددی عوض شده، متن جایگزین تصویرها و حجم فایل‌ها رو هم درست کن. با دستور دوم تصویرهای صفحه اول، فهرست‌ها و صفحه‌های دانلود رو بساز. توی `press` دستورهای `npm run numbers` و `node content.mjs` رو بزن.
5. بعد از مرج روی `main`، از بخش Actions گردش‌کار `Release` رو روی `main` اجرا کن. برای آزمون، شماره تازه‌ای مثل `v2.1.0-rc.1` بده. تگ، نسخه یا پیش‌نویس قبلی با همین شماره جلوی ساخت رو می‌گیره. نسخه آزمایشی جای آخرین نسخه عمومی رو نمی‌گیره.
6. توی پیش‌نویس، اسم و حجم هفت فایل اصلی رو با `collection.json` تطبیق بده. هش هر ۱۰ فایل رو بررسی کن. هر چهار PDF رو باز کن. هر سه EPUB رو هم توی Apple Books یا یه کتاب‌خوان واقعی دیگه باز کن. لینک‌های شناسنامه، مثال‌ها و رفت‌وبرگشت بین دو جلد رو توی کامیت `sourceCommit` چک کن. آدرس‌های یادداشت انتشار باید شماره همین نسخه رو داشته باشن. تا تگ عمومی نشده، لینک‌های تگ رو از روی مسیرشون بررسی کن. اسکریپت همه‌چیز رو نمی‌بینه. پس توی هر EPUB این‌ها رو با چشم ببین:
   - جلد کتاب توی قفسه.
   - عنوان بالای صفحه‌ها.
   - منوی فهرست.
   - آخر صفحهٔ فهرست. بعد از آخرین فصل نباید شمارهٔ صفحه‌ها بیاد.
   - یه صفحه با فرمول پهن، توی هر دو نسخهٔ جلد دوم.
   - یه جدول که دو صفحه جا می‌گیره.
   - یه فصل با تم تیره.
7. بعد از تأیید، نسخه رو منتشر کن. لینک‌های تگ رو این بار از خود کتاب و یادداشت انتشار باز کن. فایل ZIP کد باید مال همین نسخه باشه. برای انتشار اصلی، برچسب `Latest` رو چک کن، هر ۱۱ فایل رو از مسیر `releases/latest/download` بگیر و هش‌ها رو دوباره بسنج. تاریخ واقعی انتشار رو توی `date-released` در `CITATION.cff` ثبت کن. تگ رو جابه‌جا نکن.

دستورهای زیر رو از پوشه اصلی پروژه بزن.

```bash
cd engineering/code
uv run --group pictures python ../../images/scenes/build.py panel-1 panel-2 stand-1 stand-2 epub-cover-1 epub-cover-2
uv run --group pictures python ../../images/front/source/build.py
```

## هر فایل چی کار می‌کنه

| فایل | کارش |
|---|---|
| [`book.mjs`](book.mjs) | تنظیم‌های مشترک PDFها. تنظیم‌های چاپ هر جلد توی `basics.config.mjs` و `engineering.config.mjs` هستن |
| [`volumes.mjs`](volumes.mjs) | عنوان، ویرایش و بخش‌های مشترک PDF و EPUB |
| [`layout.mjs`](layout.mjs) | تنظیم صفحه‌آرایی، سرصفحه و لینک‌ها هنگام ساخت PDF |
| [`content.mjs`](content.mjs) | بررسی لینک‌ها، فهرست تمرین و نمایه |
| [`locations.mjs`](locations.mjs) | پیدا کردن صفحه و خط متن و تطبیق شروع فصل‌ها با PDF |
| [`page-list.py`](page-list.py) | دکمه‌های مخصوص گیت‌هاب رو از EPUB برمی‌داره، جهت نمایش خروجی مثال‌ها رو تنظیم می‌کنه و با گزینهٔ <code dir="ltr">--pages</code> شمارهٔ شروع فصل‌ها رو هم اضافه می‌کنه |
| [`epub.mjs`](epub.mjs) | ساخت فایل‌های کتاب‌خوان |
| [`collection.mjs`](collection.mjs) | تطبیق فایل‌های هر دو جلد با نسخهٔ متن و ساخت بسته |
| [`parts.mjs`](parts.mjs) | فایل‌های هر جلد رو به ترتیب می‌خونه و فصل‌ها رو با فهرست تطبیق می‌ده |
| [`github-page.mjs`](github-page.mjs) | کادرها، گفت‌وگوها و میله‌های صفحه گیت‌هاب رو به بخش‌هایی تبدیل می‌کنه که `theme.css` بهشون ظاهر می‌ده |
| [`prepare.mjs`](prepare.mjs) | متن کتاب رو آماده می‌کنه، فرمول‌ها رو با KaTeX می‌چینه و اول هر فصل فهرست کوتاهش رو می‌ذاره |
| [`look.mjs`](look.mjs) | قلم‌ها، تصویرها و رنگ‌های هر جلد رو کنار هم می‌ذاره |
| [`dress.mjs`](dress.mjs) | جلد، صفحه هر بخش، شروع فصل‌ها، تیترها و کدها رو به شکل نهایی درمیاره و بعد از صفحه‌بندی، سرصفحه و شماره صفحه رو اضافه می‌کنه |
| [`code-notes.mjs`](code-notes.mjs) | یادداشت‌های کوتاه داخل کد اصلی هر فصل جلد دوم |
| [`theme.css`](theme.css)، [`pages.css`](pages.css)، [`print.css`](print.css) | ظاهر متن، ظاهر سرصفحه و شماره صفحه، و تفاوت‌های نسخه چاپی |
| [`lint.mjs`](lint.mjs) | فرمول‌ها و پاراگراف‌هایی رو پیدا می‌کنه که گیت‌هاب اشتباه نشون می‌ده |
| [`build.mjs`](build.mjs) | کتاب رو با [README Press](https://github.com/3lf/readme-press) می‌سازه |
| [`pdf-text.mjs`](pdf-text.mjs) | حرف‌های داخل PDF رو درست می‌کنه تا جست‌وجو و کپی توی Chrome، Firefox و Preview کار کنه |
| [`settle.mjs`](settle.mjs) | پیشنهادهای ساخت کتاب رو توی `floats` و `tight` می‌نویسه و کتاب رو دوباره می‌سازه |
| [`check_pdf.py`](check_pdf.py) | فایل‌های آماده رو بررسی می‌کنه: صفحه‌ها، کلمه‌ها، قلم‌ها، لینک‌ها و فهرست |
| [`check_epub.py`](check_epub.py) | EPUBهای آماده رو بررسی می‌کنه: جلد، عکس‌ها و فهرست‌هایی که نباید دیده بشن |
| [`numbers.mjs`](numbers.mjs) | تعداد صفحه، حجم و لینک دانلود صفحه‌های گیت‌هاب رو با PDFهای آماده مقایسه می‌کنه |

## هر تصویر از کجا میاد

این فایل‌ها رو کد می‌سازه. تصویر رو دستی عوض نکن؛ کد رو عوض کن و دوباره بسازش. دستور کامل، اول هر فایل پایتون نوشته شده.

| تصویر | کد | چی لازم داره |
|---|---|---|
| شکل‌های جلد اول: <code dir="ltr">images/vis-*.webp</code> | [`basics/figures`](../basics/figures) | مرورگر Playwright |
| شکل‌های جلد دوم: <code dir="ltr">engineering/figures/*.webp</code> | [`engineering/figures/src`](../engineering/figures/src) | مرورگر Playwright |
| نشان‌ها و سربرگ بخش‌ها: <code dir="ltr">images/ui</code> | [`images/ui/build.py`](../images/ui/build.py) | مرورگر Playwright |
| صفحه اول: <code dir="ltr">images/front</code> | [`images/front/source/build.py`](../images/front/source/build.py) | مرورگر Playwright |
| جلدها، کلیدها و پیچ‌ها: <code dir="ltr">images/art</code> | [`images/scenes/build.py`](../images/scenes/build.py) | مک با کارت گرافیک؛ هر جلد تا ده دقیقه |
| جلد EPUBها: <code dir="ltr">images/art/epub-cover-*.webp</code> | [`images/scenes/build.py`](../images/scenes/build.py) | PDF مطالعهٔ همون جلد |

روی جلد EPUB همون عنوان، نویسنده و تاریخ صفحهٔ اول PDF میاد. اگه متن، ظاهر یا تصویر جلد رو عوض کردی، اول PDF مطالعه رو بساز. بعد توی پوشهٔ `engineering/code` این دستور رو بزن. اگه یادت بره، `npm run numbers` خطا می‌ده.

```bash
uv run --group pictures python ../../images/scenes/build.py epub-cover-1 epub-cover-2
```

توی PDF، ایموجی‌های ✅ و ❌ کلید می‌شن و بقیه ایموجی‌ها، به‌جز صورتک‌های وسط جمله، نمیان.

</div>
