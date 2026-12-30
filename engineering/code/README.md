<div dir="rtl">

<p align="center" dir="rtl"><!--
--><a href="../../README.md"><img src="../../images/front/switch-wide.webp" width="46.59%" align="top" alt="هر دو جلد"></a><!--
--><a href="../../basics/README.md"><img src="../../images/front/switch-1.webp" width="26.65%" align="top" alt="جلد اول، کاربردی"></a><!--
--><a href="../../engineering/README.md"><img src="../../images/front/switch-2.webp" width="26.65%" align="top" alt="جلد دوم، تخصصی"></a><!--
--></p>

# <a id="ico1"><img align="right" src="../../images/ui/code.svg" width="40" height="40" alt=""></a>کد کتاب

«حافظه پر می‌شه، چون مدل برای هر…» این جمله رو چطور ادامه می‌دی؟ بیا ببینیم «نخودی»، مدل کوچیک کتاب، چی حدس می‌زنه.

## کد همین نسخه رو از کجا بگیرم؟

اگه PDF رو داری، توی شناسنامه روی «کد و فایل‌های همین نسخه» بزن. اگه روی گیت‌هاب می‌خونی، برو به [صفحهٔ اول همین نسخه](../..). توی هر دو حالت، بالای فهرست فایل‌ها از منوی `Code` گزینهٔ `Download ZIP` رو بزن.

برای اینکه کد و PDF مال یه نسخه باشن، هر دو رو از [صفحهٔ همون انتشار](https://github.com/3lf/llm-for-humans/releases) بگیر. زیر `Assets` روی <code dir="ltr">Source&nbsp;code&nbsp;(zip)</code> بزن تا کد رو بگیری. ممکنه کد روی شاخهٔ `main` جلوتر باشه.

فایل رو از حالت فشرده دربیار. توی پوشه‌ای که باز می‌کنی باید `basics` و `engineering` رو کنار هم ببینی.

**مدل آماده لازم دارم؟** نه. اگه فایل زیر توی `Assets` همون نسخه بود و می‌خوای با وزن‌های کتاب امتحان کنی، قبل از اولین اجرا بگیرش. اگه نبود، مستقیم برو سراغ «اولین اجرا». برنامه خودش نخودی رو آموزش می‌ده.

<p dir="ltr"><code>llmeng-models-v2.0.0.zip</code></p>

اگه فایل مدل‌ها رو گرفتی، توی `engineering/code` یه پوشه به اسم <code dir="ltr">.cache</code> بساز و ۱۵ فایل با پسوند <code dir="ltr">.pt</code> رو مستقیم بذار توش. بین این فایل‌ها و پوشهٔ <code dir="ltr">.cache</code> هیچ پوشهٔ دیگه‌ای نباشه.

## اولین اجرا

برای این مثال کارت گرافیک جدا یا حساب پولی لازم نداری. [uv](https://docs.astral.sh/uv/) رو نصب کن. بار اول خودش کتابخونه‌ها رو می‌گیره. روی لینوکس ممکنه چند گیگابایت اینترنت مصرف کنه. روی مک، این نسخه از PyTorch به تراشهٔ اپل و حداقل macOS 14 نیاز داره.

ترمینال رو توی پوشه‌ای که `engineering` توشه باز کن و برو توی پوشهٔ کد.

<p dir="ltr"><code>cd engineering/code</code></p>

حالا مثال فصل ۱ رو با این دستور اجرا کن.

<p dir="ltr"><code>uv run python ch01_text_to_logits.py</code></p>

جلوی `ids` هفت تا عدد می‌بینی. هر عدد شمارهٔ یه تکه از جملهٔ بالای صفحه‌ست. پایین‌تر، جلوی <code dir="ltr">best&nbsp;8</code>، هشت حدس اول نخودی رو می‌بینی. حدس تو هم بینشونه؟

حالا اگه مدل برای هر تکهٔ تازه، همهٔ محاسبات قبلی رو از اول انجام بده، چقدر کار اضافه می‌کنه؟ توی همون ترمینال این مثال فصل ۵ رو اجرا کن.

<p dir="ltr"><code>uv run python ch05_request_cost.py</code></p>

برنامه اول روی نخودی چک می‌کنه که جواب با کش و بدون کش یکی باشه. پایین‌تر، زمان و هزینه رو برای یه مدل بزرگ‌تر تخمین می‌زنه. لازم نیست اون مدل رو دانلود کنی.

<div dir="ltr">

**In English.** The Python examples for volume 2 use English code and Persian sample data. Extract the source archive for your edition. Open a terminal in the root folder. Run the three commands above in sequence. Chapter 1 shows how a small Transformer predicts the next token. Chapter 5 estimates the cost of a request.

</div>

## کتابخونه مشترک

توی چند فصل از فایل‌های [پوشهٔ llmeng](llmeng) استفاده می‌کنیم.

| فایل | کارش چیه؟ |
|---|---|
| [`specs.py`](llmeng/specs.py) | مشخصات نخودی و مدل‌های 8B و 3B، تعداد پارامترها |
| [`model.py`](llmeng/model.py) | یه Transformer کامل با KV Cache |
| [`bpe.py`](llmeng/bpe.py) | ساخت توکنایزر BPE از صفر |
| [`data.py`](llmeng/data.py) | متن آموزشی، تیکت‌های ساختگی و جفت جواب‌ها برای مقایسه |
| [`train.py`](llmeng/train.py) | حلقهٔ آموزش و مدل پایه |
| [`tasks.py`](llmeng/tasks.py) | قالب گفت‌وگو، انتخاب توکن‌ها برای محاسبهٔ خطا و تشخیص موضوع تیکت |
| [`cost.py`](llmeng/cost.py) | محاسبهٔ حجم داده، تعداد عملیات و زمان اجرا |
| [`serving.py`](llmeng/serving.py) | شبیه‌سازی صف و اجرای هم‌زمان چند درخواست |
| [`evaluate.py`](llmeng/evaluate.py) | سنجش کیفیت، بازهٔ اطمینان و مقایسهٔ چند اجرا |
| [`clock.py`](llmeng/clock.py) | گرفتن زمان اجرا روی دستگاهی که کارها رو توی صف می‌ذاره |
| [`cache.py`](llmeng/cache.py) | نگه‌داشتن وزن‌های آموزش‌دیده روی دیسک |
| [`results.py`](llmeng/results.py) | ثبت خروجی و عددهای هر اسکریپت |

کنار `llmeng`، [داده‌های کتاب](data)، [خروجی برنامه‌ها](outputs) و [تست‌ها](tests) هر کدوم پوشهٔ خودشون رو دارن.

## اسکریپت‌ها

زیر اسم هر فصل، اول برنامهٔ اصلی اومده. برای خوندن همون فصل به [فهرست کتاب](../README.md#فهرست-مطالب) برو. کنار برنامه‌هایی که زمان می‌گیرن نوشته «ساعت». موقع اجرای این‌ها کار سنگین دیگه‌ای روی دستگاه انجام نده.

<p dir="rtl"><a id="ico2"><img align="middle" src="../../images/ui/number-b1.svg" width="32" height="32" alt="فصل ۱"></a> <b>از متن تا احتمال</b>
<br><a href="ch01_text_to_logits.py"><code dir="ltr">ch01_text_to_logits.py</code></a> · تبدیل جمله به عدد، حساب کردن احتمال‌ها و انتخاب توکن بعدی</p>

<p dir="rtl"><a id="ico3"><img align="middle" src="../../images/ui/number-b2.svg" width="32" height="32" alt="فصل ۲"></a> <b>مدل چطور یاد می‌گیره</b>
<br><a href="ch02_how_models_learn.py"><code dir="ltr">ch02_how_models_learn.py</code></a> · انتخاب پنجرهٔ آموزش، محاسبهٔ گرادیان با دست و یک گام AdamW
<br><a href="ch02_overfitting.py"><code dir="ltr">ch02_overfitting.py</code></a> · ادامهٔ آموزش بعد از بهترین نتیجه، با سه مقدار برای seed
<br><a href="ch02_seeds.py"><code dir="ltr">ch02_seeds.py</code></a> · چقدر از تفاوت دو اجرا به شانس برمی‌گرده؟
<br><a href="ch02_shift_bug.py"><code dir="ltr">ch02_shift_bug.py</code></a> · اگه مدل به‌جای توکن بعدی خود توکن رو ببینه چی می‌شه؟</p>

<p dir="rtl"><a id="ico4"><img align="middle" src="../../images/ui/number-b3.svg" width="32" height="32" alt="فصل ۳"></a> <b>عددها توی حافظه GPU</b>
<br><a href="ch03_numbers.py"><code dir="ltr">ch03_numbers.py</code></a> · وقتی تغییر وزن اون‌قدر کوچیکه که توی حافظه ثبت نمی‌شه
<br><a href="ch03_transfer.py"><code dir="ltr">ch03_transfer.py</code></a> · زمان شروع و پهنای باند یک کپی <sub>(ساعت)</sub></p>

<p dir="rtl"><a id="ico5"><img align="middle" src="../../images/ui/number-b4.svg" width="32" height="32" alt="فصل ۴"></a> <b>مدل Roofline</b>
<br><a href="ch04_roofline.py"><code dir="ltr">ch04_roofline.py</code></a> · نمودار Roofline همین دستگاه <sub>(ساعت)</sub></p>

<p dir="rtl"><a id="ico6"><img align="middle" src="../../images/ui/number-b5.svg" width="32" height="32" alt="فصل ۵"></a> <b>هزینهٔ یک درخواست</b>
<br><a href="ch05_request_cost.py"><code dir="ltr">ch05_request_cost.py</code></a> · زمان و هزینهٔ هر جواب و اثر صف روی زمان انتظار</p>

<p dir="rtl"><a id="ico7"><img align="middle" src="../../images/ui/number-b6.svg" width="32" height="32" alt="فصل ۶"></a> <b>قانون‌های مقیاس (Scaling Laws)</b>
<br><a href="ch06_scaling_laws.py"><code dir="ltr">ch06_scaling_laws.py</code></a> · از بودجهٔ آموزش تا اندازهٔ مدل
<br><a href="ch06_fit.py"><code dir="ltr">ch06_fit.py</code></a> · پیدا کردن قانون مقیاس از روی چند اجرای شبیه‌سازی‌شده</p>

<p dir="rtl"><a id="ico8"><img align="middle" src="../../images/ui/number-b7.svg" width="32" height="32" alt="فصل ۷"></a> <b>بلوک Transformer از صفر</b>
<br><a href="ch07_transformer_block.py"><code dir="ltr">ch07_transformer_block.py</code></a> · بلوک Transformer از صفر</p>

<p dir="rtl"><a id="ico9"><img align="middle" src="../../images/ui/number-b8.svg" width="32" height="32" alt="فصل ۸"></a> <b>ارزون‌کردن Attention</b>
<br><a href="ch08_attention_variants.py"><code dir="ltr">ch08_attention_variants.py</code></a> · اندازهٔ کش در GQA، MLA و پنجرهٔ لغزان
<br><a href="ch08_recall.py"><code dir="ltr">ch08_recall.py</code></a> · آزمون حافظه برای KV Cache کوچیک‌تر</p>

<p dir="rtl"><a id="ico10"><img align="middle" src="../../images/ui/number-b9.svg" width="32" height="32" alt="فصل ۹"></a> <b>جای توکن‌ها توی متن بلند</b>
<br><a href="ch09_position_long_context.py"><code dir="ltr">ch09_position_long_context.py</code></a> · اجرای RoPE روی متن‌های بلند و بررسی خطای موقعیت
<br><a href="ch09_needle.py"><code dir="ltr">ch09_needle.py</code></a> · مدل تا کجای متن رو واقعاً به یاد میاره؟</p>

<p dir="rtl"><a id="ico11"><img align="middle" src="../../images/ui/number-b10.svg" width="32" height="32" alt="فصل ۱۰"></a> <b>مدل‌های MoE</b>
<br><a href="ch10_mixture_of_experts.py"><code dir="ltr">ch10_mixture_of_experts.py</code></a> · تعداد کل پارامترها و سهمی که برای هر توکن فعال می‌شه
<br><a href="ch10_router.py"><code dir="ltr">ch10_router.py</code></a> · سه راه برای تقسیم کار بین متخصص‌ها
<br><a href="ch10_facts.py"><code dir="ltr">ch10_facts.py</code></a> · با همون مقدار محاسبه، یه لایه چقدر اطلاعات نگه می‌داره؟
<br><a href="ch10_narrow.py"><code dir="ltr">ch10_narrow.py</code></a> · سهم هر متخصص از کار قبل و بعد از فاین‌تیون
<br><a href="ch10_expert_reads.py"><code dir="ltr">ch10_expert_reads.py</code></a> · زمان خوندن وزن‌های متخصص‌ها <sub>(ساعت، با عددهای فصل ۴ روی مک)</sub></p>

<p dir="rtl"><a id="ico12"><img align="middle" src="../../images/ui/number-b11.svg" width="32" height="32" alt="فصل ۱۱"></a> <b>فراتر از یک توکن در هر گام</b>
<br><a href="ch11_beyond_autoregressive.py"><code dir="ltr">ch11_beyond_autoregressive.py</code></a> · حافظه با اندازهٔ ثابت و ساخت متن با دیفیوژن
<br><a href="ch11_mtp.py"><code dir="ltr">ch11_mtp.py</code></a> · حدس دو توکن بعدی با یک حالت پنهان</p>

<p dir="rtl"><a id="ico13"><img align="middle" src="../../images/ui/number-b12.svg" width="32" height="32" alt="فصل ۱۲"></a> <b>دادهٔ آموزش</b>
<br><a href="ch12_data.py"><code dir="ltr">ch12_data.py</code></a> · پاک‌سازی و حذف تکرار با MinHash
<br><a href="ch12_splits.py"><code dir="ltr">ch12_splits.py</code></a> · تکرار دادهٔ آموزش توی آزمون و اشتباه توی برچسب‌ها
<br><a href="ch12_tokenizer.py"><code dir="ltr">ch12_tokenizer.py</code></a> · اثر سهم فارسی توی دادهٔ آموزش توکنایزر</p>

<p dir="rtl"><a id="ico14"><img align="middle" src="../../images/ui/number-b13.svg" width="32" height="32" alt="فصل ۱۳"></a> <b>تنظیمات پیش‌آموزش</b>
<br><a href="ch13_pretraining_recipe.py"><code dir="ltr">ch13_pretraining_recipe.py</code></a> · یک کد، دو اجرا. چرا یکی از وسط راه خراب می‌شه؟
<br><a href="ch13_steady.py"><code dir="ltr">ch13_steady.py</code></a> · سه تغییر برای اینکه بشه نتیجهٔ آموزش رو تکرار کرد
<br><a href="ch13_schedule.py"><code dir="ltr">ch13_schedule.py</code></a> · آخر کار نرخ یادگیری رو کم کنیم چه فرقی می‌کنه؟
<br><a href="ch13_qknorm.py"><code dir="ltr">ch13_qknorm.py</code></a> · نرخ یادگیری زیاد و QK-norm
<br><a href="ch13_precision.py"><code dir="ltr">ch13_precision.py</code></a> · مقیاس‌دادن Loss در FP16
<br><a href="ch13_packing.py"><code dir="ltr">ch13_packing.py</code></a> · پنجره‌های هم‌طول بدون توکن پرکننده، و نشت بین متن‌ها
<br><a href="ch13_failures.py"><code dir="ltr">ch13_failures.py</code></a> · پیدا کردن چهار باگ از روی لاگ
<br><a href="ch13_muon.py"><code dir="ltr">ch13_muon.py</code></a> · مقایسهٔ Muon و AdamW</p>

<p dir="rtl"><a id="ico15"><img align="middle" src="../../images/ui/number-b14.svg" width="32" height="32" alt="فصل ۱۴"></a> <b>آموزش توزیع‌شده</b>
<br><a href="ch14_distributed_training.py"><code dir="ltr">ch14_distributed_training.py</code></a> · شبیه‌سازی All-Reduce، ZeRO و Tensor Parallel توی یه پردازه
<br><a href="ch14_memory.py"><code dir="ltr">ch14_memory.py</code></a> · مصرف حافظهٔ مدل 8B و هزینهٔ محاسبهٔ دوباره
<br><a href="ch14_hang.py"><code dir="ltr">ch14_hang.py</code></a> · چرا وقتی کار یه پردازه تموم می‌شه اون یکی منتظر می‌مونه؟
<br><a href="ch14_real_all_reduce.py"><code dir="ltr">ch14_real_all_reduce.py</code></a> · زمان اجرای All-Reduce بین دو پردازه <sub>(ساعت)</sub></p>

<p dir="rtl"><a id="ico16"><img align="middle" src="../../images/ui/number-b15.svg" width="32" height="32" alt="فصل ۱۵"></a> <b>فاین‌تیون</b>
<br><a href="ch15_lora.py"><code dir="ltr">ch15_lora.py</code></a> · LoRA از صفر، در برابر آموزش کامل و شمارش کلمه
<br><a href="ch15_rates.py"><code dir="ltr">ch15_rates.py</code></a> · نرخ یادگیری مناسب LoRA
<br><a href="ch15_rank.py"><code dir="ltr">ch15_rank.py</code></a> · انتخاب رتبهٔ LoRA و اندازه‌گیری رتبهٔ تغییر وزن‌ها
<br><a href="ch15_memory.py"><code dir="ltr">ch15_memory.py</code></a> · مصرف حافظه موقع فاین‌تیون <sub>(اندازه‌گیری حافظه فقط روی تراشه اپل)</sub>
<br><a href="ch15_failures.py"><code dir="ltr">ch15_failures.py</code></a> · چهار اشتباه که موقع اجرا خطا نمی‌دن
<br><a href="ch15_forgetting.py"><code dir="ltr">ch15_forgetting.py</code></a> · چی از یاد مدل می‌ره و چطور دوباره یادش بدیم؟
<br><a href="ch15_merge.py"><code dir="ltr">ch15_merge.py</code></a> · ادغام آداپتر توی وزن‌های چهاربیتی</p>

<p dir="rtl"><a id="ico17"><img align="middle" src="../../images/ui/number-b16.svg" width="32" height="32" alt="فصل ۱۶"></a> <b>یادگیری از ترجیح (RLHF)</b>
<br><a href="ch16_preferences.py"><code dir="ltr">ch16_preferences.py</code></a> · مدل پاداش و Best-of-n
<br><a href="ch16_dpo.py"><code dir="ltr">ch16_dpo.py</code></a> · آزمایش DPO با سه جواب و بعد با خود نخودی
<br><a href="ch16_best_to_weights.py"><code dir="ltr">ch16_best_to_weights.py</code></a> · آموزش مدل با بهترین جواب‌های خودش
<br><a href="ch16_policy.py"><code dir="ltr">ch16_policy.py</code></a> · مدل پاسخ‌گویی فصل‌های ۱۶ و ۱۷ <sub>(خودش اجرا نمی‌شه)</sub></p>

<p dir="rtl"><a id="ico18"><img align="middle" src="../../images/ui/number-b17.svg" width="32" height="32" alt="فصل ۱۷"></a> <b>یادگیری تقویتی</b>
<br><a href="ch17_rl_reasoning.py"><code dir="ltr">ch17_rl_reasoning.py</code></a> · تغییر احتمال سه جواب با پاداش و محاسبهٔ هزینهٔ تولید جواب
<br><a href="ch17_grpo.py"><code dir="ltr">ch17_grpo.py</code></a> · اجرای GRPO با نمره‌دهی سخت‌گیرانه
<br><a href="ch17_weak_verifier.py"><code dir="ltr">ch17_weak_verifier.py</code></a> · همون GRPO با پاداش ضعیف و پاداش تصادفی
<br><a href="ch17_patched_verifier.py"><code dir="ltr">ch17_patched_verifier.py</code></a> · اصلاح روش نمره دادن و مقایسه با رأی‌گیری</p>

<p dir="rtl"><a id="ico19"><img align="middle" src="../../images/ui/number-b18.svg" width="32" height="32" alt="فصل ۱۸"></a> <b>تقطیر (Distillation)</b>
<br><a href="ch18_distillation.py"><code dir="ltr">ch18_distillation.py</code></a> · دما و دو جهت KL
<br><a href="ch18_students.py"><code dir="ltr">ch18_students.py</code></a> · یک شاگرد با چهار نوع هدف
<br><a href="ch18_top_k.py"><code dir="ltr">ch18_top_k.py</code></a> · شاگردی که فقط محتمل‌ترین توکن‌های معلم رو می‌بینه
<br><a href="ch18_on_policy.py"><code dir="ltr">ch18_on_policy.py</code></a> · شاگردی که متن خودش رو ادامه می‌ده
<br><a href="ch18_tickets.py"><code dir="ltr">ch18_tickets.py</code></a> · اگه معلم به‌جای ۲۰۰ تیکت برچسب‌دار ۸۰۰ تا ببینه، نتیجهٔ شاگرد چقدر عوض می‌شه؟ برای اجرای دوم <code dir="ltr">800</code> رو بعد از اسم فایل بذار.
<br><a href="ch18_choice.py"><code dir="ltr">ch18_choice.py</code></a> · مدل 3B یا 8B با INT4؟</p>

<p dir="rtl"><a id="ico20"><img align="middle" src="../../images/ui/number-b19.svg" width="32" height="32" alt="فصل ۱۹"></a> <b>کوانتیزه‌کردن (Quantization)</b>
<br><a href="ch19_quantization.py"><code dir="ltr">ch19_quantization.py</code></a> · گردکردن وزن‌ها، GPTQ و AWQ
<br><a href="ch19_formats.py"><code dir="ltr">ch19_formats.py</code></a> · اثر عددهای پرت و گرد کردن کش KV، هر بار با توکن‌هایی که تا همون لحظه اومدن
<br><a href="ch19_qat.py"><code dir="ltr">ch19_qat.py</code></a> · آموزش با وزن‌های گرد شده و حذف بخشی از وزن‌ها
<br><a href="ch19_release.py"><code dir="ltr">ch19_release.py</code></a> · قبول یا رد فایل کوچیک‌تر
<br><a href="ch19_unpack.py"><code dir="ltr">ch19_unpack.py</code></a> · یک فایل INT4 با دو سرعت <sub>(ساعت، روی GPU یا تراشهٔ اپل. روی NVIDIA هنوز امتحانش نکردیم.)</sub></p>

<p dir="rtl"><a id="ico21"><img align="middle" src="../../images/ui/number-b20.svg" width="32" height="32" alt="فصل ۲۰"></a> <b>از صف درخواست تا جواب</b>
<br><a href="ch20_serving_engine.py"><code dir="ltr">ch20_serving_engine.py</code></a> · مقایسهٔ روش‌های رسیدگی به درخواست‌ها توی صف
<br><a href="ch20_prefix_tree.py"><code dir="ltr">ch20_prefix_tree.py</code></a> · درخت Prefix Cache
<br><a href="ch20_grammar.py"><code dir="ltr">ch20_grammar.py</code></a> · چطور جواب رو توی قالب JSON نگه داریم؟
<br><a href="ch20_kernels.py"><code dir="ltr">ch20_kernels.py</code></a> · محاسبهٔ Attention بدون ساختن کل ماتریس و هزینهٔ اجرای کرنل‌های کوچیک</p>

<p dir="rtl"><a id="ico22"><img align="middle" src="../../images/ui/number-b21.svg" width="32" height="32" alt="فصل ۲۱"></a> <b>حدس‌زدن چند توکن جلوتر (Speculative Decoding)</b>
<br><a href="ch21_speculative_decoding.py"><code dir="ltr">ch21_speculative_decoding.py</code></a> · اگه چند توکن رو با هم حدس بزنیم، سرعت و جواب چه تغییری می‌کنن؟
<br><a href="ch21_tickets.py"><code dir="ltr">ch21_tickets.py</code></a> · همون دو مدل بعد از فاین‌تیون
<br><a href="ch21_verify_cost.py"><code dir="ltr">ch21_verify_cost.py</code></a> · زمان چک‌کردن چند توکن <sub>(ساعت)</sub></p>

<p dir="rtl"><a id="ico23"><img align="middle" src="../../images/ui/number-b22.svg" width="32" height="32" alt="فصل ۲۲"></a> <b>انتخاب سخت‌افزار</b>
<br><a href="ch22_hardware.py"><code dir="ltr">ch22_hardware.py</code></a> · مقایسهٔ حافظه، سرعت و هزینهٔ دستگاه‌ها
<br><a href="ch22_local_speed.py"><code dir="ltr">ch22_local_speed.py</code></a> · سرعت همین لپ‌تاپ بدون دانلود <sub>(ساعت)</sub></p>

<p dir="rtl"><a id="ico24"><img align="middle" src="../../images/ui/number-b23.svg" width="32" height="32" alt="فصل ۲۳"></a> <b>بنچمارک سرعت بدون خودفریبی</b>
<br><a href="ch23_benchmarking.py"><code dir="ltr">ch23_benchmarking.py</code></a> · شبیه‌سازی درخواست‌ها و خطاهای اندازه‌گیری سرعت
<br><a href="ch23_engines.py"><code dir="ltr">ch23_engines.py</code></a> · با تغییر تعداد درخواست‌ها کدوم روش سریع‌تر می‌شه؟
<br><a href="ch23_same_tokens.py"><code dir="ltr">ch23_same_tokens.py</code></a> · دمای صفر و دسته‌های مختلف
<br><a href="ch23_clock.py"><code dir="ltr">ch23_clock.py</code></a> · مقایسهٔ سه روش اندازه‌گیری زمان اجرا <sub>(ساعت)</sub></p>

<p dir="rtl"><a id="ico25"><img align="middle" src="../../images/ui/number-b24.svg" width="32" height="32" alt="فصل ۲۴"></a> <b>ارزیابی مدل</b>
<br><a href="ch24_models.py"><code dir="ltr">ch24_models.py</code></a> · آموزش و مقایسهٔ دو نسخهٔ نخودی
<br><a href="ch24_memorized.py"><code dir="ltr">ch24_memorized.py</code></a> · مدلی که بخشی از آزمون رو دیده
<br><a href="ch24_evaluation_release.py"><code dir="ltr">ch24_evaluation_release.py</code></a> · آزمون آماری و تصمیم انتشار <sub>(با خروجی دو برنامهٔ بالا)</sub></p>

بعضی برنامه‌ها عددهای یه آزمایش قبلی رو از [پوشهٔ خروجی‌ها](outputs) می‌خونن. اجرای معمولی این فایل‌ها رو تغییر نمی‌ده.

روی مک با تراشهٔ اپل، `ch10_expert_reads.py` برای پیش‌بینی زمان از پهنای باند ثبت‌شدهٔ فصل ۴ استفاده می‌کنه. روی دستگاه‌های دیگه، خودش پهنای باند رو می‌سنجه. اگه می‌خوای عدد مک خودت رو جایگزین کنی، از `outputs/ch04.json` یه کپی بگیر و بعد این دستور رو بزن.

<p dir="ltr"><code>uv run python -m llmeng.results ch04_roofline</code></p>

## ارزیابی فصل ۲۴

برای دیدن نمرهٔ مدل‌های کتاب، توی پوشهٔ <code dir="ltr">engineering/code</code> این دستور رو بزن.

<p dir="ltr"><code>uv run python ch24_evaluation_release.py</code></p>

جلوی <code dir="ltr">new-0</code> دقت ۹۱٫۱ درصد رو می‌بینی. برنامه جواب‌ها رو از [فایل فصل ۲۴](outputs/ch24.json) می‌خونه. اجرای عادی دو برنامهٔ آموزش جواب‌های توی فایل رو عوض نمی‌کنه.

**می‌خوای نمرهٔ مدل‌های خودت رو ببینی؟** [فایل ZIP همین نسخه](#کد-همین-نسخه-رو-از-کجا-بگیرم) رو توی یه پوشهٔ خالی دیگه باز کن تا جواب‌ها و وزن‌های قبلیت سر جاشون بمونن. توی نسخهٔ تازه برو به <code dir="ltr">engineering/code</code>. اگه می‌خوای از همون مدل پایه شروع کنی، پوشهٔ <code dir="ltr">.cache</code> رو از نسخهٔ قبلی اینجا کپی کن.

دو دستور اول مدل‌ها رو روی دستگاهت فاین‌تیون می‌کنن و جواب‌های هر آزمایش رو توی <code dir="ltr">outputs/ch24.json</code> جایگزین می‌کنن. دستورها رو به‌ترتیب بزن. اگه یکی خطا داد، ادامه نده تا جواب‌های قبلی با جواب‌های تازه قاطی نشن.

```bash
uv run python -m llmeng.results ch24_models
uv run python -m llmeng.results ch24_memorized
uv run python ch24_evaluation_release.py
```

اگه موقع ثبت پیام <code dir="ltr">It no longer appears</code> دیدی، یعنی یکی از عددهای کتاب توی خروجی تازه نیست. دستور آخر نمرهٔ مدل‌های خودت رو توی ترمینال نشون می‌ده و گزارش قبلی توی فایل رو عوض نمی‌کنه.

## اگه به مشکل خوردی

- اگه حدس‌های نخودی فرق داشت، ممکنه به خاطر آموزش دوباره باشه. زمان‌های کتاب رو هم روی یه مک با تراشهٔ M4 Pro و ۴۸ گیگابایت حافظه اندازه گرفتیم. روی دستگاه تو ممکنه زمان اجرا فرق کنه.
- روی ویندوز اگه خروجی فارسی رو توی فایل می‌ریزی، بین `python` و اسم فایل، <code dir="ltr">-X&nbsp;utf8</code> بذار.
- اگه توی فصل ۱۴ خطای <code dir="ltr">Unable to find address</code> دیدی، روی مک این دستور رو امتحان کن. روی لینوکس به‌جای `lo0` بنویس `lo`.

<p dir="ltr"><code>GLOO_SOCKET_IFNAME=lo0 uv run python ch14_hang.py</code></p>

## تست‌ها

<p dir="ltr"><code>uv run pytest</code><br>
<code>uv run ruff check .</code><br>
<code>uv run ruff format --check .</code></p>

## مجوز

کدها مجوز [MIT](LICENSE) دارن. متن‌های پوشهٔ <code dir="ltr">data/</code> هم مثل خود کتاب مجوز [CC BY-SA 4.0](../../LICENSE) دارن.

</div>
