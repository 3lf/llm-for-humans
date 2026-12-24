<div dir="rtl">

[فهرست](../README.md) · [قراردادهای کتاب](notation.md) · [فصل ۲۲: انتخاب سخت‌افزار](../chapters/22-hardware.md)

# مشخصات سخت‌افزار

همه عددهای این صفحه رو ۲۳ دسامبر ۲۰۲۶ خوندیم: مشخصات فنی رو از صفحه خود سازنده، و قیمت‌ها رو از صفحه‌ای که کنارشون لینک شده؛ یعنی فروشنده، سایت خبری یا سایت مقایسه قیمت. مشخصات فنی دیر عوض می‌شن و قیمت‌ها زود؛ قبل از خرید، لینک رو باز کن و همون دو سه عددی رو که توی حسابت نشسته دوباره بخون.

## اول بفهم «FP16» روی برگه یعنی کدوم عدد

یه کارت برای همون ضرب ۱۶ بیتی چهار عدد جدا داره. این چهار عدد مال یه دستگاهن و بزرگ‌ترینشون هشت برابر کوچیک‌ترینه:

| اوج محاسبه (TFLOP/s) | RTX 4090 | H100 SXM |
|---|---:|---:|
| واحد معمولی، BF16 (non-Tensor) | ۸۲٫۶ | حدود ۱۲۰ |
| **واحد Tensor، BF16، چگال** | **۱۶۵٫۲** | **۹۸۹** |
| واحد Tensor، BF16، تنک (Sparsity) | ۳۳۰٫۴ | ۱٬۹۷۹ |
| واحد Tensor، FP16 با جمع FP16، تنک | ۶۶۰٫۶ | چاپ نشده |

منبع ستون اول [سند معماری Ada](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf) و منبع ستون دوم [صفحه H100](https://www.nvidia.com/en-us/data-center/h100/) و [معرفی معماری Hopper](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) است.

- **واحد معمولی یا Tensor؟** ضرب ماتریس روی واحدهای Tensor اجرا می‌شه، پس عدد اول برای مدل زبانی به کار نمیاد.
- **چگال یا تنک؟** عدد تنک فرض می‌کنه نصف وزن‌ها با یه الگوی منظم صفرن. وزن‌های یه مدل معمولی این‌طور نیستن، پس عدد تنک رو نصف کن.
- **جمع با چه دقتی؟** حاصل‌ضرب‌ها رو می‌شه با FP16 یا FP32 جمع زد. برای BF16 سازنده فقط حالت دوم رو چاپ کرده.

این کتاب همه‌جا سطر دوم رو می‌ذاره.

## کارت‌هایی که حافظه خودشون رو دارن

| دستگاه و منبع | ظرفیت (GB) | پهنای باند (GB/s) | اوج BF16 چگال (TFLOP/s) |
|---|---:|---:|---:|
| [RTX 4090](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf) | ۲۴ | ۱٬۰۰۸ | ۱۶۵ |
| [RTX 5090](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) | ۳۲ | ۱٬۷۹۲ | ۲۱۰ |
| [H100 SXM](https://www.nvidia.com/en-us/data-center/h100/) | ۸۰ | ۳٬۳۵۰ | ۹۸۹ |
| [H200 SXM](https://www.nvidia.com/en-us/data-center/h200/) | ۱۴۱ | ۴٬۸۰۰ | ۹۸۹ |
| [B200 SXM](https://www.nvidia.com/en-us/data-center/dgx-b200/) | ۱۸۰ | ۸٬۰۰۰ | ۲٬۲۵۰ |
| [MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) | ۲۸۸ | ۸٬۰۰۰ | ۲٬۵۰۰ |
| [Rubin](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | ۲۸۸ | ۱۹٬۲۰۰ | ۴٬۰۰۰ |

عدد Rubin رو با احتیاط بردار: سازنده پهنای باندش رو توی سپتامبر ۲۰۲۶ بی‌سروصدا از ۲۲ به ۱۹٫۲ ترابایت در ثانیه [عوض کرده](https://wccftech.com/nvidia-quietly-lowers-vera-rubin-hbm4-bandwidth-by-up-to-26-nvlink-speeds-also-reduced/).

سه سطر از این جدول رو خودمون از یه عدد دیگه درآوردیم. صفحه H200 فقط عدد تنک رو چاپ کرده و ما نصفش کردیم. ظرفیت و پهنای باند B200 یک‌هشتم سرور DGX است و محاسبه‌ش از [صفحه HGX](https://www.nvidia.com/en-us/data-center/hgx/) میاد: ۳۶ پتافلاپ تنک برای هشت کارت.

سازنده‌ها ظرفیت رو با GB می‌نویسن. برای کارت‌های GDDR و برای H100 ما همون عدد رو GiB حساب کردیم. برای بقیه هم توی حساب‌ها همین کار رو می‌کنیم، ولی `nvidia-smi` روی دستگاه خودت حرف آخر رو می‌زنه.

## دستگاه‌هایی با حافظه یکپارچه

| دستگاه و منبع | ظرفیت (GB) | پهنای باند (GB/s) | محاسبه |
|---|---:|---:|---|
| [DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) | ۱۲۸ | ۲۷۳ | تا یک پتافلاپ FP4 تنک |
| [M4 Pro](https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/) | تا ۶۴ | ۲۷۳ | چاپ نشده |
| [M4 Max](https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/) | تا ۱۲۸ | ۵۴۶ | چاپ نشده |
| [M5 Max](https://www.apple.com/mac-studio/specs/) | تا ۱۲۸ | ۶۱۴ | چاپ نشده |
| [M5 Ultra](https://www.apple.com/mac-studio/specs/) | تا ۵۱۲ | ۱٬۲۰۰ | چاپ نشده |

عدد M5 Max مال نسخه ۴۰ هسته‌ای GPU است؛ نسخه ارزون‌ترش ۴۶۰ گیگابایت در ثانیه می‌ده. برای M4 Max هم همین‌طوره: نسخه ۳۲ هسته‌ای به [۴۱۰](https://support.apple.com/en-us/121553) می‌رسه. قبل از خرید Mac تعداد هسته GPU رو نگاه کن، چون پهنای باند پشت همون عدد قایم شده.

از یک پتافلاپ DGX Spark برای BF16 حدود ۱۲۵ ترافلاپ می‌مونه: یه بار تقسیم بر دو به‌خاطر تنک، و دو بار نصف‌کردن برای رسیدن از FP4 به FP16. این عدد تخمین ماست و سازنده چاپش نکرده.

## لینک‌ها، در یک جهت

سازنده‌ها معمولاً جمع رفت و برگشت رو می‌نویسن. وقتی داری یه فایل رو از یه طرف به طرف دیگه می‌بری، نصفش به دردت می‌خوره:

| لینک | چیزی که چاپ شده (GB/s) | در یک جهت (GB/s) |
|---|---:|---:|
| [PCIe 4 x16](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) | ۶۴ | ۳۲ |
| [PCIe 5 x16](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) | ۱۲۸ | ۶۴ |
| [NVLink 4](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)، برای H100 | ۹۰۰ | ۴۵۰ |
| [NVLink 5](https://www.nvidia.com/en-us/data-center/hgx/)، برای B200 | ۱٬۸۰۰ | ۹۰۰ |

کارت شبکه سرور H100 [تا ۴۰۰ گیگابیت در ثانیه](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) می‌ره، یعنی ۵۰ گیگابایت. یه دیسک NVMe خوب مثل [سری 990](https://download.semiconductor.samsung.com/resources/data-sheet/Samsung_NVMe_SSD_990_PRO_Datasheet_Rev.1.0_10129514072296.pdf) سامسونگ حدود ۷٫۴۵ گیگابایت در ثانیه می‌خونه.

## برق

| دستگاه | توان | یعنی چی |
|---|---:|---|
| RTX 4090 | ۴۵۰ W | سقف کارت |
| RTX 5090 | ۵۷۵ W | سقف کارت |
| H100 SXM و H200 SXM | ۷۰۰ W | سقف کارت |
| MI355X | ۱٬۴۰۰ W | سقف کارت |
| DGX Spark | ۲۴۰ W | آداپتور کل دستگاه |
| [سرور DGX H100](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) | ۱۰٫۲ kW | سقف کل سرور با هشت کارت |

سطر آخر رو با سطر سوم مقایسه کن. هشت کارت ۵٫۶ کیلووات می‌خوان و سرور ۱۰٫۲ کیلووات می‌گیره؛ CPU، شبکه و فن‌ها بقیه‌ش هستن.

## قیمت‌ها

این جدول زودتر از همه کهنه می‌شه. قیمت اجاره از [Runpod](https://www.runpod.io/pricing) اومده، برای یک کارت و بدون قرارداد:

| کارت | اجاره هر ساعت (دلار) |
|---|---:|
| RTX 4090 | ۰٫۸۹ |
| RTX 5090 | ۱٫۳۹ |
| H100 PCIe | ۲٫۸۹ |
| H100 SXM | ۴٫۳۹ |
| H200 | ۵٫۲۹ |
| B200 | ۸٫۹۹ |

همون H100 SXM توی [Lambda](https://lambda.com/pricing) ساعتی ۴٫۸۹ دلاره و توی خوشه‌های ۱۶ کارتی همون‌جا به ۶٫۱۶ می‌رسه.

| خرید | قیمت (دلار) | تاریخ |
|---|---:|---|
| [RTX 5090 نو](https://originalpricing.com/gpu-prices/)، ارزون‌ترین توی آمازون | ۷٬۲۸۹ | ۱۵ دسامبر ۲۰۲۶ |
| [DGX Spark با ۱۲۸ گیگابایت](https://www.servethehome.com/nvidia-dgx-spark-64gb-launched-and-big-128gb-gb10-price-increases/) | حدود ۶٬۹۵۰ | اکتبر ۲۰۲۶ |
| [Mac Studio با M5 Max](https://www.apple.com/newsroom/2026/08/apple-introduces-new-mac-studio-with-m5-max-and-m5-ultra/)، مدل پایه | ۲٬۴۹۹ | اوت ۲۰۲۶ |
| [Mac Studio با M5 Ultra](https://www.apple.com/newsroom/2026/08/apple-introduces-new-mac-studio-with-m5-max-and-m5-ultra/)، مدل پایه | ۵٬۴۹۹ | اوت ۲۰۲۶ |
| [سرور نو با هشت H100](https://www.together.ai/blog/nvidia-h100-price) | حدود ۲۸۵٬۰۰۰ | اکتبر ۲۰۲۶ |
| [همون سرور، دست دوم](https://www.amcompute.com/gpu-server-values/h100) | حدود ۱۹۵٬۰۰۰ | اوت ۲۰۲۶ |

مدل پایه Mac Studio با M5 Max فقط ۳۶ گیگابایت حافظه داره. نسخه ۱۲۸ گیگابایتی گرون‌تره و قیمتش رو باید از فروشگاه بخونی. NVIDIA هم برای سرور قیمت رسمی چاپ نمی‌کنه و این دو سطر برآورد فروشنده‌هاست.

هزینه API برای یه مدل هشت میلیاردی، از [صفحه Llama 3.1 8B توی OpenRouter](https://openrouter.ai/meta-llama/llama-3.1-8b-instruct)، دلار برای یک میلیون توکن:

| سرویس‌دهنده | ورودی | خروجی |
|---|---:|---:|
| DeepInfra | ۰٫۰۲ | ۰٫۰۴ |
| Groq | ۰٫۰۵ | ۰٫۰۸ |
| Amazon Bedrock | ۰٫۲۲ | ۰٫۲۲ |

</div>
