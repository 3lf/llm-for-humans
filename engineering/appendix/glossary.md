<div dir="rtl">

[فهرست](../README.md)

# واژه‌نامه

به ترتیب الفبای انگلیسی. ستون دوم همون شکلیه که توی متن کتاب می‌بینی و ستون آخر جاییه که اصطلاح کامل توضیح داده شده.

| English | توی کتاب | یعنی | کجا |
|---|---|---|---|
| Acceptance rate | نرخ پذیرش | احتمال اینکه یه حدس قبول بشه؛ برابر با سهم مشترک دو توزیع | [فصل ۲۱](../chapters/21-speculative-decoding.md) |
| Activation | Activation | مقدارهای میانی که موقع رفت ذخیره می‌شن تا توی برگشت به کار بیان | [فصل ۲](../chapters/02-how-models-learn.md) |
| Activation checkpointing | بازمحاسبه (Activation Checkpointing) | مقدارهای میانی رو دور می‌ریزی و موقع پس‌انتشار دوباره می‌سازی | [فصل ۱۴](../chapters/14-distributed-training.md) |
| Active parameters | پارامتر فعال | وزن‌هایی که هر توکن واقعاً توشون ضرب می‌شه؛ محاسبه با همین عدد بالا و پایین می‌ره | [فصل ۱۰](../chapters/10-mixture-of-experts.md) |
| AdamW | AdamW | بهینه‌سازی که قدم هر وزن رو با اندازه گرادیان خودش تنظیم می‌کنه | [فصل ۲](../chapters/02-how-models-learn.md) |
| Adapter | آداپتر | پارامترهای کوچیک و جداگانه‌ای که رفتار مدل پایه رو عوض می‌کنن | [فصل ۱۵](../chapters/15-sft-lora.md) |
| All-gather | All-Gather | نیمه دوم All-Reduce: تکه‌های آماده دور حلقه می‌چرخن تا دست همه برسن | [فصل ۱۴](../chapters/14-distributed-training.md) |
| All-reduce | All-Reduce | آخرش جمع همه بردارها دست هر دستگاه هست | [فصل ۱۴](../chapters/14-distributed-training.md) |
| Arithmetic intensity | شدت محاسباتی | تعداد عملیاتی که از هر بایت خونده‌شده درمیاد | [فصل ۴](../chapters/04-roofline.md) |
| Attention | Attention | تنها بخش بلوک که توکن‌ها توش به هم نگاه می‌کنن | [فصل ۱](../chapters/01-text-to-logits.md) |
| Attention entropy collapse | فروپاشی آنتروپی Attention | با نرخ زیاد امتیازها بزرگ می‌شن، هر Query روی یه Key قفل می‌کنه و وزن‌های Query و Key دیگه گرادیانی نمی‌گیرن | [فصل ۱۳](../chapters/13-pretraining-recipe.md) |
| Attention head | سر (Head) | یه تکه از پهنای Attention که سهم‌های خودش رو جدا حساب می‌کنه | [فصل ۷](../chapters/07-transformer-block.md) |
| Attention sink | چاهک توجه | چند توکن اول متن که سرهای بیکار توجه اضافه‌شون رو اونجا می‌ریزن؛ موقع هرس KV دورشون نریز | [فصل ۹](../chapters/09-position-long-context.md) |
| AWQ | AWQ | ستون‌هایی که ورودی بزرگ دارن رو قبل از گردکردن بزرگ می‌کنه تا خطای نسبیشون کم بشه | [فصل ۱۹](../chapters/19-quantization.md) |
| Backpropagation | پس‌انتشار | رسوندن پیام خطا از آخرین لایه به اولین، تا گرادیان همه وزن‌ها دربیاد | [فصل ۲](../chapters/02-how-models-learn.md) |
| Bandwidth | پهنای باند | چند بایت در ثانیه جابه‌جا می‌شه؛ جواب «چقدر سریع» | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| <span dir="ltr">Baseline, advantage</span> | خط مبنا، مزیت | مزیت یعنی نمره منهای نمره مورد انتظار؛ میانگین گرادیان رو عوض نمی‌کنه و نویزش رو کم می‌کنه | [فصل ۱۷](../chapters/17-rl-reasoning.md) |
| Benchmark card | کارت بنچمارک | مشخصات کامل یه عدد سرعت: مدل، دستگاه، بار، حجم آزمایش، صدک‌ها و تاریخ | [فصل ۲۳](../chapters/23-benchmarking.md) |
| Best-of-n | روش Best-of-n | چند جواب بنویس و پرنمره‌ترین رو بفرست؛ بهینه‌سازی بدون گرادیان | [فصل ۱۶](../chapters/16-preferences.md) |
| <span dir="ltr">BF16 (bfloat16)</span> | BF16 | فرمت ۱۶ بیتی با برد FP32 و فقط هفت بیت کسر | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| Bias-based balancing | روش بایاس | توازن بدون گرادیان: یه عدد برای هر متخصص که فقط موقع انتخاب به امتیازش اضافه می‌شه | [فصل ۱۰](../chapters/10-mixture-of-experts.md) |
| Block drafter | پیش‌نویس بلوکی | همه حدس‌های یک دور رو با یک گذر می‌سازه، مثل DFlash | [فصل ۲۱](../chapters/21-speculative-decoding.md) |
| Bootstrap | Bootstrap | بازه اطمینان از راه نمونه‌گیری دوباره، با جایگذاری، از داده خودت | [فصل ۲۳](../chapters/23-benchmarking.md) |
| <span dir="ltr">BPE (byte pair encoding)</span> | BPE | ساختن واژگان با چسبوندن پرتکرارترین دو همسایه به هم، بارها پشت سر هم | [فصل ۱](../chapters/01-text-to-logits.md) |
| Bradley-Terry model | مدل Bradley-Terry | احتمال برد یه جواب، سیگموید اختلاف دو نمره‌ست | [فصل ۱۶](../chapters/16-preferences.md) |
| Break-even point | نقطه برابری | تعداد ساعت کار در روز که با اون، خرج خرید و اجاره یکی می‌شه | [فصل ۲۲](../chapters/22-hardware.md) |
| Cache hit rate | نرخ برخورد | سهم توکن‌های ورودی که KV آماده‌شون از Prefix Cache اومده | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Calibration | کالیبراسیون | راستگویی مدل درباره اطمینانش: وقتی می‌گه ۹۰ درصد مطمئنه، ۹۰ درصد وقت‌ها درست می‌گه | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| <span dir="ltr">Calibration set (quantization)</span> | داده تنظیم مقیاس | چند صد نمونه واقعی که GPTQ و AWQ از روش ورودی هر لایه رو می‌شناسن | [فصل ۱۹](../chapters/19-quantization.md) |
| Canary release | انتشار Canary | نسخه تازه اول به سهم کوچیکی از ترافیک داده می‌شه، کنار نسخه قدیم | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| Capacity | ظرفیت | چند بایت توی حافظه جا می‌گیره؛ جواب «جا می‌شه یا نه» | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| Catastrophic forgetting | فراموشی | مدل کارهای قبلیش رو خراب می‌کنه، چون فقط کار تازه رو آموزش دیده | [فصل ۱۵](../chapters/15-sft-lora.md) |
| Causal mask | ماسک علّی | قاعده‌ای که سهم توکن‌های آینده رو دقیقاً صفر می‌کنه | [فصل ۷](../chapters/07-transformer-block.md) |
| Chat template | قالب گفت‌وگو | قراردادی که پیام‌ها رو با توکن‌های خاص به یه رشته تبدیل می‌کنه | [فصل ۱۵](../chapters/15-sft-lora.md) |
| Chunked prefill | خردکردن ورودی (Chunked Prefill) | خوندن یه ورودی بلند توی چند گام، تا جواب بقیه گیر نکنه | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Closed loop | بار بسته (Closed Loop) | هر کاربر تا جوابش کامل نشه درخواست بعدی رو نمی‌فرسته | [فصل ۲۳](../chapters/23-benchmarking.md) |
| <span dir="ltr">Compute-optimal (Chinchilla-optimal)</span> | نقطه Chinchilla | اندازه مدل و تعداد توکنی که با یه بودجه آموزش ثابت کمترین Loss رو می‌دن؛ حدود ۲۰ توکن برای هر پارامتر | [فصل ۶](../chapters/06-scaling-laws.md) |
| Constrained decoding | تولید مقید (Constrained Decoding) | ممنوع‌کردن توکن‌هایی که قالب خواسته‌شده رو می‌شکنن | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Contamination | آلودگی | وقتی سوال‌های بنچمارک توی داده آموزش مدل بوده و نمره رو الکی بالا برده | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| Continuous batching | دسته پیوسته (Continuous Batching) | جای خالی دسته همون گام بعد با درخواست تازه پر می‌شه و کسی منتظر پایان بقیه جواب‌ها نمی‌مونه | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Coordinated omission | Coordinated Omission | مولد بار موقع گیرکردن سرور درخواست نمی‌فرسته و بدترین تاخیرها ثبت نمی‌شن | [فصل ۲۳](../chapters/23-benchmarking.md) |
| <span dir="ltr">CPT (continued pre-training)</span> | ادامه پیش‌آموزش (CPT) | آموزش مدل آماده با متن خام زیاد، برای زبان یا حوزه تازه | [فصل ۱۵](../chapters/15-sft-lora.md) |
| Cross-entropy | Cross-Entropy | میانگین منفی لگاریتم احتمالی که مدل به توکن درست داده | [فصل ۲](../chapters/02-how-models-learn.md) |
| CUDA Graph | CUDA Graph | دنباله ضبط‌شده کرنل‌های یک گام که با یک فرمان اجرا می‌شه | [فصل ۲۰](../chapters/20-serving-engine.md) |
| <span dir="ltr">CUDA, ROCm, Metal</span> | CUDA، ROCm، Metal | زبان نوشتن کرنل برای NVIDIA، AMD و اپل | [فصل ۲۲](../chapters/22-hardware.md) |
| Data leakage | نشت | وقتی اطلاعات آزمون به داده آموزش می‌رسه و نمره الکی بالا می‌ره | [فصل ۱۲](../chapters/12-data.md) |
| <span dir="ltr">Data parallelism (DDP)</span> | موازی‌سازی داده (DDP) | هر GPU مدل کامل رو داره و بخشی از دسته رو حساب می‌کنه | [فصل ۱۴](../chapters/14-distributed-training.md) |
| Decode | Decode | ساختن جواب، هر گام یک توکن | [فصل ۵](../chapters/05-request-lifecycle.md) |
| Delta rule | قاعده دلتا | قبل از نوشتن مقدار تازه، جواب قبلی همون Key از حالت پاک می‌شه | [فصل ۱۱](../chapters/11-beyond-autoregressive.md) |
| Denoising step | گذر پاک‌سازی | یک بار اجرای مدل دیفیوژنی روی کل بلوک که چند توکن رو قطعی می‌کنه | [فصل ۱۱](../chapters/11-beyond-autoregressive.md) |
| Diffusion language model | مدل زبانی دیفیوژنی | مدلی که بلوک پوشیده رو توی چند گذر و به هر ترتیبی پر می‌کنه | [فصل ۱۱](../chapters/11-beyond-autoregressive.md) |
| Document mask | ماسک سند | هر توکن فقط توکن‌های قبلی سند خودش رو می‌بینه | [فصل ۱۳](../chapters/13-pretraining-recipe.md) |
| Dot product | ضرب داخلی | ضرب خونه‌به‌خونه دو بردار و جمع حاصل‌ها؛ هرچی دو بردار هم‌جهت‌تر باشن بزرگ‌تره | [فصل ۱](../chapters/01-text-to-logits.md) |
| DPO | روش DPO | آموزش مستقیم از جفت‌ها با یه Loss که فقط حاشیه دو جواب نسبت به مدل مرجع رو می‌بینه | [فصل ۱۶](../chapters/16-preferences.md) |
| Draft model | مدل پیش‌نویس | مدل یا روش ارزونی که توکن‌های بعدی رو حدس می‌زنه | [فصل ۲۱](../chapters/21-speculative-decoding.md) |
| EAGLE | EAGLE | شاخه کوچیکی که از حالت پنهان مدل اصلی توکن‌های بعدی رو حدس می‌زنه | [فصل ۲۱](../chapters/21-speculative-decoding.md) |
| <span dir="ltr">ECE (Expected Calibration Error)</span> | خطای کالیبراسیون (ECE) | میانگین فاصله اطمینان مدل با دقت واقعیش | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| Effective context | کانتکست موثر | بلندترین طولی که مدل توش هنوز دست‌کم سهم مشخصی از نمره متن کوتاهش رو می‌گیره؛ مثلاً ۸۵ درصد | [فصل ۹](../chapters/09-position-long-context.md) |
| Embedding | امبدینگ | ردیفی از یه جدول که می‌شه بردار اون توکن | [فصل ۱](../chapters/01-text-to-logits.md) |
| Entropy | آنتروپی | عدم‌قطعیت خود زبان؛ کفی که Loss ازش پایین‌تر نمی‌ره | [فصل ۲](../chapters/02-how-models-learn.md) |
| Expert | متخصص | یکی از FFNهای کوچیک یه لایه MoE | [فصل ۱۰](../chapters/10-mixture-of-experts.md) |
| Expert capacity | ظرفیت متخصص | سقف توکنی که یک متخصص توی هر دسته قبول می‌کنه | [فصل ۱۰](../chapters/10-mixture-of-experts.md) |
| Expert coverage | سهم متخصص‌های خونده‌شده | بخشی از متخصص‌ها که دست‌کم یک توکن دسته انتخابشون کرده | [فصل ۱۰](../chapters/10-mixture-of-experts.md) |
| <span dir="ltr">FFN (feed-forward network)</span> | FFN | بخشی از بلوک که هر توکن رو تنها پردازش می‌کنه و بیشتر وزن‌ها داخلشن | [فصل ۷](../chapters/07-transformer-block.md) |
| FlashAttention | FlashAttention | حساب دقیق Attention با کاشی‌های کوچیک، بدون ذخیره ماتریس امتیاز | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Floating point | عدد اعشاری شناور | علامت، توان و کسر؛ توان برد رو می‌سازه و کسر دقت رو | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| Forward KL | KL مستقیم | وزنش احتمال معلمه؛ شاگرد همه جواب‌های محتمل معلم رو می‌پوشونه | [فصل ۱۸](../chapters/18-distillation.md) |
| <span dir="ltr">FP16 (half precision)</span> | FP16 | فرمت ۱۶ بیتی دقیق‌تر از BF16 که بعد از ۶۵٬۵۰۴ بی‌نهایت می‌شه | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| FP32 master weights | نسخه FP32 وزن‌ها | نسخه اصلی وزن‌ها و دو گشتاور Adam توی FP32 می‌مونن و ضرب‌ها با BF16 انجام می‌شن | [فصل ۱۳](../chapters/13-pretraining-recipe.md) |
| FSDP | FSDP | پیاده‌سازی ZeRO-3 توی PyTorch: هر لایه فقط موقع استفاده کامل می‌شه | [فصل ۱۴](../chapters/14-distributed-training.md) |
| GGUF | GGUF | فرمت فایل llama.cpp؛ روش گردکردن توی بقیه اسم فایله | [فصل ۱۹](../chapters/19-quantization.md) |
| GiB against GB | GiB و GB | به ترتیب دو به توان ۳۰ و ده به توان ۹ بایت؛ ۷ درصد فرق دارن | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| Goodput | Goodput | تعداد درخواستی که در ثانیه تموم می‌شه و همه شرط‌های قول تاخیر رو هم داره | [فصل ۲۳](../chapters/23-benchmarking.md) |
| GPTQ | GPTQ | ستون‌به‌ستون گرد می‌کنه و خطای هر ستون رو با ستون‌های بعدی جبران می‌کنه | [فصل ۱۹](../chapters/19-quantization.md) |
| Gradient | گرادیان | شیب Loss نسبت به هر وزن | [فصل ۲](../chapters/02-how-models-learn.md) |
| <span dir="ltr">Gradient accumulation, microbatch</span> | جمع گرادیان، ریزدسته | ساختن گرادیان یه دسته بزرگ از چند گذر کوچیک | [فصل ۲](../chapters/02-how-models-learn.md) |
| Gradient clipping | بریدن گرادیان | اگه اندازه کل گرادیان از سقف رد بشه، بردار رو کوچیک می‌کنی و جهتش همون می‌مونه | [فصل ۱۳](../chapters/13-pretraining-recipe.md) |
| Gradient norm | اندازه گرادیان | ریشه جمع مربع همه درایه‌های گرادیان؛ یک عدد برای کل مدل | [فصل ۲](../chapters/02-how-models-learn.md) |
| Greedy decoding | انتخاب حریصانه | هر بار محتمل‌ترین توکن رو برداشتن | [فصل ۱](../chapters/01-text-to-logits.md) |
| Group size | اندازه گروه وزن | تعداد وزن‌هایی که یه مقیاس مشترک دارن | [فصل ۱۹](../chapters/19-quantization.md) |
| Group split | تقسیم گروهی | همه نمونه‌های یک مشتری یا یک الگو فقط توی یک طرف می‌مونن | [فصل ۱۲](../chapters/12-data.md) |
| <span dir="ltr">Grouped-Query Attention (GQA)</span> | GQA | چند سر Query همسایه از یک سر KV می‌خونن؛ با ۸ سر به‌جای ۳۲، حافظه KV یک‌چهارم می‌شه | [فصل ۸](../chapters/08-attention-variants.md) |
| GRPO | روش GRPO | همون PPO بدون شبکه ارزش؛ خط مبنا میانگین نمره چند جواب به یک سواله | [فصل ۱۷](../chapters/17-rl-reasoning.md) |
| <span dir="ltr">Hard label, soft target</span> | برچسب سخت، هدف نرم | یک جواب درست تنها، در برابر توزیع کامل معلم روی همه گزینه‌ها | [فصل ۱۸](../chapters/18-distillation.md) |
| <span dir="ltr">HBM (high-bandwidth memory)</span> | HBM | حافظه سریع کنار تراشه GPU، روی همون بسته | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| Hot expert | متخصص داغ | متخصصی که توکن‌های بیشتری سراغش می‌رن و کارتش رو گلوگاه می‌کنه | [فصل ۲۲](../chapters/22-hardware.md) |
| Hybrid model | مدل ترکیبی | بیشتر لایه‌ها حالت ثابت دارن و هر چند لایه یک Attention کامل میاد | [فصل ۱۱](../chapters/11-beyond-autoregressive.md) |
| INT4 | INT4 | وزن چهاربیتی با یه مقیاس مشترک برای هر گروه | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| Irreducible loss | کف Loss | جمله ثابت قانون مقیاس: عدم‌قطعیت خود متن که هیچ مدل و داده‌ای کمش نمی‌کنه | [فصل ۶](../chapters/06-scaling-laws.md) |
| IsoFLOP profile | پروفایل هم‌هزینه (IsoFLOP) | آموزش چند اندازه مدل با یک بودجه؛ Loss اون‌ها یه دره می‌سازه که تهش اندازه بهینه‌ست | [فصل ۶](../chapters/06-scaling-laws.md) |
| <span dir="ltr">ITL (inter-token latency)</span> | فاصله بین دو توکن (ITL) | زمان یک گام Decode از نگاه کاربر | [فصل ۵](../chapters/05-request-lifecycle.md) |
| Jaccard similarity | شباهت Jaccard | سهم عضوهای مشترک دو مجموعه از کل عضوهاشون | [فصل ۱۲](../chapters/12-data.md) |
| <span dir="ltr">Kernel (GPU)</span> | کرنل | یه برنامه کوچیک که هزاران واحد GPU با هم اجراش می‌کنن | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| KL divergence | واگرایی KL | فاصله توزیع مدل از توزیع واقعی | [فصل ۲](../chapters/02-how-models-learn.md) |
| Knowledge distillation | تقطیر | آموزش یه مدل، معمولاً کوچیک‌تر، از روی خروجی یه مدل دیگه | [فصل ۱۸](../chapters/18-distillation.md) |
| KTO | روش KTO | یادگیری از برچسب خوب یا بد برای هر جواب، بدون نیاز به جفت | [فصل ۱۶](../chapters/16-preferences.md) |
| KV budget | بودجه KV | حافظه خالی تقسیم بر تعداد دنباله‌های هم‌زمان و طولشون؛ سقف بایتی که به هر توکن می‌رسه | [فصل ۸](../chapters/08-attention-variants.md) |
| KV cache | KV Cache | انبار Key و Value توکن‌های قبلی، تا دوباره حساب نشن | [فصل ۵](../chapters/05-request-lifecycle.md) |
| KV rollback | پس‌گرفتن KV | عقب‌کشیدن طول KV Cache وقتی حدس‌ها رد می‌شن | [فصل ۲۱](../chapters/21-speculative-decoding.md) |
| Label noise | خطای برچسب | برچسب‌های غلط داده؛ خطای تصادفی نمره آزمون رو پایین میاره، ولی راهنمای غلط پشت نمره خوب قایم می‌شه | [فصل ۱۲](../chapters/12-data.md) |
| Latency and throughput | تاخیر و توان عبوری | زمان یک کار، در برابر تعداد کار در ثانیه | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| Learning rate | نرخ یادگیری | ضریبی که اندازه هر قدم وزن‌ها رو تعیین می‌کنه | [فصل ۲](../chapters/02-how-models-learn.md) |
| Likelihood displacement | جابه‌جایی احتمال | توی DPO احتمال جواب بهتر هم کم می‌شه و سهمش به جمله‌هایی می‌رسه که توی هیچ جفتی نبودن | [فصل ۱۶](../chapters/16-preferences.md) |
| Linear attention | Attention خطی | همون Attention بدون Softmax، که کل گذشته رو توی یک ماتریس جمع می‌کنه | [فصل ۱۱](../chapters/11-beyond-autoregressive.md) |
| <span dir="ltr">Little's law</span> | قانون Little | تعداد درخواست داخل سیستم برابره با نرخ رسیدن ضربدر زمان موندن | [فصل ۵](../chapters/05-request-lifecycle.md) |
| <span dir="ltr">llama.cpp</span> | llama.cpp | موتور اجرای فایل‌های GGUF روی Mac، CPU و یک کارت | [فصل ۲۲](../chapters/22-hardware.md) |
| LLM judge | مدل داور | مدلی که جواب مدل دیگه رو نمره می‌ده و خودش هم خطای قابل اندازه‌گیری داره | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| Load balancing loss | جریمه توازن | جمله اضافه‌ای توی Loss که نمی‌ذاره همه توکن‌ها پیش یک متخصص برن | [فصل ۱۰](../chapters/10-mixture-of-experts.md) |
| Load generator | مولد بار | برنامه‌ای که به‌جای کاربرها درخواست می‌فرسته و تاخیر رو می‌سنجه | [فصل ۲۳](../chapters/23-benchmarking.md) |
| Logit | لاجیت | نمره خام هر توکن واژگان، قبل از Softmax | [فصل ۱](../chapters/01-text-to-logits.md) |
| LoRA | LoRA | آموزش دو ماتریس باریک کنار هر ماتریس ثابت، به‌جای خود اون ماتریس | [فصل ۱۵](../chapters/15-sft-lora.md) |
| Loss | Loss | عددی که می‌گه حدس مدل چقدر بد بوده | [فصل ۲](../chapters/02-how-models-learn.md) |
| Loss mask | ماسک Loss | توکن‌های سوال توی Loss حساب نمی‌شن؛ مدل می‌بیندشون ولی براشون نمره نمی‌گیره | [فصل ۱۵](../chapters/15-sft-lora.md) |
| Loss scaling | Loss Scaling | ضرب Loss در یه عدد بزرگ تا گرادیان توی FP16 صفر نشه | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| Loss spike | جهش Loss | یه گام با گرادیان چند ده برابر معمول؛ روی نمودار Loss تقریباً گم می‌شه و فقط ستون اندازه گرادیان لوش می‌ده | [فصل ۱۳](../chapters/13-pretraining-recipe.md) |
| <span dir="ltr">LSH (locality-sensitive hashing)</span> | LSH | امضاهای شبیه رو توی یه سطل می‌ریزه تا فقط همون‌ها با هم مقایسه بشن | [فصل ۱۲](../chapters/12-data.md) |
| Macro F1 | Macro F1 | میانگین ساده F1 همه موضوع‌ها، تا موضوع کمیاب هم به‌اندازه بقیه حساب بشه | [فصل ۱۵](../chapters/15-sft-lora.md) |
| Mamba | Mamba | مدل SSM که خودش از روی هر توکن تصمیم می‌گیره چی رو بنویسه و چی رو فراموش کنه | [فصل ۱۱](../chapters/11-beyond-autoregressive.md) |
| McNemar test | آزمون McNemar | فقط نمونه‌هایی رو می‌شمره که دو مدل سرشون اختلاف دارن و با سکه سالم مقایسه می‌کنه | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| Memory wall | دیوار حافظه | پهنای باند حافظه از محاسبه جا مونده و هر سال عقب‌تر می‌افته | [فصل ۴](../chapters/04-roofline.md) |
| <span dir="ltr">MFU (Model FLOPs Utilization)</span> | MFU | سهمی از محاسبه دستگاه که واقعاً خرج مدل شده | [فصل ۴](../chapters/04-roofline.md) |
| Min-p | min-p | حذف توکن‌هایی که احتمالشون از یه کسر ثابت احتمال بهترین توکن کمتره | [فصل ۱](../chapters/01-text-to-logits.md) |
| MinHash | MinHash | امضای کوتاهی از متن که احتمال برابری هر عددش با شباهت Jaccard یکیه | [فصل ۱۲](../chapters/12-data.md) |
| Mixed precision | دقت مخلوط | ضرب با BF16 و جمع‌زدن قدم‌ها روی نسخه FP32 وزن | [فصل ۳](../chapters/03-numbers-and-memory.md) |
| <span dir="ltr">Mixture of experts (MoE)</span> | MoE | به‌جای یه FFN بزرگ، چند FFN کوچیک که هر توکن فقط از چند تاشون رد می‌شه | [فصل ۱۰](../chapters/10-mixture-of-experts.md) |
| MLX | MLX | فریم‌ورک اپل با آرایه‌هایی که CPU و GPU بدون کپی ازشون استفاده می‌کنن | [فصل ۲۲](../chapters/22-hardware.md) |
| Model collapse | فروپاشی مدل | گم‌شدن چیزهای کمیاب، وقتی هر نسل فقط با خروجی نسل قبل آموزش می‌بینه | [فصل ۱۲](../chapters/12-data.md) |
| <span dir="ltr">Multi-Head Attention (MHA)</span> | MHA | هر سر Query سر Key و Value خودش رو داره؛ دقیق‌ترین طرح و گرون‌ترین از نظر حافظه KV | [فصل ۸](../chapters/08-attention-variants.md) |
| <span dir="ltr">Multi-head Latent Attention (MLA)</span> | MLA | به‌جای Key و Value یه بردار فشرده توی کش می‌مونه؛ DeepSeek-V3 برای هر توکن و هر لایه ۵۷۶ عدد نگه می‌داره | [فصل ۸](../chapters/08-attention-variants.md) |
| <span dir="ltr">Multi-Query Attention (MQA)</span> | MQA | حالت افراطی GQA که همه سرهای Query فقط از یک سر KV می‌خونن | [فصل ۸](../chapters/08-attention-variants.md) |
| <span dir="ltr">Multi-token prediction (MTP)</span> | پیش‌بینی چندتوکنی (MTP) | تکلیف اضافه موقع آموزش: مدل از یک حالت پنهان، چند توکن جلوتر رو هم حدس می‌زنه | [فصل ۱۱](../chapters/11-beyond-autoregressive.md) |
| Muon | Muon | بهینه‌سازی که قدم هر ماتریس بلوک رو توی همه جهت‌ها هم‌طول می‌کنه | [فصل ۱۳](../chapters/13-pretraining-recipe.md) |
| <span dir="ltr">muP (maximal update parametrization)</span> | muP | نرخ و مقداردهی اولیه هر لایه متناسب با پهنا تنظیم می‌شه تا نرخ خوب مدل باریک روی مدل پهن هم خوب بمونه | [فصل ۱۳](../chapters/13-pretraining-recipe.md) |
| <span dir="ltr">MXFP4, NVFP4</span> | MXFP4، NVFP4 | فرمت‌های چهاربیتی اعشاری با مقیاس مشترک برای ۳۲ یا ۱۶ عدد | [فصل ۱۹](../chapters/19-quantization.md) |
| <span dir="ltr">N-gram draft (prompt lookup)</span> | پیش‌نویس کپی (n-gram) | چند توکن آخر رو توی متن قبلی پیدا می‌کنه و ادامه‌شون رو کپی می‌کنه؛ مدل و وزن لازم نداره | [فصل ۲۱](../chapters/21-speculative-decoding.md) |
| Needle test | آزمون سوزن در کاه | یه واقعیت رو توی متن بلند قایم می‌کنی و سراغش رو می‌گیری؛ عمق و طول رو جدا عوض می‌کنی | [فصل ۹](../chapters/09-position-long-context.md) |
| NTK-aware scaling | روش NTK | بزرگ‌کردن پایه RoPE، طوری که تندترین جفت دست نخوره و کندترین به اندازه کل ضریب کند بشه | [فصل ۹](../chapters/09-position-long-context.md) |
| Offload | Offload | گذاشتن قسمتی از وزن‌ها توی حافظه CPU وقتی کارت جا نداره | [فصل ۲۲](../chapters/22-hardware.md) |
| On-policy distillation | تقطیر روی متن خود شاگرد | شاگرد متن رو می‌نویسه و معلم برای هر توکنش احتمال‌های خودش رو می‌گه | [فصل ۱۸](../chapters/18-distillation.md) |
| Open loop | بار باز (Open Loop) | درخواست‌ها طبق برنامه زمانی می‌رن و منتظر جواب قبلی نمی‌مونن | [فصل ۲۳](../chapters/23-benchmarking.md) |
| Outlier | عدد پرت | عددی خیلی بزرگ‌تر از همسایه‌هاش که پله‌های گروه رو درشت می‌کنه | [فصل ۱۹](../chapters/19-quantization.md) |
| Over-training | آموزش بیش از نقطه Chinchilla | مدل کوچیک‌تر رو با توکن خیلی بیشتر آموزش می‌دی تا سروش ارزون‌تر بشه؛ مثل 8B روی ۱۵ تریلیون توکن | [فصل ۶](../chapters/06-scaling-laws.md) |
| Overfitting | بیش‌برازش | حفظ‌کردن متن آموزش، وقتی نتیجه روی متن تازه بدتر می‌شه | [فصل ۲](../chapters/02-how-models-learn.md) |
| <span dir="ltr">Paged KV cache (PagedAttention)</span> | صفحه‌بندی KV | حافظه KV به صفحه‌های کوچیک تقسیم می‌شه و هر درخواست فقط وقتی لازم داره صفحه تازه می‌گیره | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Paired test | آزمون جفتی | مقایسه دو مدل روی همون نمونه‌ها، تا سختی مشترک نمونه‌ها از اختلاف حذف بشه | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| Pareto frontier | مرز Pareto | گزینه‌هایی که هیچ گزینه دیگه‌ای روی همه محورها به پاشون نمی‌رسه | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| <span dir="ltr">Percentile (p50, p95, p99)</span> | صدک | عددی که مثلاً ۹۵ درصد درخواست‌ها زیرش تموم شدن | [فصل ۵](../chapters/05-request-lifecycle.md) |
| Perplexity | Perplexity | مدل به‌طور میانگین بین چند گزینه هم‌شانس مردده | [فصل ۲](../chapters/02-how-models-learn.md) |
| Pipeline parallelism | خط لوله (Pipeline) | لایه‌ها پشت سر هم بین GPUها تقسیم می‌شن | [فصل ۱۴](../chapters/14-distributed-training.md) |
| Policy | سیاست | خود مدل زبانی، وقتی به چشم سازنده جواب نگاهش می‌کنیم | [فصل ۱۷](../chapters/17-rl-reasoning.md) |
| Policy gradient | گرادیان سیاست | جوابی که نوشتی رو به اندازه نمره‌ای که گرفت محتمل‌تر کن | [فصل ۱۷](../chapters/17-rl-reasoning.md) |
| Position Interpolation | درون‌یابی | همه عقربه‌ها به یک نسبت کند می‌شن تا متن بلند توی زاویه‌های آشنا جا بشه؛ بهاش دقت نزدیکه | [فصل ۹](../chapters/09-position-long-context.md) |
| Power law | قانون توانی | رابطه‌ای که توش یه کمیت با توان ثابتی از یه کمیت دیگه عوض می‌شه؛ روی دو محور لگاریتمی یه خط صافه | [فصل ۶](../chapters/06-scaling-laws.md) |
| PPO | روش PPO | گرادیان سیاست با برشی که سود دورشدن از آخرین Rollout رو قطع می‌کنه | [فصل ۱۷](../chapters/17-rl-reasoning.md) |
| Pre-norm | Pre-norm | نرمال‌سازی روی کپی ورودی شاخه، طوری که مسیر اصلی دست نخوره | [فصل ۷](../chapters/07-transformer-block.md) |
| <span dir="ltr">Precision / Recall</span> | Precision و Recall | سهم درست از اعلام‌شده‌ها، و سهم پیداشده از واقعی‌ها | [فصل ۱۵](../chapters/15-sft-lora.md) |
| Preemption | پس‌زدن (Preemption) | برگردوندن یه درخواست نیمه‌تموم به صف و گرفتن حافظه KV از اون | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Preference pair | جفت ترجیح | یه پرسش با دو جواب و یه برچسب که می‌گه کدوم بهتره | [فصل ۱۶](../chapters/16-preferences.md) |
| Prefill | Prefill | خوندن همه توکن‌های ورودی با هم، تا اولین توکن جواب | [فصل ۵](../chapters/05-request-lifecycle.md) |
| <span dir="ltr">Prefill/decode disaggregation</span> | جداسازی (Disaggregation) | اجرای Prefill و Decode روی کارت‌های جدا و فرستادن KV از شبکه | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Prefix cache | Prefix Cache | استفاده دوباره از KV توکن‌های اول، وقتی دو متن از ابتدا یکی‌ان | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Pruning | هرس | حذف وزن، سر یا لایه‌ای که اثر کمی داره | [فصل ۱۹](../chapters/19-quantization.md) |
| <span dir="ltr">QAT (quantization-aware training)</span> | QAT | آموزشی که مدل توش وزن گردشده رو می‌بینه | [فصل ۱۹](../chapters/19-quantization.md) |
| QK-norm | QK-norm | هر Query و Key قبل از ضرب جدا نرمال می‌شه تا امتیازها بی‌حد بزرگ نشن | [فصل ۱۳](../chapters/13-pretraining-recipe.md) |
| QLoRA | QLoRA | LoRA روی پایه‌ای که وزن‌های ثابتش چهاربیتی نگه داشته می‌شن | [فصل ۱۵](../chapters/15-sft-lora.md) |
| Quality classifier | کیفیت‌سنج | مدل کوچیکی که به هر سند خام نمره می‌ده و بدها رو کنار می‌ذاره | [فصل ۱۲](../chapters/12-data.md) |
| Quantization | کوانتیزه‌کردن | نوشتن وزن‌ها یا Activation با بیت کمتر، همراه یه مقیاس مشترک | [فصل ۱۹](../chapters/19-quantization.md) |
| <span dir="ltr">Query, Key, Value</span> | Query، Key، Value | سوال یه توکن، نشونی یادداشت توکن‌های قبلی، و محتوای اون یادداشت | [فصل ۷](../chapters/07-transformer-block.md) |
| Radix tree | درخت پایه (Radix Tree) | درختی از تکه‌های متن که بلندترین پیشوند مشترک رو سریع پیدا می‌کنه | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Random seed | seed | عددی که وزن‌های اولیه و ترتیب داده رو تعیین می‌کنه؛ هر مقایسه آموزشی دست‌کم سه تا می‌خواد | [فصل ۲](../chapters/02-how-models-learn.md) |
| Rank | رتبه | عرض راهروی باریکی که کل اطلاعات یه جدول بزرگ ازش رد شده؛ می‌گه چند ستون جدول واقعاً مستقلن | [فصل ۸](../chapters/08-attention-variants.md) |
| Recurrent state | حالت ثابت | حافظه‌ای که با طول متن بزرگ نمی‌شه و هر توکن روش نوشته می‌شه | [فصل ۱۱](../chapters/11-beyond-autoregressive.md) |
| Reduce-scatter | Reduce-Scatter | نیمه اول All-Reduce: هر دستگاه فقط یک تکه از جمع کامل رو داره | [فصل ۱۴](../chapters/14-distributed-training.md) |
| Release gate | دروازه انتشار | شرط‌های عددی که قبل از دیدن نتیجه نوشته می‌شن و حکم انتشار رو از روی بازه می‌دن | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| <span dir="ltr">Repeated data (epochs)</span> | داده تکراری | دوباره خوندن همون توکن‌ها؛ تا ۴ دور تقریباً مثل داده تازه کار می‌کنه | [فصل ۶](../chapters/06-scaling-laws.md) |
| Replay | مرور متن قدیمی (Replay) | کمی از داده قبلی رو قاطی داده فاین‌تیون می‌کنی تا مدل کمتر فراموش کنه | [فصل ۱۵](../chapters/15-sft-lora.md) |
| Residual distribution | توزیع کسری‌ها | سهمی که پیش‌نویس کم گذاشته؛ حدس که رد بشه، توکن جایگزین از اینجا میاد | [فصل ۲۱](../chapters/21-speculative-decoding.md) |
| Residual stream | مسیر اصلی | برداری که از امبدینگ تا لایه آخر می‌ره و هر شاخه فقط چیزی بهش اضافه می‌کنه | [فصل ۷](../chapters/07-transformer-block.md) |
| Reverse KL | KL معکوس | وزنش احتمال شاگرده؛ شاگرد یه قله رو می‌گیره و جایی نمی‌ره که معلم نرفته | [فصل ۱۸](../chapters/18-distillation.md) |
| Reward hacking | دورزدن پاداش | مدل نمره می‌گیره بدون اینکه کار رو درست انجام بده | [فصل ۱۷](../chapters/17-rl-reasoning.md) |
| Reward model | مدل پاداش | مدلی که متن رو می‌خونه و به‌جای لاجیت یک عدد می‌ده؛ سلیقه برچسب‌زن رو با عیب‌هاش یاد می‌گیره | [فصل ۱۶](../chapters/16-preferences.md) |
| Reward over-optimization | بیش‌بهینه‌سازی پاداش | نمره هنوز بالا می‌ره ولی کیفیت واقعی از قله رد شده و پایین میاد | [فصل ۱۶](../chapters/16-preferences.md) |
| Ridge point | نقطه تلاقی | شدتی که از اون به بعد گلوگاه از حافظه به محاسبه عوض می‌شه | [فصل ۴](../chapters/04-roofline.md) |
| RLHF | یادگیری تقویتی از بازخورد انسان (RLHF) | آموزش مدل از روی قضاوت آدم‌ها: اول SFT، بعد مدل پاداش، بعد بهینه‌سازی مدل روی نمره | [فصل ۱۶](../chapters/16-preferences.md) |
| RMSNorm | RMSNorm | تقسیم بردار هر توکن بر اندازه خودش؛ جهتش دست نمی‌خوره | [فصل ۷](../chapters/07-transformer-block.md) |
| Rollout | Rollout | یه جواب کامل که مدل برای آموزش خودش می‌نویسه | [فصل ۱۷](../chapters/17-rl-reasoning.md) |
| Roofline model | مدل Roofline | سقف سرعت هر کار، از روی اوج محاسبه و پهنای باند | [فصل ۴](../chapters/04-roofline.md) |
| RoPE base | پایه RoPE | عددی که سرعت عقربه‌ها رو تعیین می‌کنه؛ پایه بزرگ‌تر عقربه‌های بیشتری رو برای فاصله‌های دور کنار می‌ذاره | [فصل ۹](../chapters/09-position-long-context.md) |
| <span dir="ltr">Rotary Position Embedding (RoPE)</span> | RoPE (موقعیت چرخشی) | هر Query و Key به اندازه جای توکن خودش می‌چرخه، پس امتیازشون فقط به فاصله دو توکن وابسته می‌مونه | [فصل ۹](../chapters/09-position-long-context.md) |
| Router | مسیریاب | ماتریسی که به هر متخصص برای هر توکن امتیاز می‌ده و برنده‌ها رو انتخاب می‌کنه | [فصل ۱۰](../chapters/10-mixture-of-experts.md) |
| <span dir="ltr">Scale, zero point</span> | مقیاس، نقطه صفر | فاصله دو پله، و کدی که معنی صفر می‌ده | [فصل ۱۹](../chapters/19-quantization.md) |
| Scaling law | قانون مقیاس | رابطه‌ای که Loss رو از روی اندازه مدل، تعداد توکن آموزش یا بودجه پیش‌بینی می‌کنه | [فصل ۶](../chapters/06-scaling-laws.md) |
| Self-consistency | رای‌گیری بین جواب‌ها | چند جواب بنویس و پرتکرارترین رو بردار | [فصل ۱۷](../chapters/17-rl-reasoning.md) |
| Sequence packing | بسته‌بندی | سندها رو با جداکننده پشت سر هم می‌چینی و رشته رو به پنجره‌های پر تقسیم می‌کنی | [فصل ۱۳](../chapters/13-pretraining-recipe.md) |
| Sequence-level distillation | تقطیر با متن معلم | آموزش SFT روی جواب‌هایی که معلم نوشته؛ مثل KL مستقیم، با نویز بیشتر | [فصل ۱۸](../chapters/18-distillation.md) |
| <span dir="ltr">SFT (supervised fine-tuning)</span> | فاین‌تیون با نمونه (SFT) | آموزش مدل آماده با جفت‌های سوال و جواب دلخواه | [فصل ۱۵](../chapters/15-sft-lora.md) |
| Shared expert | متخصص مشترک | متخصصی که برای همه توکن‌ها روشنه و توی مسابقه شرکت نمی‌کنه | [فصل ۱۰](../chapters/10-mixture-of-experts.md) |
| Shingle | تکه (Shingle) | رشته کوتاهی از چند حرف پشت سر هم؛ هر متن می‌شه مجموعه‌ای از این تکه‌ها | [فصل ۱۲](../chapters/12-data.md) |
| SimPO | روش SimPO | نسخه‌ای بدون مدل مرجع که میانگین لگاریتم احتمال هر توکن رو می‌سنجه | [فصل ۱۶](../chapters/16-preferences.md) |
| Sliding Window Attention | پنجره لغزان | هر توکن فقط چند توکن آخر رو می‌بینه، پس KV این لایه بعد از پرشدن پنجره دیگه رشد نمی‌کنه | [فصل ۸](../chapters/08-attention-variants.md) |
| <span dir="ltr">SLO (service level objective)</span> | هدف سطح سرویس (SLO) | قولی که روی یه صدک می‌دی، مثل p95 زیر ۳۰۰ میلی‌ثانیه | [فصل ۵](../chapters/05-request-lifecycle.md) |
| SmoothQuant | SmoothQuant | بخشی از بزرگی کانال‌های پرت رو از ورودی به وزن می‌بره تا هر دو هشت‌بیتی بشن | [فصل ۱۹](../chapters/19-quantization.md) |
| Softmax | Softmax | تابعی که نمره‌ها رو به احتمال تبدیل می‌کنه: همه مثبت، با جمع یک | [فصل ۱](../chapters/01-text-to-logits.md) |
| Sparse Attention | Attention تنک | مدل خودش چند توکن مرتبط رو از کل گذشته انتخاب می‌کنه؛ محاسبه کم می‌شه ولی حافظه KV نه | [فصل ۸](../chapters/08-attention-variants.md) |
| Speculative decoding | Speculative Decoding | چند توکن رو ارزون حدس بزن و با یک گذر مدل اصلی همه رو بررسی کن | [فصل ۲۱](../chapters/21-speculative-decoding.md) |
| Standard error | خطای معیار | انحراف معیار خود برآورد؛ برای نصف‌کردنش چهار برابر نمونه لازمه | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| <span dir="ltr">State space model (SSM)</span> | مدل فضای حالت (SSM) | لایه‌ای که گذشته رو با یه رابطه بازگشتی توی حالت ثابت نگه می‌داره | [فصل ۱۱](../chapters/11-beyond-autoregressive.md) |
| Static batching | دسته ثابت (Static Batching) | دسته‌ای که تا بلندترین جوابش تموم نشه، درخواست تازه نمی‌گیره | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Statistical power | توان آزمون | احتمال اینکه آزمون یه فرق واقعی رو ببینه؛ معمولاً ۸۰ درصد | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| Straggler | کندترین GPU | دستگاهی که همه توی All-Reduce منتظرش می‌مونن | [فصل ۱۴](../chapters/14-distributed-training.md) |
| SwiGLU | SwiGLU | نسخه دریچه‌دار FFN با سه ماتریس به‌جای دو تا | [فصل ۷](../chapters/07-transformer-block.md) |
| Target model | مدل اصلی | مدلی که حدس‌ها رو بررسی می‌کنه و خروجی دقیقاً از توزیع اون میاد | [فصل ۲۱](../chapters/21-speculative-decoding.md) |
| <span dir="ltr">Teacher, student</span> | معلم، شاگرد | مدلی که جواب یا احتمال می‌ده، و مدلی که از روش یاد می‌گیره | [فصل ۱۸](../chapters/18-distillation.md) |
| Temperature | دما | تقسیم لاجیت‌ها بر یه عدد: کمتر از یک توزیع رو تیز می‌کنه و بیشتر از یک صاف | [فصل ۱](../chapters/01-text-to-logits.md) |
| Temperature scaling | تنظیم دما | تقسیم لاجیت‌ها بر یک عدد که روی داده اعتبارسنجی پیدا می‌شه؛ ترتیب جواب‌ها رو عوض نمی‌کنه | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| Tensor parallelism | موازی‌سازی تنسوری | هر ماتریس وزن بین چند GPU بریده می‌شه | [فصل ۱۴](../chapters/14-distributed-training.md) |
| <span dir="ltr">Tensor, shape</span> | تنسور، شکل | عددهایی که روی چند محور چیده شدن، و اندازه هر محور | [فصل ۱](../chapters/01-text-to-logits.md) |
| Test-time compute | فکرکردن موقع جواب (Test-Time Compute) | به‌جای مدل بزرگ‌تر، موقع جواب‌دادن محاسبه بیشتری خرج می‌کنی | [فصل ۶](../chapters/06-scaling-laws.md) |
| Text normalization | یکدست‌کردن متن | یک املا برای هر کلمه: حرف عربی، رقم، علامت و فاصله | [فصل ۱۲](../chapters/12-data.md) |
| Token | توکن | تکه‌ای از متن که مدل با یه شماره می‌شناسدش | [فصل ۱](../chapters/01-text-to-logits.md) |
| Token budget | بودجه توکن | سقف تعداد توکنی که موتور توی یک گام پردازش می‌کنه | [فصل ۲۰](../chapters/20-serving-engine.md) |
| Tokens per parameter | توکن برای هر پارامتر | نسبت داده آموزش به اندازه مدل؛ با بودجه ثابت، هر بار که مدل رو دو برابر کنی، این نسبت یک‌چهارم می‌شه | [فصل ۶](../chapters/06-scaling-laws.md) |
| <span dir="ltr">Top-p (nucleus sampling)</span> | top-p | نگه‌داشتن بهترین توکن‌ها، تا جایی که جمع احتمالشون به یه سقف برسه | [فصل ۱](../chapters/01-text-to-logits.md) |
| <span dir="ltr">TPOT (time per output token)</span> | TPOT | میانگین فاصله توکن‌ها توی یک درخواست | [فصل ۵](../chapters/05-request-lifecycle.md) |
| Transpose | ترانهاده | ماتریسی که جای ردیف‌ها و ستون‌هاش عوض شده | [فصل ۲](../chapters/02-how-models-learn.md) |
| <span dir="ltr">TTFT (time to first token)</span> | زمان تا اولین توکن (TTFT) | از رسیدن درخواست تا تحویل اولین توکن، همراه صف | [فصل ۵](../chapters/05-request-lifecycle.md) |
| Unified memory | حافظه یکپارچه | یه حافظه مشترک برای CPU و GPU؛ بزرگ و کم‌پهنا | [فصل ۲۲](../chapters/22-hardware.md) |
| Validation set | داده اعتبارسنجی | بخشی جدا از آموزش و آزمون که دما، آستانه و بهترین چک‌پوینت رو از روش انتخاب می‌کنی | [فصل ۲۴](../chapters/24-evaluation-release.md) |
| Value network | شبکه ارزش | شبکه‌ای که وسط متن حدس می‌زنه آخرش چه نمره‌ای می‌گیره | [فصل ۱۷](../chapters/17-rl-reasoning.md) |
| <span dir="ltr">Verifiable reward (RLVR)</span> | پاداش قابل راستی‌آزمایی | پاداشی که یه برنامه حساب می‌کنه، مثل سبزشدن تست‌های کد | [فصل ۱۷](../chapters/17-rl-reasoning.md) |
| vLLM | vLLM | موتور سرو برای تعداد زیاد درخواست روی GPU | [فصل ۲۲](../chapters/22-hardware.md) |
| Warm-up | گرم‌کردن آزمایش | درخواست‌های اولی که دور می‌ریزی، چون با یه موتور خالی روبه‌رو شدن | [فصل ۲۳](../chapters/23-benchmarking.md) |
| <span dir="ltr">WSD schedule (warmup, stable, decay)</span> | برنامه WSD | نرخ بعد از گرم‌کردن صاف می‌مونه و فقط توی حدود ده درصد آخر گام‌ها تند پایین میاد | [فصل ۱۳](../chapters/13-pretraining-recipe.md) |
| YaRN | روش YaRN | فقط جفت‌های کند رو کش میاره و امتیازها رو هم تیزتر می‌کنه تا توی متن بلند رقیق نشن | [فصل ۹](../chapters/09-position-long-context.md) |
| ZeRO | ZeRO | تقسیم حالت بهینه‌ساز، گرادیان و وزن بین GPUهایی که موازی‌سازی داده می‌کنن | [فصل ۱۴](../chapters/14-distributed-training.md) |

</div>
