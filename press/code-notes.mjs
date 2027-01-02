// Short notes inside the most important code of each chapter of the specialised book, in the PDF and EPUB editions.
// The key is the name of an excerpt, as in <!-- src: file#name --> in the chapter. A note is [the whole line, a title,
// what the line does]. When a line changes, "npm run lint" and the build stop: read the note again, correct it, and copy the new line.
export const codeNotes = {
  'ch01_text_to_logits.py#probabilities': [
    ['probs = softmax(logits / temperature)', 'دما', 'زیر یک، توکن‌های قوی رو قوی‌تر می‌کنه؛ بالای یک، همه رو به هم نزدیک می‌کنه.'],
    ['keep = ranked >= min_p * ranked[0]', 'min-p', 'توکنی که احتمالش به min_p برابر احتمال بهترین توکن نرسه، حذف می‌شه.'],
    ['keep &= better < top_p', 'top-p', 'هر توکن وقتی می‌مونه که جمع احتمال توکن‌های بهتر هنوز به سقف نرسیده.'],
    ['return kept / kept.sum()', 'جمع یک', 'سهم باقی‌مونده‌ها رو از نو حساب می‌کنیم تا جمعشون باز یک بشه.'],
  ],
  'ch02_how_models_learn.py#backward': [
    ['probs = (x @ w).softmax(dim=-1)', 'رفت', 'مدل برای هر جای متن، به همه توکن‌های واژگان یه احتمال می‌ده.'],
    ['error[rows, targets] -= 1  # p - y', 'خطا', 'احتمال منهای جواب درست: فقط از خونه توکن درست، یک واحد کم می‌شه.'],
    ['return loss, x.T @ error, error @ w.T', 'برگشت', 'ترانهادهٔ ورودی ضربدر خطا، گرادیان وزن‌ها رو می‌ده. خطا ضربدر ترانهادهٔ وزن‌ها، گرادیان ورودی رو می‌ده.'],
  ],
  'ch03_numbers.py#format': [
    ['fraction = round((size - 1) * 2**self.fraction)  # the only loss', 'گردکردن', 'کسر روی نزدیک‌ترین پله می‌شینه. همه خطای ذخیره‌کردن همین‌جاست.'],
    ['return sign, power + self.bias, fraction', 'توان', 'یه عدد ثابت بهش اضافه می‌شه تا توان منفی هم بدون علامت ذخیره بشه.'],
    ['size = 1 + fraction / 2**self.fraction', 'قبل از ممیز', 'رقم ۱ رو جدا ذخیره نمی‌کنیم. اگه بیت‌های توان همه صفر باشن، این رقم ۰ می‌شه.'],
  ],
  'ch04_roofline.py#intensity': [
    ['flops = batch * forward_flops(spec, new_tokens=1, context=context)', 'عملیات', 'هر درخواست یک توکن تازه داره، پس عملیات با اندازه دسته زیاد می‌شه.'],
    ['traffic = weight_traffic(spec) + batch * context * kv_bytes_per_token(spec)', 'بایت', 'وزن‌ها یک بار برای کل دسته خونده می‌شن، ولی KV هر درخواست مال خودشه.'],
    ['return flops / traffic', 'شدت', 'از هر بایت چند عملیات درمیاد. زیر نقطه تلاقی کارت، گلوگاه حافظه‌ست.'],
    ['return per_sequence / (context * kv_bytes_per_token(spec))', 'سقف', 'با بزرگ شدن دسته، سهم هر نفر از خوندن وزن‌ها به صفر نزدیک می‌شه. ضرب وزن‌ها هنوز سر جاشه.'],
  ],
  'llmeng/serving.py#simulate': [
    ['active.append(waiting.pop())', 'ورود', 'درخواستی که رسیده، اگه جا باشه همین گام وارد دسته می‌شه.'],
    ['now += prefill_seconds(spec, device, request.prompt)', 'Prefill', 'تا پرامپت تازه خونده بشه، بقیه درخواست‌ها منتظر می‌مونن.'],
    ['now += decode_seconds(spec, device, decoding, PROMPT + OUTPUT // 2)', 'Decode', 'یک گام برای درخواست‌های قبلی: هرکدوم یک توکن.'],
    ['active = [r for r in active if len(r.token_times) < r.output]', 'خروج', 'هر کی جوابش کامل شد می‌ره و جاش برای بعدی باز می‌شه.'],
  ],
  'ch06_scaling_laws.py#law': [
    ['return self.E + self.A * n**-self.alpha + self.B * d**-self.beta', 'سه تکه', 'یه کف ثابت، جریمه مدل کوچیک، و جریمه داده کم.'],
    ['n = g * (flops / 6) ** (b / (a + b))', 'اندازه مدل', 'با بودجه بزرگ‌تر، مدل هم بزرگ‌تر می‌شه، ولی کندتر از خود بودجه.'],
    ['return n, flops / (6 * n)', 'داده', 'هر توکن آموزش، شش عملیات برای هر پارامتر می‌خواد. بودجه تقسیم بر این خرج، تعداد توکنه.'],
  ],
  'ch07_transformer_block.py#attend': [
    ['scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5', 'امتیاز', 'هر توکن به هر توکن چقدر امتیاز می‌ده، تقسیم بر ریشه اندازه Key.'],
    ['scores = scores.masked_fill(future.triu(columns - rows + 1), float("-inf"))', 'ماسک', 'امتیاز توکن‌های بعدی رو منفی بی‌نهایت می‌ذاریم تا سهمشون صفر بشه.'],
    ['return scores.softmax(dim=-1) @ v', 'سهم', 'امتیازها به سهم تبدیل می‌شن و Valueها با همین سهم‌ها جمع می‌شن.'],
  ],
  'ch08_attention_variants.py#ring': [
    ['slot = self.seen % len(self.k)', 'جای تازه', 'به ته پنجره که برسیم، جای نوشتن برمی‌گرده اول و می‌شینه روی قدیمی‌ترین توکن.'],
    ['kept = min(self.seen, len(self.k))', 'خونه‌های پر', 'تا وقتی پنجره پر نشده، فقط خونه‌هایی رو می‌خونیم که چیزی توشونه.'],
    ['return scores.softmax(dim=0) @ self.v[:kept]', 'جمع وزن‌دار', 'اگه هر کلید رو با مقدار خودش جابه‌جا کنی، جمع وزن‌دار فرقی نمی‌کنه.'],
  ],
  'llmeng/model.py#rope': [
    ['inv_freq = base ** (-pairs / head_dim)', 'سرعت', 'جفت اول تندترین عقربه‌ست و هر جفت بعدی کندتر می‌چرخه.'],
    ['return positions.float()[:, None] * inv_freq[None, :]', 'زاویه', 'جای توکن ضربدر سرعت اون جفت.'],
    ['rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)', 'چرخش', 'هر جفت عدد مثل یه عقربه می‌چرخه و طولش عوض نمی‌شه.'],
  ],
  'ch10_mixture_of_experts.py#moe': [
    ['self.chosen = (self.probs + self.bias).topk(self.top_k).indices', 'انتخاب', 'هر توکن فقط سراغ برنده‌ها می‌ره. بایاس توی انتخاب هست، توی وزن نه.'],
    ['weights = weights / weights.sum(dim=-1, keepdim=True)', 'سهم', 'وزن متخصص‌های انتخاب‌شده از نو حساب می‌شه تا جمعشون یک باشه.'],
    ['answer = expert(tokens[row])  # only the tokens that chose this expert', 'کار کمتر', 'هر متخصص فقط روی توکن‌هایی کار می‌کنه که انتخابش کردن.'],
  ],
  'ch11_beyond_autoregressive.py#recurrence': [
    ['return keep * state + torch.outer(value, key)', 'نوشتن', 'هر جفت Key و Value روی همون یک ماتریس جمع می‌شه، پس حافظه با طول متن بزرگ نمی‌شه.'],
    ['return state + torch.outer(value - state @ key, key)', 'تصحیح', 'اول جواب قبلی برای این Key کم می‌شه، بعد مقدار تازه جاش می‌شینه.'],
    ['return state @ query', 'خوندن', 'یک ضرب ماتریسی، چه ده توکن نوشته باشی چه ده هزار.'],
  ],
  'ch12_data.py#minhash': [
    ['place = rng.random((len(index), orders))  # position of a shingle in an order', 'ترتیب تصادفی', 'هر تکه متن، توی هر ترتیب یه جای تصادفی می‌گیره.'],
    ['return np.array([place[[index[x] for x in s]].min(axis=0) for s in sets])', 'امضا', 'توی هر ترتیب، از هر متن فقط جای اولین تکه می‌مونه. سهم عددهای برابر، تقریباً شباهت دو متنه.'],
  ],
  'ch12_data.py#lsh': [
    ['buckets[key.tobytes()].append(item)', 'گروه‌بندی', 'اگه این تیکه از امضای دو متن یکی باشه، هر دو می‌رن توی یه گروه.'],
    ['pairs.update(combinations(members, 2))', 'جفت‌ها', 'از هر گروه، همهٔ جفت‌های ممکن رو برای مقایسه برمی‌داریم.'],
  ],
  'ch13_pretraining_recipe.py#step': [
    ['run.optimizer.zero_grad(set_to_none=True)', 'پاک‌کردن', 'گرادیان گام قبل باید بره، وگرنه با گرادیان تازه جمع می‌شه.'],
    ['norm = torch.nn.utils.clip_grad_norm_(run.model.parameters(), clip)', 'سقف گرادیان', 'اگه اندازهٔ گرادیان از سقف بگذره، تا همون سقف کوچیکش می‌کنیم. عددی که برمی‌گرده اندازهٔ قبلشه.'],
    ['run.optimizer.step()', 'گام', 'وزن‌ها تازه اینجا عوض می‌شن.'],
  ],
  'ch14_distributed_training.py#zero1': [
    ['grads = [model.gradient(w, b) for w, b in zip(weights, batches, strict=True)]', 'گرادیان', 'هر GPU گرادیان سهم خودش از دسته رو حساب می‌کنه.'],
    ['pieces = ring.reduce_scatter(grads)', 'نیمه اول', 'گرادیان‌ها جمع می‌شن و هر GPU فقط یک تکه از جمع رو نگه می‌داره.'],
    ['states[r].update(weights[r].chunk(ring.size)[r], pieces[r] / ring.size)', 'بهینه‌ساز', 'هر GPU فقط حالت بهینه‌ساز تکه خودش رو داره. صرفه‌جویی ZeRO-1 همین‌جاست.'],
    ['return ring.all_gather(updated)', 'نیمه دوم', 'تکه‌های تازه به همه می‌رسن و وزن‌ها دوباره کامل می‌شن.'],
  ],
  'ch15_lora.py#lora': [
    ['self.b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))', 'شروع از صفر', 'ماتریس B اولش صفره، پس تا گام اول، مدل دقیقاً همون مدل پایه‌ست.'],
    ['return self.base(x) + x @ self.a.T @ self.b.T * self.scale', 'دو مسیر', 'ورودی از A و بعد B رد می‌شه. نتیجه رو با ضریبش به خروجی اصلی اضافه می‌کنیم.'],
    ['self.base.weight += self.b @ self.a * self.scale', 'ادغام', 'آخر کار، آداپتر با وزن‌ها جمع می‌شه و ضرب اضافه از بین می‌ره.'],
  ],
  'ch16_dpo.py#dpo-loss': [
    ['margin = (better - ref_better) - (worse - ref_worse)', 'حاشیه', 'لگاریتم احتمال هر جواب نسبت به مدل مرجع چقدر عوض شده؟ تغییر جواب بدتر رو از تغییر جواب بهتر کم کن.'],
    ['return -F.logsigmoid(beta * margin).mean()', 'خطا', 'هرچی حاشیه بیشتر باشه، خطا کمتره. با بتای بزرگ‌تر، برای همون شانس برد ۹۵ درصدی حاشیهٔ کمتری لازمه.'],
  ],
  'ch17_rl_reasoning.py#group-advantage': [
    ['centered = rewards - rewards.mean(-1, keepdim=True)', 'خط مبنا', 'پاداش هر جواب منهای میانگین گروه خودش: بهتر از میانگین مثبت، بدتر منفی.'],
    ['return centered / (rewards.std(-1, unbiased=False, keepdim=True) + eps)', 'مقیاس', 'تقسیم بر پراکندگی گروه، تا اندازه مزیت به مقیاس پاداش وابسته نباشه.'],
    ['return 1 - p**group - (1 - p) ** group', 'سیگنال', 'گروهی که همه جواب‌هاش درست باشن یا همه غلط، چیزی یاد نمی‌ده.'],
  ],
  'ch18_distillation.py#kd-loss': [
    ['log_p = (teacher / temperature).log_softmax(-1)', 'معلم', 'دمای بالاتر توزیع رو نرم‌تر می‌کنه و توکن‌های کم‌احتمال هم به چشم میان.'],
    ['return temperature**2 * (log_p.exp() * (log_p - log_q)).sum(-1)', 'فاصله', 'واگرایی KL از معلم تا شاگرد. دما به توان دو، کوچیک‌شدن گرادیان رو جبران می‌کنه.'],
  ],
  'ch19_quantization.py#fake-quantize': [
    ['scale = ((high - low) / (2**bits - 1)).clamp(min=1e-9)', 'مقیاس', 'فاصله دو پله: بازه وزن‌های گروه، که صفر هم همیشه توشه، تقسیم بر تعداد فاصله‌ها.'],
    ['zero = (-low / scale).round()', 'نقطه صفر', 'عدد صحیحی که معنی صفر می‌ده.'],
    ['codes = (blocks / scale + zero).round().clamp(0, 2**bits - 1)', 'کد', 'هر وزن روی نزدیک‌ترین پله می‌شینه و از خودش فقط همین عدد کوچیک می‌مونه.'],
    ['return ((codes - zero) * scale).reshape(w.shape).to(w.dtype)', 'برگشت', 'کد دوباره عدد واقعی می‌شه. فرقش با خود وزن، خطای کوانتیزه‌کردنه.'],
  ],
  'ch20_serving_engine.py#plan': [
    ['for job in sorted(active, key=lambda job: job.missing > 1):', 'اول Decode', 'درخواستی که فقط یک توکن لازم داره، جلوتر از پرامپت‌ها می‌ره.'],
    ['tokens = min(job.missing, budget)', 'تکه‌تکه', 'اگه بودجه گام به کل پرامپت نرسه، فقط یه تکه‌ش خونده می‌شه.'],
    ['budget -= tokens', 'بودجه', 'بودجه ته بکشه، بقیه می‌رن گام بعد.'],
  ],
  'ch21_speculative_decoding.py#accept': [
    ['if torch.rand((), generator=rng) < p[guess] / q[guess]:', 'قبول', 'اگه مدل اصلی به این توکن بیشتر از پیش‌نویس احتمال بده، حتماً قبوله؛ وگرنه به اندازه نسبتشون شانس داره.'],
    ['return draw((p - q).clamp(min=0), rng), False', 'جایگزین', 'حدس رد شد، پس توکن از جاهایی میاد که مدل اصلی بیشتر از پیش‌نویس احتمال می‌ده.'],
  ],
  'ch22_hardware.py#offload': [
    ['inside = min(size, (device.memory_gib - reserve) * GIB)', 'روی کارت', 'اینجا ۲ GiB از حافظه رو کنار می‌ذاریم. چقدر از وزن‌ها توی بقیه‌ش جا می‌شن؟'],
    ['slow = DDR5 if mode == "compute on CPU" else PCIE4', 'راه کند', 'بقیه یا روی خود CPU حساب می‌شن یا برای هر توکن از PCIe رد می‌شن.'],
    ['return 1e3 * (inside / device.bandwidth + outside / slow)', 'زمان', 'دو زمان با هم جمع می‌شن، پس چند گیگابایت بیرون از کارت، کل توکن رو کند می‌کنه.'],
  ],
  'ch23_benchmarking.py#open-loop': [
    ['engine.now = max(engine.now, todo[0].arrival)', 'بیکاری', 'موتور کاری نداره، پس ساعت می‌پره به رسیدن درخواست بعدی.'],
    ['engine.waiting.append(todo.popleft())', 'سر وقت', 'درخواست طبق برنامه می‌رسه، حتی اگه موتور عقب باشه. صف همین‌جا ساخته می‌شه.'],
  ],
  'ch24_evaluation_release.py#mcnemar': [
    ['broken = int((old_right & ~new_right).sum())', 'خطای تازه', 'چند تا تیکت رو نسخهٔ قبلی درست جواب داد و نسخهٔ تازه اشتباه؟'],
    ['fixed = int((~old_right & new_right).sum())', 'خطای برطرف‌شده', 'چند تا رو نسخهٔ قبلی اشتباه جواب داد و نسخهٔ تازه درست؟'],
    ['tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n', 'شانس برابر', 'اگه شانس برد برابر باشه، احتمال این‌قدر اختلاف یا بیشتر رو برای یه طرف حساب می‌کنیم. خط بعد دو برابرش می‌کنه، حداکثر تا یک.'],
  ],
};
