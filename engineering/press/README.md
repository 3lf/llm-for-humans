<div dir="rtl">

# ساخت PDF کتاب

این پوشه از فایل‌های Markdown کتاب یه PDF می‌سازه. برای خوندن کتاب یا اجرای کدش بهش نیازی نداری.

اول Node.js و Google Chrome رو نصب کن، و برای فایل نهایی `qpdf` رو هم. بعد:

```bash
cd press
npm ci
npm run lint
npm run build
```

- دستور `lint` فرمول‌ها و پاراگراف‌هایی رو پیدا می‌کنه که گیت‌هاب اشتباه نشون می‌ده.
- دستور `build` کتاب رو با [README Press](https://www.npmjs.com/package/readme-press) توی `dist/` می‌سازه. فایل `prepare.mjs` قبلش همه فصل‌ها رو یکی می‌کنه و فرمول‌ها رو با KaTeX می‌چینه.
- دستور `npm run build:all` نسخه چاپی و نسخه باکیفیت رو هم می‌سازه.

</div>
