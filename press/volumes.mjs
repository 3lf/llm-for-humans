// PDF and EPUB use the same titles, editions and part boundaries.
export const volumes = {
  basics: {
    book: 'basics',
    page: { first: 'مقدمه', contents: 'فهرست مطالب' },
    title: 'LLM به زبان آدمیزاد',
    subtitle: 'راهنمای فارسیِ مدل‌های زبانی بزرگ',
    edition: 'ویرایش دوم', // the releases v1 had the first edition of this volume
    subject: 'راهنمای فارسی مدل‌های زبانی بزرگ',
    starts: [
      { title: 'مبانی', startHeading: 'مدل‌های زبانی بزرگ (LLM) چی هستن اصلاً؟' },
      { title: 'پرامپت‌نویسی', startHeading: 'پرامپت‌نویسی: یعنی چی؟' },
      { title: 'پارامترها و API', startHeading: 'پارامترهای مهم در کار با LLMها' },
      { title: 'تکنیک‌های پیشرفته', startHeading: 'تکنیک‌های پرامپت‌نویسی' },
      { title: 'ابزارها و ایجنت‌ها', startHeading: 'ابزارها و خروجی ساختاریافته' },
      { title: 'مشکلات، امنیت و ارزیابی', startHeading: 'مشکلات معروف LLMها' },
      { title: 'معماری، فاین‌تیون و RAG', startHeading: 'معماری و شخصی‌سازی' },
      { title: 'راهنمای عملی', startHeading: 'ابزارهای ساخت و بهبود پرامپت' },
      { title: 'پروژه عملی و مرجع', startHeading: 'پروژه عملی: ساخت دستیار پرسش‌وپاسخ فارسی' },
    ],
  },
  engineering: {
    book: 'engineering',
    page: { first: 'مهندسی LLM به زبان آدمیزاد', contents: 'فهرست مطالب' },
    title: 'مهندسی LLM به زبان آدمیزاد',
    subtitle: 'از معماری و آموزش تا اجرای سریع مدل‌های زبانی',
    edition: 'ویرایش اول',
    subject: 'مهندسی مدل‌های زبانی بزرگ',
    starts: [
      { title: 'زبان مشترک', startHeading: 'فصل ۱:' },
      { title: 'اقتصاد توکن', startHeading: 'فصل ۴:' },
      { title: 'معماری', startHeading: 'فصل ۷:' },
      { title: 'پیش‌آموزش', startHeading: 'فصل ۱۲:' },
      { title: 'پس‌آموزش', startHeading: 'فصل ۱۵:' },
      { title: 'اجرای سریع', startHeading: 'فصل ۱۹:' },
      { title: 'اندازه‌گیری و انتشار', startHeading: 'فصل ۲۳:' },
      { title: 'پیوست‌ها', startHeading: 'قراردادهای کتاب' },
    ],
  },
};
