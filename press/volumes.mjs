// PDF and EPUB use the same titles, covers, editions and part boundaries.
export const volumes = {
  basics: {
    book: 'basics', number: 1, stem: 'llm-for-humans-book',
    page: { first: 'مقدمه', contents: 'فهرست مطالب' },
    title: 'LLM به زبان آدمیزاد',
    subtitle: 'راهنمای فارسیِ مدل‌های زبانی بزرگ',
    edition: 'ویرایش دوم', // the releases v1 had the first edition of this volume
    subject: 'راهنمای فارسی مدل‌های زبانی بزرگ',
    cover: { first: 'LLM', rest: 'به زبان آدمیزاد', deck: 'هر چیزی که برای فهم مدل‌های زبانی لازمه، ساده و روشن' },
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
    book: 'engineering', number: 2, stem: 'llm-engineering-for-humans-book', imageFormulas: true,
    page: { first: 'مهندسی LLM به زبان آدمیزاد', contents: 'فهرست مطالب' },
    title: 'مهندسی LLM به زبان آدمیزاد',
    subtitle: 'از معماری و آموزش تا اجرای سریع مدل‌های زبانی',
    edition: 'ویرایش اول',
    subject: 'مهندسی مدل‌های زبانی بزرگ',
    cover: { first: 'مهندسی LLM', rest: 'به زبان آدمیزاد', deck: 'از معماری و آموزش تا اجرای سریع مدل‌های زبانی' },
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

/** The finished cover with all its words, for a screen or for paper. The PDFs and the EPUBs use the same file. */
export const coverFile = (book, paper = false) => `../images/art/cover-${volumes[book].number}${paper ? '-paper' : ''}.jpg`;

export function epubVariants({ stem, imageFormulas, title }) {
  const variants = [{ name: stem, math: 'mathml' }];
  if (imageFormulas) variants.push({ name: stem + '-images', math: 'image', displayTitle: title + ' (فرمول‌های تصویری)' });
  return variants;
}
