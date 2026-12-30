// The PDF of the practical book. SAMPLE="9-11" builds only these chapters, for work on the look. The first one must begin a part.
import { defineBook } from './book.mjs';

const starts = [
  { title: 'مبانی', startHeading: 'مدل‌های زبانی بزرگ (LLM) چی هستن اصلاً؟' },
  { title: 'پرامپت‌نویسی', startHeading: 'پرامپت‌نویسی: یعنی چی؟' },
  { title: 'پارامترها و API', startHeading: 'پارامترهای مهم در کار با LLMها' },
  { title: 'تکنیک‌های پیشرفته', startHeading: 'تکنیک‌های پرامپت‌نویسی' },
  { title: 'ابزارها و ایجنت‌ها', startHeading: 'ابزارها و خروجی ساختاریافته' },
  { title: 'مشکلات، امنیت و ارزیابی', startHeading: 'مشکلات معروف LLMها' },
  { title: 'معماری، فاین‌تیون و RAG', startHeading: 'معماری و شخصی‌سازی' },
  { title: 'راهنمای عملی', startHeading: 'ابزارهای ساخت و بهبود پرامپت' },
  { title: 'پروژه عملی و مرجع', startHeading: 'پروژه عملی: ساخت دستیار پرسش‌وپاسخ فارسی' },
];
// Pictures that do not fit on the page of their paragraph. The build tells when this list needs a change.
const floats = [
  'vis-19-defense-in-depth-lethal-trifecta',
  'vis-24-fine-tuning-roadmap',
];
// Chapters with a little less space, so that their last page does not hold only some lines. The build tells this, too.
const tight = [2, 4, 5, 6, 7, 9, 12, 14, 16, 17, 19, 23];

export default await defineBook({
  book: 'basics',
  page: { first: 'مقدمه', contents: 'فهرست مطالب' },
  starts, floats, tight,
  screenPictures: 'press/.build/figures-screen', // see "figures" in package.json
  figureCode: ['basics/figures', 'engineering/figures'],
  title: 'LLM به زبان آدمیزاد',
  subtitle: 'راهنمای فارسیِ مدل‌های زبانی بزرگ',
  edition: 'ویرایش دوم', // the releases v1 had the first edition of this volume
  subject: 'راهنمای فارسی مدل‌های زبانی بزرگ',
  cover: { first: 'LLM', rest: 'به زبان آدمیزاد', deck: 'هر چیزی که برای فهم مدل‌های زبانی لازمه، ساده و روشن' },
  chapterOnly: [
    'چطور پرامپت‌های بهتری بنویسیم؟', 'پارامترهای مهم در کار با LLMها', 'تکنیک‌های پرامپت‌نویسی',
    'مشکلات معروف LLMها', 'چطور دقت و امنیت LLM رو بالاتر ببریم؟',
  ],
  pdf: 'llm-for-humans-book',
});
