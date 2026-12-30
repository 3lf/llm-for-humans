// The PDF of the specialised book. SAMPLE="4-6" builds only these chapters, for work on the look. The first one must begin a part.
// The numbers 25 to 29 are the appendices.
import { codeNotes } from './code-notes.mjs';
import { defineBook } from './book.mjs';

const starts = [
  { title: 'زبان مشترک', startHeading: 'فصل ۱:' },
  { title: 'اقتصاد توکن', startHeading: 'فصل ۴:' },
  { title: 'معماری', startHeading: 'فصل ۷:' },
  { title: 'پیش‌آموزش', startHeading: 'فصل ۱۲:' },
  { title: 'پس‌آموزش', startHeading: 'فصل ۱۵:' },
  { title: 'اجرای سریع', startHeading: 'فصل ۱۹:' },
  { title: 'اندازه‌گیری و انتشار', startHeading: 'فصل ۲۳:' },
  { title: 'پیوست‌ها', startHeading: 'قراردادهای کتاب' },
];
// Pictures that do not fit on the page of their paragraph. The build tells when this list needs a change.
const floats = [
  'ch01-pipeline',
  'ch01-sampling',
  'ch04-roofline',
  'ch04-batch-limit',
  'ch05-queue',
  'ch06-fit',
  'ch06-lifetime',
  'ch07-mask-cache',
  'ch07-block',
  'ch07-gradient',
  'ch08-sharing',
  'ch08-quality',
  'ch09-effective',
  'ch10-facts',
  'ch11-capacity',
  'ch12-minhash',
  'ch14-who-holds-what',
  'ch15-memory',
  'ch15-dial',
  'ch18-soft-targets',
  'ch18-kl-directions',
  'ch19-real-size',
  'ch19-formats',
  'ch20-batching',
  'ch20-paged-kv',
  'ch20-prefix-tree',
  'ch21-cycle',
  'ch21-speedup',
  'ch22-devices',
  'ch22-offload',
  'ch22-buy-rent',
  'ch24-pareto',
];
// Chapters with a little less space, so that their last page does not hold only some lines. The build tells this, too.
const tight = [1, 2, 8, 9, 11, 12, 13, 14, 16, 17, 18, 22, 24, 'appendix-2'];

export default await defineBook({
  book: 'engineering',
  page: { first: 'مهندسی LLM به زبان آدمیزاد', contents: 'فهرست مطالب' },
  starts, floats, tight,
  skip: ['کجا می‌شکنه؟', 'تمرین', 'خلاصه فصل', 'برای عمیق‌تر شدن'],
  notes: codeNotes,
  figureCode: ['engineering/figures', 'engineering/figures/src'],
  title: 'مهندسی LLM به زبان آدمیزاد',
  subtitle: 'از معماری و آموزش تا اجرای سریع مدل‌های زبانی',
  edition: 'ویرایش اول',
  subject: 'مهندسی مدل‌های زبانی بزرگ',
  cover: { first: 'مهندسی LLM', rest: 'به زبان آدمیزاد', deck: 'از معماری و آموزش تا اجرای سریع مدل‌های زبانی' },
  chapterOnly: ['برگه فرمول‌ها'],
  pdf: 'llm-engineering-for-humans-book',
});
