// PDF of the engineering book. Usage: npm run build (normal) or npm run build:all.
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildSource, buildTheme, fitDisplayMath } from './prepare.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const root = dirname(here);
const outDir = join(here, '.build');
const repository = 'https://github.com/3lf/llm-for-humans';
const draft = Boolean(process.env.DRAFT); // DRAFT=1 builds a book with missing chapters

/** A draft leaves out the files whose figures are not drawn yet. */
const figuresExist = (file) => [...readFileSync(join(root, file), 'utf8').matchAll(/\]\(\.\.\/(figures\/[^)]+)\)/gu)]
  .every(([, figure]) => existsSync(join(root, figure)));

buildSource({
  root,
  outDir,
  repositoryBlob: `${repository}/blob/main/engineering`,
  dropSections: ['فهرست'],
  extraFiles: ['notation', 'symptoms', 'glossary', 'formulas', 'hardware']
    .map((name) => `appendix/${name}.md`)
    .filter((file) => !draft || existsSync(join(root, file))),
  allowMissing: draft,
  include: (file) => !draft || figuresExist(file),
});
buildTheme({ outDir, extraCss: join(here, 'print.css') });
await fitDisplayMath({ outDir, executablePath: process.env.PUPPETEER_EXECUTABLE_PATH });
const bookText = readFileSync(join(outDir, 'book.md'), 'utf8');

export default {
  source: '.build/book.md',
  projectRoot: '..',
  outputDir: 'dist',
  theme: { directory: '.build/theme' },
  metadata: {
    title: 'مهندسی LLM به زبان آدمیزاد',
    subtitle: 'از معماری و آموزش تا اجرای سریع مدل‌های زبانی',
    author: 'علی نجفی',
    edition: 'ویرایش اول',
    localDate: 'دی ۱۴۰۵',
    latinDate: 'December 2026',
    language: 'fa',
    direction: 'rtl',
    numerals: 'persian',
    license: 'CC BY-SA 4.0',
    subject: 'مهندسی مدل‌های زبانی بزرگ',
    creator: 'README Press',
  },
  repository: { url: repository, branch: 'main' },
  footer: { text: repository },
  cover: {
    titlePrefix: 'مهندسی LLM',
    title: 'به زبان آدمیزاد',
    tagline: 'از معماری و آموزش تا اجرای سریع مدل‌های زبانی',
    series: 'مجموعه آموزش‌های به زبان آدمیزاد',
    repositoryNote: 'متن به‌روز، کد و شکل‌ها در <strong>GitHub</strong> هستند.',
  },
  toc: { maxDepth: 2, chapterOnly: ['برگه فرمول‌ها'] },
  structure: {
    introHeading: 'مهندسی LLM به زبان آدمیزاد',
    githubTocHeading: 'فهرست مطالب',
    parts: [
      { title: 'زبان مشترک', startHeading: 'فصل ۱:' },
      { title: 'اقتصاد توکن', startHeading: 'فصل ۴:' },
      { title: 'معماری', startHeading: 'فصل ۷:' },
      { title: 'پیش‌آموزش', startHeading: 'فصل ۱۲:' },
      { title: 'پس‌آموزش', startHeading: 'فصل ۱۵:' },
      { title: 'اجرای سریع', startHeading: 'فصل ۱۹:' },
      { title: 'اندازه‌گیری و انتشار', startHeading: 'فصل ۲۳:' },
      { title: 'پیوست‌ها', startHeading: 'قراردادهای کتاب' },
    ].filter(({ startHeading }) => !draft || bookText.includes(`\n# ${startHeading}`)),
  },
  images: { normalJpegQuality: 94 },
  security: { rawHtml: 'trusted', network: 'deny', diagnostics: 'strict', strictConfig: true },
  outputs: {
    normal: 'llm-engineering-for-humans-book.pdf',
    print: 'llm-engineering-for-humans-book-print.pdf',
    high: 'llm-engineering-for-humans-book-high-quality.pdf',
  },
};
