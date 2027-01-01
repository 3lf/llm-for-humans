// The common part of the two settings files: the steps from the page to the source, and what README Press must know.
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { layoutHooks } from './layout.mjs';
import { onePage } from './github-page.mjs';
import { buildLook } from './look.mjs';
import { addContents, buildSource, fitDisplayMath, warnOldFigures } from './prepare.mjs';

const here = dirname(fileURLToPath(import.meta.url));
export const repository = 'https://github.com/3lf/llm-for-humans';
// The PDF uses the line breaks in the opening. Readers can reflow the same words in the EPUB.
export const starNote = {
  opening: ['امیدوارم این کتاب تونسته باشه', 'یادگیری مدل‌های زبانی رو', 'برات ساده‌تر کنه.'],
  request: 'اگه خوندنش برات مفید بود، خوشحال می‌شم',
  beforeLink: ' به ',
  link: 'ریپوی کتاب توی گیت‌هاب',
  afterLink: ' استار بدی.',
  thanks: 'حمایتت برای ادامه‌ی این کار برام ارزشمنده.',
  alt: 'کلید استار روی نوار خروجی مدل',
};
export const AUTHOR = 'علی نجفی';
export const LICENSE = 'متن و شکل‌ها با مجوز CC BY-SA 4.0 و همه کدها با مجوز MIT';
export const DATE = 'دی ۱۴۰۵'; // the month of the facts. The colophon of a PDF and the title page of an EPUB show it beside the edition.

/** A release uses its tag. A preview uses the source commit of the build. */
export function sourceRoot({ RELEASE_VERSION: tag, GITHUB_REPOSITORY: repo, GITHUB_SHA: sha }) {
  if (tag) {
    if (!/^v\d+\.\d+\.\d+(?:-rc\.\d+)?$/u.test(tag)) throw new Error('Use a release tag such as v2.0.0.');
    return `${repository}/blob/${tag}`;
  }
  if (!repo && !sha) return `${repository}/blob/main`;
  if (!/^[\w-]+\/[\w-][\w.-]*$/u.test(repo) || !/^[a-f0-9]{40}$/u.test(sha)) throw new Error('Set GITHUB_REPOSITORY and the full GITHUB_SHA together.');
  return `https://github.com/${repo}/blob/${sha}`;
}

/** SAMPLE="4-6" builds only these chapters, for work on the look. */
function sample() {
  const value = process.env.SAMPLE;
  if (!value) return null;
  const [, from, to = from] = value.match(/^(\d+)(?:-(\d+))?$/u) ?? [];
  if (!(from >= 1) || Number(to) < Number(from)) throw new Error(`SAMPLE must look like "4-6", not "${value}"`);
  return [Number(from), Number(to)];
}

/** book: the name of its folder. page: the headings for onePage. edition: each volume counts its own. see basics.config.mjs for the rest. */
export async function defineBook({ book, page, starts, skip, floats, tight, notes, screenPictures = null, figureCode, title, subtitle, edition, subject, cover, chapterOnly, stem }) {
  const print = process.env.EDITION === 'print';
  const chapters = sample(), folder = `.build/${book}${chapters ? '-sample' : ''}${print ? '-print' : ''}`, outDir = join(here, folder);
  const root = resolve(here, '..'), pictures = print ? 'press/.build/figures-print' : screenPictures;
  if (pictures) warnOldFigures(root, figureCode, pictures);
  const questions = [], repositoryBlob = sourceRoot(process.env);
  await buildSource({ root, file: `${book}/README.md`, outDir, repositoryBlob, change: (text) => onePage(text, page, questions), pictures, floats, onlyChapters: chapters });
  const { parts, rules, found } = addContents({ outDir, starts, skip });
  if (chapters && rules.length <= chapters[1] - chapters[0]) throw new Error('The first chapter of SAMPLE must begin a part, see "starts" in the settings.');
  const lost = chapterOnly.filter((name) => !parts.some((part) => part.chapters.some((chapter) => chapter.startsWith(name))));
  if (lost.length && !chapters) throw new Error(`These names in "chapterOnly" are not chapters: ${lost.join(', ')}`);
  // The specialised book has the numbers of its chapters in the titles.
  await buildLook({ outDir, book, parts, print, cover: { ...cover, author: AUTHOR }, edition, date: DATE, starNote, tight, notes, questions, repositoryBlob, sample: Boolean(chapters), first: chapters?.[0] ?? 1 });
  await fitDisplayMath({ outDir });
  return {
    source: `${folder}/book.md`,
    projectRoot: '..',
    outputDir: `dist/${book}${chapters ? '-sample' : ''}${print ? '-print' : ''}`,
    theme: { directory: `${folder}/theme` },
    metadata: { title, subtitle, author: AUTHOR, edition, localDate: DATE, language: 'fa', direction: 'rtl', numerals: 'persian', license: LICENSE, subject, creator: 'README Press' },
    repository: { url: repository, branch: 'main', qr: { dark: '#1b1c20', light: '#ffffff' } },
    renderTimeoutMs: 1_800_000, // Budget for a full volume on the Linux runner.
    recompress: true,
    sourceMap: true,
    pageLabels: true,
    proof: process.env.PROOF === '1',
    hooks: layoutHooks(book, folder),
    labels: {
      latestTitle: 'صفحهٔ پروژه در گیت‌هاب',
      latestBody: 'با دوربین گوشی این کد رو اسکن کن یا روی آدرس زیر بزن.',
      latestLink: 'هر دو جلد',
      issueNote: book === 'basics'
        ? 'روی «دیدن کد» بزن و کد رو از اونجا کپی کن تا گیومه‌ها و فاصله‌های اول خط به هم نریزن.'
        : 'روی اسم فایل بالای کادر بزن و کد رو از اونجا کپی کن تا فاصله‌های اول خط سر جاشون بمونن. برای رفت‌وبرگشت بین تمرین و جواب، روی شماره‌ش بزن.',
    },
    cover: { enabled: false }, // dress.mjs makes the cover as the first page
    footer: false,
    toc: { maxDepth: 2, chapterOnly },
    structure: { introHeading: page.first, githubTocHeading: page.contents, parts: chapters ? found : starts },
    contentRules: { chapterClassRules: rules },
    security: { rawHtml: 'trusted', network: 'deny', diagnostics: 'strict', strictConfig: true },
    outputs: { high: `${stem}.pdf`, print: `${stem}-print.pdf` },
  };
}
