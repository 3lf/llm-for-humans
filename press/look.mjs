// Puts the theme together: the fonts of README Press and KaTeX, theme.css, the colours of one volume, and the pictures.
// It also writes dress.json, the facts that dress.mjs needs when the HTML is ready.
import { createHash } from 'node:crypto';
import { cpSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { books as counts } from './parts.mjs';
import { volumes } from './volumes.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const pressFile = realpathSync(fileURLToPath(import.meta.resolve('readme-press')));
const sharp = createRequire(pressFile)('sharp');
const ART = resolve(here, '../images/art'), UI = resolve(here, '../images/ui');

/** Everything that is different in the two volumes. The keys of volume 1 are orange, those of volume 2 are black. */
const BOOKS = {
  basics: {
    volume: { n: '۱', name: 'جلد اول', kind: 'کاربردی' },
    colours: `:root { --paper: #fffdfa; --ink: #202227; --strong: #1b1c20; --soft: #686b74; --line: #ebe4de; --accent: #b63a08; --link: #b63a08;
  --box: #f5f2ed; --zebra: #fdf7f3; --head: #ffdfd0; --on-head: #1b1c20; --part-bar: #ffdfd0;
  --key: var(--orange); --key-side: var(--orange-side); --key-ink: var(--black);
  --vol: #1b1c20; --vol-side: #000000; --vol-ink: #ffffff;
  --wall: #f4783a; --on-wall: #1b1c20; --on-wall-soft: #33180b; --on-wall-signal: #1b1c20;
  --big-title: 30u; --title: 72u; --title-line: 1; --title-top: 73u; --figure: 312u; --corner: 8.25u; }
.cover .deck { bottom: 36u; width: 200u; text-wrap: balance; }
/* Keep each figure close to its text. */
.diagram[data-name='vis-04-llm-architecture-families'] { --figure: 284u; }
.diagram[data-name='vis-07-sampling-controls'] { --figure: 272u; }
.diagram[data-name='vis-08-message-stack'] { --figure: 222u; }
.diagram[data-name='vis-09-conversation-context-growth'] { --figure: 264u; }
.diagram[data-name='vis-10-streaming-vs-buffered'] { --figure: 246u; }
.diagram[data-name='vis-11-production-llm-architecture'] { --figure: 286u; }
.diagram[data-name='vis-12-function-calling-sequence'] { --figure: 258u; }
.diagram[data-name='vis-14-structured-output-validation'] { --figure: 276u; }
.diagram[data-name='vis-15-agent-loop'] { --figure: 240u; }
.diagram[data-name='vis-16-agent-architectures'] { --figure: 282u; }
.diagram[data-name='vis-18-prompt-injection-paths'] { --figure: 256u; }
.diagram[data-name='vis-19-defense-in-depth-lethal-trifecta'] { --figure: 256u; }
.diagram[data-name='vis-24-fine-tuning-roadmap'] { --figure: 266u; }
.diagram[data-name='vis-25-fine-tuning-vs-rag-decision'] { --figure: 252u; }
.diagram[data-name='vis-30-model-selection-path'] { --figure: 235u; }
.diagram[data-name='vis-34-rag-evaluation'] { --figure: 260u; }
.diagram[data-name='vis-37-safe-coding-agent-workflow'] { --figure: 277u; }
.diagram[data-name='vis-45-closed-vs-open-weight-models'] { --figure: 250u; }
/* Leave space for the last lines on the same page. */
.chapter[data-chapter='5'] .chapter-body { --gap: 8.5u; }
.chapter[data-chapter='5'] tbody td { padding-block: 4u; }
.chapter[data-chapter='7'] tbody td { padding-block: 6u; }`,
    marks: ':root { --mark-accent: #b63a08; --mark-soft: #686b74; }',
    legend: [
      ['گفت‌وگو', { system: 'سیستم پرامپت', user: 'کاربر', prompt: 'پرامپت', model: 'جواب مدل', idea: 'فکر', tool: 'ابزار', file: 'فایل', note: 'یادداشت', good: 'خوب', bad: 'بد' }],
      ['کادرهای متن', { tip: 'نکته', warn: 'مراقب باش', pin: 'یادت باشه', new: 'تازه', date: 'تاریخ', shield: 'امنیت', lock: 'محرمانه', people: 'آدم‌ها', plug: 'اتصال', fast: 'سرعت', chart: 'عدد و رقم', map: 'نقشه', layers: 'لایه‌ها', tools: 'جعبه‌ابزار', list: 'فهرست', look: 'نگاه دقیق‌تر', test: 'آزمایش', star: 'پیشنهاد' }],
    ],
  },
  engineering: {
    volume: { n: '۲', name: 'جلد دوم', kind: 'تخصصی' },
    colours: `:root { --paper: #fdfdfd; --ink: #1f2126; --strong: #1b1c20; --soft: #61656f; --line: #e0e3e8; --accent: var(--black); --link: #1f2126;
  --box: #f1f2f5; --zebra: #f7f8fa; --head: #1b1c20; --on-head: #ffffff; --part-bar: #e6e8ec;
  --key: var(--graphite); --key-side: #0b0c0e; --key-ink: #ffffff;
  --vol: #ffffff; --vol-side: #c3c7cf; --vol-ink: #1b1c20;
  --wall: #26282e; --on-wall: #ffffff; --on-wall-soft: #d5d8de; --on-wall-signal: #ff8a57;
  --big-title: 27u; --title: 57u; --title-line: 1.3; --title-top: 72u; --figure: 100%; --corner: 10u; }
.cover .deck { top: 196u; color: #c9ccd3; }
/* Keep each figure close to its text. */
.diagram[data-name='ch02-token-loss'] { --figure: 389u; }
.diagram[data-name='ch03-bit-layout'] { --figure: 380u; }
.diagram[data-name='ch12-ledger'] { --figure: 344u; }
.diagram[data-name='ch12-minhash'] { --figure: 342u; }
/* Leave space for the last lines on the same page. */
.chapter:is([data-chapter='appendix-1'], [data-chapter='13'], [data-chapter='24']) tbody td { padding-block: 6u; }
.chapter[data-chapter='13'] .chapter-body { --gap: 9.5u; --list: 1.86; }`,
    marks: ':root { --mark-accent: #1b1c20; --mark-soft: #61656f; }',
    legend: [
      ['بخش‌های ثابت هر فصل', { can: 'بعد از این فصل', code: 'کد فصل', list: 'لازم داری', warn: 'کجا می‌شکنه؟', look: 'نشونه', cause: 'علت', test: 'تست', tools: 'وصله', exercise: 'تمرین', answers: 'جواب‌ها', star: 'خلاصه فصل', book: 'برای عمیق‌تر شدن' }],
    ],
    // The layers of the open machine on the cover: [name, end of the line, height], from the left top corner.
    layers: [['احتمال', 218, 381], ['FFN', 218, 425], ['Attention', 219, 466], ['KV Cache', 220, 505], ['امبدینگ', 222, 542], ['توکنایزر', 223, 577]],
  },
};
const PAPER_MARKS = ':root { --mark-accent: #000000; --mark-soft: #55585f; }';
// The number of a chapter is a cut-out of one sheet with six keys in a row. This is its place on the picture of the key.
// The colours of the neighbours can reach some pixels into a cut-out, so its edge stays away.
const FACE = { left: 180, top: 180, width: 372, height: 300, inRow: 6, edge: 10 };

/** 1u in the style sheets is a third of a millimetre, one pixel of the design. */
const inMillimetres = (css) => css.replace(/(?<![\w#-])(-?(?:\d+\.?\d*|\.\d+))u\b/gu, (_all, n) => `${Number((n / 3).toFixed(4))}mm`);

/** One hash for the words, the style and the picture of a cover. With it, numbers.mjs finds an old cover of an EPUB. */
export function coverStamp(book, words) {
  const { volume, colours, layers } = BOOKS[book], read = (file) => readFileSync(join(here, file), 'utf8');
  const css = (read('theme.css') + colours).replace(/\/\*.*?\*\//gsu, '');
  const rules = css.match(/[^{}]+\{[^{}]*\}/gu).filter((rule) => /:root|\.cover\b/u.test(rule));
  const html = read('dress.mjs').split('/* ---- the cover ---- */')[1].split('\n\n')[0];
  return createHash('sha256').update(readFileSync(join(ART, `cover-${volumes[book].number}.webp`)))
    .update(JSON.stringify([words, volume, layers, rules, html])).digest('hex');
}

/** A PDF keeps a JPEG as it is, and it stores every other picture without loss. */
async function drawArt(folder, book, parts) {
  const n = book === 'basics' ? 1 : 2, { chapters, appendices } = counts.get(book);
  const save = (picture, name, quality) => picture.jpeg({ quality, chromaSubsampling: '4:4:4', trellisQuantisation: true, overshootDeringing: true, optimiseCoding: true }).toFile(join(folder, `${name}.jpg`));
  mkdirSync(folder, { recursive: true });
  await save(sharp(join(ART, `cover-${n}.webp`)).extract({ left: 0, top: 0, width: 1912, height: 2700 }), 'cover', 72); // the rest is for the spine
  for (let part = 1; part <= parts; part++) await save(sharp(join(ART, `knob-${n}-${part}.webp`)), `part-${part}`, 72);
  const sheet = join(ART, `numbers-${n}.webp`), blank = join(ART, `key-${n}.webp`);
  const names = [...Array.from({ length: chapters }, (_, i) => i + 1), 'intro', ...Array.from({ length: appendices }, (_, i) => `appendix-${i + 1}`)];
  await Promise.all(names.map(async (name, i) => {
    const { left, top, width, height, inRow, edge } = FACE;
    const face = await sharp(sheet).extract({ left: (i % inRow) * width + edge, top: Math.floor(i / inRow) * height + edge, width: width - 2 * edge, height: height - 2 * edge }).png().toBuffer();
    await save(sharp(blank).composite([{ input: face, left: left + edge, top: top + edge }]), `key-${name}`, 72);
  }));
}

/** book: basics or engineering. parts: [{ title }]. print: true for white paper. notes: the notes on the code. tight: chapters with a little less space. cover: its words. first: the number of the first chapter, for a sample. */
export async function buildLook({ outDir, book, parts, print, cover, repositoryBlob, notes = {}, questions = [], tight = [], sample = false, first = 1 }) {
  const theme = join(outDir, 'theme'), look = BOOKS[book];
  rmSync(theme, { recursive: true, force: true });
  cpSync(resolve(dirname(pressFile), '../themes/lapis-rtl'), theme, { recursive: true });
  const katexFolder = dirname(fileURLToPath(import.meta.resolve('katex')));
  cpSync(join(katexFolder, 'fonts'), join(theme, 'fonts/katex'), { recursive: true, filter: (f) => !/\.(?:ttf|woff)$/u.test(f) });
  const icons = readdirSync(UI).filter((f) => /^[a-z]+\.svg$/u.test(f)).map((f) => f.slice(0, -4));
  mkdirSync(join(theme, 'fonts/ui')); // README Press copies only the folder "fonts"
  for (const name of icons) cpSync(join(UI, `${name}.svg`), join(theme, `fonts/ui/${name}.svg`));
  if (!print) await drawArt(join(theme, 'fonts/art'), book, parts.length);

  const read = (file) => readFileSync(join(here, file), 'utf8');
  const fonts = readFileSync(join(theme, 'book.css'), 'utf8').match(/@font-face \{[^}]*\}/gu).join('\n');
  const katex = readFileSync(join(katexFolder, 'katex.css'), 'utf8')
    .replace(/,\s*url\([^)]*\.(?:woff|ttf)\)\s*format\(["'](?:woff|truetype)["']\)/gu, '')
    .replace(/url\((["']?)fonts\//gu, 'url($1fonts/katex/');
  writeFileSync(join(theme, 'book.css'), [fonts, katex, inMillimetres([read('theme.css'), look.colours, print ? read('print.css') : ''].join('\n'))].join('\n'));
  writeFileSync(join(outDir, 'cover.sha256'), coverStamp(book, cover) + '\n'); // for the cover of the EPUB, see images/scenes/build.py
  writeFileSync(join(outDir, 'dress.json'), JSON.stringify({
    book, print, sample, first, notes, questions, repositoryBlob, tight, icons, cover, chapters: counts.get(book).chapters, volume: look.volume, layers: look.layers ?? [], parts: parts.map(({ title }) => ({ title })),
    legend: look.legend.map(([title, keys]) => [title, Object.entries(keys)]), css: `${look.marks}\n${read('pages.css')}\n${print ? PAPER_MARKS : ''}`,
  }));
}
