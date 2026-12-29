// Checks the facts that stand in more than one file: pages, sizes, chapters, names of parts and the links to the PDFs.
// The first place is BOOKS in images/front/source/design.html, and PARTS in images/ui/build.py for the names of the parts.
// With finished PDFs in dist it also compares the facts with the PDFs. Usage: node numbers.mjs
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { sourceFiles } from './parts.mjs';

const root = resolve(fileURLToPath(import.meta.url), '../..'), read = (file) => readFileSync(join(root, file), 'utf8');
const persian = (n) => String(n).replace(/\d/gu, (d) => '۰۱۲۳۴۵۶۷۸۹'[d]);
const { PDFDocument } = createRequire(fileURLToPath(import.meta.resolve('readme-press')))('pdf-lib');
const design = read('images/front/source/design.html'), names = read('images/ui/build.py'), front = read('README.md');
const FILES = { basics: 'llm-for-humans-book', engineering: 'llm-engineering-for-humans-book' };
const RELEASE = 'https://github.com/3lf/llm-for-humans/releases/latest/download/';
let errors = 0;
const need = (ok, message) => { if (!ok) { console.log(`error: ${message}`); errors += 1; } };

function checkDownload(file, text) {
  for (const [url] of text.matchAll(/https:\/\/github\.com\/3lf\/[^"]*\.pdf/gu)) need(url.startsWith(RELEASE), `${file}: ${url} must start with ${RELEASE}`);
}
checkDownload('README.md', front);
const statuses = [...front.matchAll(/<details\b[^>]*>\s*<summary>(.*?)<\/summary>/gsu)];
const books = [...design.matchAll(/chapters: '([^']*)', pages: '([^']*)', size: '([^']*)'/gu)];
for (const [i, [book, pdf]] of Object.entries(FILES).entries()) {
  const [, chapters, pages, size] = books[i], config = read(`press/${book}.config.mjs`);
  const facts = `${chapters} فصل، ${pages} صفحه`;
  const files = sourceFiles(join(root, book, 'README.md')).map((file) => relative(root, file));
  const texts = files.map(read), page = texts[0];
  files.forEach((file, n) => checkDownload(file, texts[n]));
  const lines = (text, mark) => {
    const found = text.split('\n').filter((line) => line.includes(mark));
    need(found.length, `no line with ${mark}`);
    return found;
  };
  const index = `${book}/README.md`, card = `images/front/book-${i + 1}`;
  const contents = `${index}#${book === 'basics' ? 'فهرست-مطالب-' : 'فهرست-مطالب'}`;
  for (const line of lines(front, `images/front/pick-${i + 1}.webp`)) need(line.includes(`href="#volume-${i + 1}"`), `The title must link to #volume-${i + 1}`);
  for (const [part, target] of [['cover', index], ['read', index], ['overview', contents]]) {
    for (const line of lines(front, `${card}-${part}.webp`)) need(line.includes(`href="${target}"`), `${card}-${part}.webp must open ${target}`);
  }
  for (const [file, text, mark] of [['README.md', front, `${card}-overview.webp`], [index, page, `home-${i + 1}.webp`]]) {
    for (const line of lines(text, mark)) need(line.includes(facts), `${file}: the alt text of ${mark} must have «${facts}»`);
  }
  // Before release, each download button opens the status of its own volume.
  const link = `href="${RELEASE}${pdf}.pdf"`, target = `pdf-${i + 1}`;
  const volume = `جلد ${i === 0 ? 'اول' : 'دوم'}`, id = `id="${target}"`;
  need(!front.includes(`id="user-content-${target}"`), `GitHub adds a prefix to IDs. Use only ${target}.`);
  for (const line of lines(front, `${card}-download.webp`)) {
    const preview = line.includes(`href="#${target}"`);
    if (preview) {
      const found = statuses.some(([, title]) => title.includes(`<a ${id}></a>`) && title.includes(volume));
      need(found && front.split(id).length === 2, `Use #${target} once in the summary for ${volume}.`);
    }
    const alt = preview ? `دانلود PDF ${volume}، بعد از انتشار` : `دانلود PDF، ${size}`;
    need(preview || line.includes(link), `${card}-download.webp must link to #${target} or ${pdf}.pdf`);
    need(line.includes(`alt="${alt}"`), `${card}-download.webp must have the alt text «${alt}»`);
  }
  const buttons = lines(page, link).filter((line) => line.includes('<img '));
  need(buttons.length, `${index}: no image link to ${pdf}.pdf`);
  for (const line of buttons) need(line.includes(`alt="دانلود PDF، ${size}"`), `${index}: the alt text of the PDF button must have «${size}»`);
  for (const [kind, name] of [['screen', pdf], ['print', `${pdf}-print`]]) {
    const file = join(root, 'press/dist', kind === 'print' ? `${book}-print` : book, `${name}.pdf`);
    if (!existsSync(file)) { console.log(`info: no ${name}.pdf in dist, its numbers are not checked`); continue; }
    const real = `${persian(Math.round(statSync(file).size / 1e6))} مگابایت`;
    if (kind === 'print') { need(lines(page, `${name}.pdf`).every((line) => line.includes(`(${real})`)), `${book}/README.md: the print edition has ${real}`); continue; }
    const count = (await PDFDocument.load(readFileSync(file), { updateMetadata: false })).getPageCount();
    need(size === real, `design.html: the PDF of ${book} has ${real}, not ${size}`);
    need(pages === persian(count), `design.html: the PDF of ${book} has ${count} pages. Set pages to ${persian(count)}.`);
  }
  const parts = [...names.split(`"${book}": [`)[1].split('],')[0].matchAll(/\("([^"]+)", "([^"]+)"\)/gu)];
  const titles = [...config.matchAll(/\{ title: '([^']+)', startHeading/gu)].map((m) => m[1]);
  need(parts.map((p) => p[1]).join() === titles.join(), `press/${book}.config.mjs and images/ui/build.py have different names of parts`);
  if (parts.length !== files.length - 1) {
    need(false, `images/ui/build.py: expected ${files.length - 1} parts for ${book}`);
    continue;
  }
  parts.forEach(([, title, range], n) => {
    for (const [index, mark, want] of [[0, `${book}-part-${n + 1}.svg`, `${title}، ${range}`], [n + 1, `${book}-${n + 1}.svg`, title]]) {
      need(lines(texts[index], mark).some((line) => line.includes(want)), `${files[index]}: the alt text of ${mark} must have «${want}»`);
    }
  });
}
const stamp = join(root, 'images/front/source/design.sha256');
need(existsSync(stamp) && readFileSync(stamp, 'utf8').trim() === createHash('sha256').update(design).digest('hex'), 'design.html changed after the last run of images/front/source/build.py');
console.log(`${errors} error(s)`);
process.exit(errors ? 1 : 0);
