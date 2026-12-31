// Checks the facts that stand in more than one file: pages, sizes, chapters, names of parts and download links.
// The first place is BOOKS in images/front/source/design.html, and PARTS in images/ui/build.py for the names of the parts.
// Check available PDFs with node numbers.mjs. Add --epub after you build all seven files.
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { AUTHOR, DATE } from './book.mjs';
import { volumeFiles } from './content.mjs';
import { coverStamp } from './look.mjs';
import { epubVariants, volumes } from './volumes.mjs';
import { checkDownloads, checkSize, designBooks, latest } from './downloads.mjs';

const root = resolve(fileURLToPath(import.meta.url), '../..'), read = (file) => readFileSync(join(root, file), 'utf8');
const persian = (n) => String(n).replace(/\d/gu, (d) => '۰۱۲۳۴۵۶۷۸۹'[d]);
const { PDFDocument } = createRequire(fileURLToPath(import.meta.resolve('readme-press')))('pdf-lib');
const design = read('images/front/source/design.html'), names = read('images/ui/build.py'), front = read('README.md');
let errors = 0;
const need = (ok, message) => { if (!ok) { console.log(`error: ${message}`); errors += 1; } };

function checkDownload(file, text) {
  for (const [url] of text.matchAll(/https:\/\/github\.com\/3lf\/[^" )]+\.(?:pdf|epub)/gu)) {
    need(url.startsWith(latest), `${file}: unexpected download ${url}`);
  }
}
checkDownload('README.md', front);
const books = designBooks(design), all = process.argv.includes('--epub');
for (const { book, number, stem: pdf, cover } of Object.values(volumes)) {
  const i = number - 1;
  const { chapters, pages, size, printSize, epubSize, imageSize } = books[i];
  const facts = `${chapters} فصل، ${pages} صفحه`;
  const files = volumeFiles(book);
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
  const downloads = read(`${book}/download.md`);
  checkDownload(`${book}/download.md`, downloads);
  const target = checkDownloads(front, page, downloads, volumes[book], books[i]);
  need(design.includes("PDF = 'دانلود PDF'") && design.includes('دانلود کتاب</span>'), 'Check both button labels in design.html.');
  const volume = `جلد ${i === 0 ? 'اول' : 'دوم'}`;
  for (const line of lines(front, `${card}-download.webp`)) {
    need(line.includes(`alt="دانلود کتاب، ${volume}، PDF و EPUB"`), `${card}-download.webp needs an alternative for ${volume}.`);
  }
  for (const line of lines(page, `home-${i + 1}-pdf.webp`)) {
    need(line.includes(`href="${target}"`), `${index}: the PDF button must open ${target}`);
    need(line.includes(`alt="دانلود PDF، ${size}"`), `${index}: the PDF button must show «${size}»`);
  }
  for (const [kind, name] of [['screen', pdf], ['print', `${pdf}-print`]]) {
    const file = join(root, 'press/dist', kind === 'print' ? `${book}-print` : book, `${name}.pdf`);
    if (!all && !existsSync(file)) { console.log(`info: no ${name}.pdf in dist, its numbers are not checked`); continue; }
    checkSize(name + '.pdf', statSync(file).size, kind === 'print' ? printSize : size);
    if (kind === 'print') {
      need(lines(page, `${name}.pdf`).every(line => line.includes(`(${printSize})`)), `${index}: the print edition has ${printSize}`);
      continue;
    }
    const count = (await PDFDocument.load(readFileSync(file), { updateMetadata: false })).getPageCount();
    need(pages === persian(count), `design.html: the PDF of ${book} has ${count} pages. Set pages to ${persian(count)}.`);
  }
  if (all) {
    for (const { name, math } of epubVariants(volumes[book])) {
      const file = join(root, 'press/dist/epub', name + '.epub');
      checkSize(name + '.epub', statSync(file).size, math === 'image' ? imageSize : epubSize);
    }
  }
  need(read(`images/art/epub-cover-${number}.sha256`).trim() === coverStamp(book, { ...cover, author: AUTHOR, date: DATE }),
    `The cover of ${book} changed. Build its PDF, then run images/scenes/build.py epub-cover-${number}`);
  const parts = [...names.split(`"${book}": [`)[1].split('],')[0].matchAll(/\("([^"]+)", "([^"]+)"\)/gu)];
  const titles = volumes[book].starts.map((part) => part.title);
  need(parts.map((p) => p[1]).join() === titles.join(), `press/volumes.mjs and images/ui/build.py have different names of parts`);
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
