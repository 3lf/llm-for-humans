// Keep this check usable before the release job installs any packages.
import { WEB_ONLY } from './github-page.mjs';
import { epubVariants } from './volumes.mjs';

const releases = 'https://github.com/3lf/llm-for-humans/releases/latest';
export const latest = releases + '/download/';

// Each BOOKS entry keeps the facts for the cover and the download buttons on one line.
export function designBooks(design) {
  const entries = design.match(/const BOOKS = \[([\s\S]*?)\n\];/u)?.[1];
  if (!entries) throw new Error('Missing BOOKS in design.html.');
  return entries.split('\n').filter(line => line.includes("chapters: '")).map(line =>
    Object.fromEntries([...line.matchAll(/(\w+): '([^']+)'/gu)].map(([, key, value]) => [key, value])));
}

// GitHub packs the same book up to 0.22 MB smaller than a Mac. Near a limit, each of the two gives another number, and both are correct.
const SYSTEMS = 220_000;
export function checkSize(name, bytes, label) {
  const size = (n) => `${String(Math.round(n / 500_000) / 2).replace('.', '٫').replace(/\d/gu, d => '۰۱۲۳۴۵۶۷۸۹'[d])} مگابایت`;
  if (![bytes - SYSTEMS, bytes, bytes + SYSTEMS].some((n) => size(n) === label)) throw new Error(`Check ${name} in design.html. The file size is ${size(bytes)}.`);
}

export function checkDownloads(front, page, downloads, spec, sizes) {
  const { book, number, stem } = spec;
  const id = 'pdf-' + number, path = book + '/download.md';
  const volume = number === 1 ? 'جلد اول' : 'جلد دوم';
  const comments = /<!--.*?-->/gsu;
  const home = front.replace(comments, ''), body = downloads.replace(comments, '');
  const header = page.match(WEB_ONLY)?.[0].replace(comments, '') ?? '';
  if (home.split(`id="${id}"`).length !== 2 || home.includes(`id="user-content-${id}"`)) {
    throw new Error(`Keep the old bookmark #${id} once in README.md.`);
  }
  if (!home.includes(`<a href="${path}" title="دانلود ${volume}"><img src="images/front/book-${number}-download.webp"`) ||
      !home.includes(`<a href="${path}">دانلود ${volume}</a>`) || home.includes(`href="#${id}"`)) {
    throw new Error(`Link the button and the text in README.md to ${path}.`);
  }
  if ([front, page, downloads].some(text => text.includes('هنوز منتشر نشدن'))) {
    throw new Error('Remove the preview notice before the build.');
  }
  if (!body.includes(`href="${releases}"`) || !body.includes('Source&nbsp;code&nbsp;(zip)')) {
    throw new Error(`Link to the source archive in ${path}.`);
  }
  const files = new Map([
    [stem + '.pdf', ['pdf', sizes.size, 'PDF برای مطالعه', 'دانلود&nbsp;PDF']],
    [stem + '-print.pdf', ['print', sizes.printSize, 'PDF برای چاپ', 'PDF چاپی']],
  ]);
  for (const { name, math } of epubVariants(spec)) {
    files.set(name + '.epub', math === 'image'
      ? ['images', sizes.imageSize, 'EPUB با عکس فرمول‌ها', 'EPUB با عکس فرمول‌ها']
      : ['epub', sizes.epubSize, 'EPUB برای گوشی و کتاب‌خوان', 'EPUB']);
  }
  for (const [name, [key, size, label, pageLabel]] of files) {
    const link = `<a href="${latest}${name}">`;
    const button = link + `<img src="../images/front/download-${number}-${key}.webp"`;
    const image = body.split(button)[1]?.split('>')[0];
    const text = link + `${label}</a> (${size.replace(' ', '&nbsp;')})`;
    if (!image?.includes(`alt="دانلود ${label}، ${size}"`) || !body.includes(text)) {
      throw new Error(`Check the button, text link and size for ${name} in ${path}.`);
    }
    if (!header.includes(link + pageLabel + '</a>')) throw new Error(`Check ${name} in ${book}/README.md.`);
  }
  for (const [, url] of (body + page).matchAll(/href="([^"]+)"/gu)) {
    if (url.startsWith(latest) && !files.has(url.slice(latest.length))) {
      throw new Error(`Unexpected download for ${volume}: ${url}`);
    }
  }
  return latest + stem + '.pdf';
}
