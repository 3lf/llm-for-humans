// A release keeps these pages at its tag. The menus always offer the latest public books.
import { WEB_ONLY } from './github-page.mjs';
import { epubVariants, volumes } from './volumes.mjs';

const releases = 'https://github.com/3lf/llm-for-humans/releases/latest';
export const latest = releases + '/download/';

export function checkMenu(front, page, number) {
  const spec = Object.values(volumes).find(volume => volume.number === number);
  const { stem } = spec;
  const id = 'pdf-' + number;
  const volume = number === 1 ? 'جلد اول' : 'جلد دوم';
  const comments = /<!--.*?-->/gsu;
  const menus = [...front.replace(comments, '').matchAll(/<details\b[^>]*>\s*<summary>(.*?)<\/summary>(.*?)<\/details>/gsu)];
  const menu = menus.find(([, title]) => title.includes(`<a id="${id}"></a>`) && title.includes(volume));
  if (!menu || front.split(`id="${id}"`).length !== 2 || front.includes(`id="user-content-${id}"`)) {
    throw new Error(`Use #${id} once in the summary for ${volume}. GitHub adds its own prefix.`);
  }
  if (front.includes('هنوز منتشر نشدن') || page.includes('هنوز منتشر نشدن')) {
    throw new Error('Remove the preview notice before the build.');
  }
  const body = menu[2];
  const header = page.match(WEB_ONLY)?.[0].replace(comments, '') ?? '';
  if (!body.includes(`href="${releases}"`)) throw new Error(`Link to the source archive in #${id}.`);
  const files = new Map([
    [stem + '.pdf', ['PDF برای مطالعه', 'دانلود&nbsp;PDF']],
    [stem + '-print.pdf', ['PDF برای چاپ', 'PDF چاپی']],
  ]);
  for (const { name, math } of epubVariants(spec)) {
    files.set(name + '.epub', math === 'image'
      ? ['EPUB با عکس فرمول‌ها', 'EPUB با عکس فرمول‌ها']
      : ['EPUB برای گوشی و کتاب‌خوان', 'EPUB']);
  }
  for (const [name, [menuLabel, pageLabel]] of files) {
    const link = `<a href="${latest}${name}">`;
    if (!body.includes(link + menuLabel + '</a>')) throw new Error(`Check ${name} in #${id}.`);
    if (!header.includes(link + pageLabel + '</a>')) throw new Error(`Check ${name} in ${spec.book}/README.md.`);
  }
  for (const [, url] of (body + page).matchAll(/href="([^"]+)"/gu)) {
    if (url.startsWith(latest) && !files.has(url.slice(latest.length))) {
      throw new Error(`Unexpected download for ${volume}: ${url}`);
    }
  }
  return latest + stem + '.pdf';
}
