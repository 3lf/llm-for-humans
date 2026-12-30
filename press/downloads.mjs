// The reader must never get a file from the previous edition by mistake.
import { epubVariants, volumes } from './volumes.mjs';

export const latest = 'https://github.com/3lf/llm-for-humans/releases/latest/download/';

export function checkMenu(front, page, number) {
  const spec = Object.values(volumes).find(volume => volume.number === number);
  const { stem } = spec;
  const id = 'pdf-' + number;
  const volume = number === 1 ? 'جلد اول' : 'جلد دوم';
  const menus = [...front.matchAll(/<details\b[^>]*>\s*<summary>(.*?)<\/summary>(.*?)<\/details>/gsu)];
  const menu = menus.find(([, title]) => title.includes(`<a id="${id}"></a>`) && title.includes(volume));
  if (!menu || front.split(`id="${id}"`).length !== 2 || front.includes(`id="user-content-${id}"`)) {
    throw new Error(`Use #${id} once in the summary for ${volume}. GitHub adds its own prefix.`);
  }
  const body = menu[2], preview = !front.includes(latest);
  const files = [stem + '.pdf', stem + '-print.pdf', ...epubVariants(spec).map(({ name }) => name + '.epub')];
  if (preview) {
    if (number === 1 && !body.includes('href="https://github.com/3lf/llm-for-humans/releases/tag/v1.1.0"')) {
      throw new Error('Keep a link to the previous edition of volume 1.');
    }
    if (!body.includes('هنوز منتشر نشدن') || !page.includes('هنوز منتشر نشدن')) throw new Error(`Missing release status in #${id}.`);
  } else {
    if (body.includes('هنوز منتشر نشدن') || page.includes('هنوز منتشر نشدن')) throw new Error(`Remove the preview notice for ${volume}.`);
    for (const name of files) {
      if (!body.includes(`href="${latest}${name}"`)) throw new Error(`Missing ${name} in #${id}.`);
    }
    if (!page.includes(`href="${latest}${stem}-print.pdf"`)) throw new Error(`Missing print link for ${stem}.`);
  }
  for (const [, url] of (body + page).matchAll(/href="([^"]+)"/gu)) {
    if (url.startsWith(latest) && (preview || !files.includes(url.slice(latest.length)))) {
      throw new Error(`Unexpected download for ${volume}: ${url}`);
    }
  }
  return preview ? `../README.md#${id}` : latest + stem + '.pdf';
}
