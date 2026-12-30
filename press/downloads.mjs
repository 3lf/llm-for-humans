// The reader must never get a file from the previous edition by mistake.
import { WEB_ONLY } from './github-page.mjs';
import { epubVariants, volumes } from './volumes.mjs';

export const latest = 'https://github.com/3lf/llm-for-humans/releases/latest/download/';

function uniqueId(page, id) {
  return page.split(`id="${id}"`).length === 2 && !page.includes(`id="user-content-${id}"`);
}

export function checkMenu(front, page, number) {
  const spec = Object.values(volumes).find(volume => volume.number === number);
  const { stem } = spec;
  const id = 'pdf-' + number, status = 'release-' + number;
  const volume = number === 1 ? 'جلد اول' : 'جلد دوم';
  const menus = [...front.matchAll(/<details\b[^>]*>\s*<summary>(.*?)<\/summary>(.*?)<\/details>/gsu)];
  const menu = menus.find(([, title]) => title.includes(`<a id="${id}"></a>`) && title.includes(volume));
  if (!menu || !uniqueId(front, id)) {
    throw new Error(`Use #${id} once in the summary for ${volume}. GitHub adds its own prefix.`);
  }
  const body = menu[2], preview = !front.includes(latest);
  const files = [stem + '.pdf', stem + '-print.pdf', ...epubVariants(spec).map(({ name }) => name + '.epub')];
  if (preview) {
    const notice = [...page.matchAll(WEB_ONLY)].find(([, block]) =>
      block.includes(`<a id="${status}"></a>فایل‌های این ویرایش هنوز منتشر نشدن`));
    if (!notice || !uniqueId(page, status)) throw new Error(`Use #${status} once at the web release notice for ${volume}.`);
    const previous = 'href="https://github.com/3lf/llm-for-humans/releases/tag/v1.1.0"';
    if (number === 1 && (!body.includes(previous) || !notice[1].includes(previous))) {
      throw new Error('Keep a link to the previous edition of volume 1 on both pages.');
    }
    if (!body.includes('هنوز منتشر نشدن')) throw new Error(`Missing release status in #${id}.`);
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
  return preview ? `#${status}` : latest + stem + '.pdf';
}
