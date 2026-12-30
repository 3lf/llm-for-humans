import { readFileSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { sourceFiles } from './parts.mjs';
import { dress, furnish } from './dress.mjs';
import { cleanText, separateBookmarks } from './pdf-text.mjs';

export function layoutHooks(book, folder) {
  const file = join(folder, 'dress.json');
  const facts = JSON.parse(readFileSync(join(import.meta.dirname, file), 'utf8'));
  const sources = sourceFiles(join(import.meta.dirname, '..', book, 'README.md'))
    .map((path) => relative(import.meta.dirname, path).split(sep).join('/'));
  const digits = '۰۱۲۳۴۵۶۷۸۹';
  return {
    inputs: ['layout.mjs', 'dress.mjs', 'pdf-text.mjs', 'book.mjs', 'volumes.mjs', 'prepare.mjs', 'parts.mjs', 'look.mjs', 'github-page.mjs', file, ...sources],
    async beforeLayout({ page }) {
      await page.evaluate(dress, facts);
    },
    async beforeViewer({ page }) {
      // The default 600 px viewport clips this 240 mm page and moves the measured footer.
      await page.setViewport({ width: 800, height: 1024 });
      await page.evaluateOnNewDocument(rememberPageStarts);
    },
    async afterLayout({ page }) {
      for (const line of await page.evaluate(layoutAdvice)) console.log(line);
      const { volume, parts, css } = facts;
      console.log(`${await page.evaluate(furnish, { volume, parts, css })} pages`);
      if (!await page.evaluate(() => globalThis.pageStartsAreKnown)) {
        throw new Error('Check the page cache for this version of Vivliostyle.');
      }
    },
    bookmarkTitle({ title }) {
      // The engineering volume includes the chapter number in each title.
      if (book !== 'engineering') return title;
      const [, n, name] = title.match(/^([۰-۹]+)\. (.*)$/u) ?? [];
      if (!name) return title;
      if (name.startsWith('فصل ')) return name;
      const appendix = Number([...n].map((d) => digits.indexOf(d)).join('')) - facts.chapters;
      return appendix > 0 ? `پیوست ${digits[appendix]}: ${name}` : title;
    },
    beforePdfSave({ document }) {
      document.catalog.getOrCreateViewerPreferences().setReadingDirection('R2L');
      const cleaned = cleanText(document);
      if (!cleaned) throw new Error('Check the font tables for search and copy.');
      console.log(`${cleaned} letters cleaned for search and copy`);
      separateBookmarks(document);
    },
  };
}

// Vivliostyle resolves the same targets each time a chapter page number changes.
// Cache each result for this document to keep long books within the build timeout.
function rememberPageStarts() {
  const name = 'getFirstInFlowElementAtOrAfter';
  const timer = setInterval(() => {
    let owner = globalThis.coreViewer?.adaptViewer_?.opfView?.spineItems?.[0]?.instance;
    while (owner && !Object.hasOwn(owner, name)) owner = Object.getPrototypeOf(owner);
    if (!owner) return;
    clearInterval(timer);
    globalThis.pageStartsAreKnown = true;
    const search = owner[name];
    const known = new WeakMap();
    owner[name] = function (start, offset) {
      if (!known.has(start)) known.set(start, new Map());
      const found = known.get(start);
      if (!found.has(offset)) found.set(offset, search.call(this, start, offset));
      return found.get(offset);
    };
  }, 200);
}

// Suggest at most one change per chapter. That change can move later pages.
function layoutAdvice() {
  const MM = 96 / 25.4, END = 222; // the end of the text area
  const pages = [...document.querySelectorAll('[data-vivliostyle-page-container]')].map((page) => {
    const zero = page.getBoundingClientRect().top;
    const read = (e) => {
      const { top, bottom } = e.getBoundingClientRect(); // eloff is the place of the element in the source
      return { name: e.dataset.name, heading: e.matches('h2, h3, h4, .heading-table-group'), source: Number(e.dataset.adaptEloff), top: (top - zero) / MM, bottom: (bottom - zero) / MM };
    };
    const text = [...page.querySelectorAll('.chapter-body > :not(.diagram--top)')].map(read).filter((e) => e.bottom > e.top);
    const floats = [...page.querySelectorAll('.diagram--top')].map(read);
    const opener = page.querySelector('.chapter-opener'), chapter = page.querySelector('.chapter'), part = page.querySelector('.part-transition .words');
    return { chapter: chapter?.dataset.chapter, tight: chapter?.classList.contains('tight'), opens: Boolean(opener ?? part), broken: Boolean(opener && !opener.querySelector('h1')), list: part ? read(part).bottom : 0, text, floats };
  });
  const advice = [];
  let told = false;
  const tell = (page, line) => { if (!told) advice.push(`page ${page + 1}: ${line}`); told = true; };
  pages.forEach(({ chapter, tight, opens, broken, list, text, floats }, i) => {
    if (opens) told = false;
    if (list > 234) advice.push(`page ${i + 1}: the list of chapters runs out of the page`);
    if (broken) tell(i, `${pages.slice(i).flatMap((page) => page.floats)[0]?.name} breaks the title of its chapter, remove it from floats`);
    const next = pages[i + 1], last = !next || next.opens;
    for (const { name, source } of floats) {
      const intro = text.filter((e) => e.source < source).at(-1);
      if (opens || (last && !text.length)) tell(i, `${name} is too near to the end of its chapter, remove it from floats`);
      else if (intro && !pages[i - 1].text.some((e) => e.source === intro.source)) tell(i, `${name} fits on the page of its paragraph, remove it from floats`);
    }
    const empty = END - Math.max(...[...text, ...floats].map((e) => e.bottom));
    if (empty < -2) advice.push(`page ${i + 1}: ${Math.round(-empty)} mm run out of the page${last && chapter && !tight ? `, add ${chapter} to tight` : ''}`);
    if (last && !opens && chapter && empty > END - (tight ? 45 : 85)) tell(i, `the last page of the chapter is almost empty, ${tight ? 'although it is in tight' : `add ${chapter} to tight`}`);
    if (opens || last || !text.length || empty < 60) return; // an opening page may have empty space
    const at = next.text.findIndex((e) => e.name);
    if (at < 0 || at > 2 || next.text[at].top > 90) return;
    // Do not move the next heading ahead of the picture that ends this section.
    if (next.text[at + 1]?.heading) return;
    const end = pages.findIndex((page, k) => k > i && page.opens);
    const after = [next.text.slice(at + 1), ...pages.slice(i + 2, end < 0 ? undefined : end).map((page) => page.text)].flat();
    if (after.reduce((sum, e) => sum + e.bottom - e.top, 0) > empty + 40) tell(i, `${Math.round(empty)} mm are empty, add ${next.text[at].name} to floats`);
  });
  return advice;
}
