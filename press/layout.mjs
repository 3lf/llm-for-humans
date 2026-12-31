import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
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
  const media = new Map();
  const chapterNumbers = new Map();
  return {
    inputs: ['layout.mjs', 'dress.mjs', 'pdf-text.mjs', 'book.mjs', 'volumes.mjs', 'prepare.mjs', 'parts.mjs', 'look.mjs', 'github-page.mjs', file, ...sources],
    async beforeLayout({ page, quality }) {
      const items = await page.evaluate(() => [...document.querySelectorAll('pre.output, figure.diagram')].map((el, i) => {
        el.dataset.bookBlock = i;
        return el.matches('pre') ? ['output', el.textContent] : ['figure', el.dataset.name];
      }));
      media.set(quality, items.map(([kind, value]) => ({
        kind, sha256: createHash('sha256').update(value).digest('hex'), boxes: [],
      })));
      await page.evaluate(dress, facts);
      if (facts.sample) {
        const numbers = await page.evaluate(() => [...document.querySelectorAll('.chapter:not(.chapter-introduction)')]
          .map(ch => [ch.querySelector('.chapter-opener').previousElementSibling.id, ch.dataset.chapter]));
        for (const [slug, n] of numbers) chapterNumbers.set(slug, n);
      }
    },
    async beforeViewer({ page }) {
      // The default 600 px viewport clips this 240 mm page and moves the measured footer.
      await page.setViewport({ width: 800, height: 1024 });
      await page.evaluateOnNewDocument(rememberPageStarts);
    },
    async afterLayout({ page, quality }) {
      for (const line of [...await page.evaluate(layoutAdvice), ...await page.evaluate(loneBrackets)]) console.log(line);
      const { volume, css } = facts;
      console.log(`${await page.evaluate(furnish, { volume, css })} pages`);
      const blocks = media.get(quality);
      for (const { index, ...box } of await page.evaluate(printedBoxes)) blocks[index].boxes.push(box);
      if (!await page.evaluate(() => globalThis.pageStartsAreKnown)) {
        throw new Error('Check the page cache for this version of Vivliostyle.');
      }
    },
    afterBuild({ manifest, outputDir }) {
      for (const [quality, blocks] of media) {
        const record = { pdfSha256: manifest.outputs[quality].sha256, sourceSha256: manifest.sourceSha256, blocks };
        const json = JSON.stringify(record) + '\n';
        const hash = createHash('sha256').update(json).digest('hex');
        writeFileSync(join(outputDir, `media-${quality}-${hash}.json`), json, { flag: 'wx' });
      }
    },
    bookmarkTitle({ title, slug }) {
      const number = chapterNumbers.get(slug);
      if (number) {
        const n = number.replace('appendix-', '').replace(/\d/gu, d => digits[d]);
        if (book === 'basics') return title.replace(/^[۰-۹]+\. /u, n + '. ');
        if (number.startsWith('appendix-')) return title.replace(/^[۰-۹]+\. /u, `پیوست ${n}: `);
      }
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

// The Markdown map excludes raw HTML. Measure each visible fragment after the final layout.
export function printedBoxes() {
  const boxes = [];
  for (const [i, sheet] of document.querySelectorAll('[data-vivliostyle-page-container]').entries()) {
    const top = sheet.getBoundingClientRect().top;
    for (const el of sheet.querySelectorAll('[data-book-block]')) {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        boxes.push({ index: Number(el.dataset.bookBlock), page: i + 1, y: (rect.top - top) * 0.75 });
      }
    }
  }
  return boxes;
}

// A bracket or a quote mark stays on the line of its word. Find each one that a line break or a page break cut off.
export function loneBrackets() {
  const OPEN = /[([{«]/u, CLOSE = /[)\]}»]/u, BLOCK = 'p, li, td, th, h2, h3, h4, h6, figcaption';
  const range = document.createRange(), found = [];
  const place = ({ node, at }) => { range.setStart(node, at); range.setEnd(node, at + 1); return range.getBoundingClientRect(); };
  const below = (before, after) => { const { top, bottom } = place(after); return (top + bottom) / 2 > place(before).bottom; };
  for (const [i, page] of [...document.querySelectorAll('[data-vivliostyle-page-container]')].entries()) {
    const walk = document.createTreeWalker(page, NodeFilter.SHOW_TEXT);
    let before = null;
    while (walk.nextNode()) {
      const node = walk.currentNode, block = node.parentElement.closest('.chapter-body') && !node.parentElement.closest('pre, .katex') && node.parentElement.closest(BLOCK);
      if (!block) continue;
      for (const { 0: sign, index: at } of node.data.matchAll(/[^\s\u200b-\u200f]/gu)) {
        const next = { node, at, sign, block };
        const lone = OPEN.test(before?.sign ?? '') ? before : CLOSE.test(sign) ? next : null;
        if (lone && (before?.block !== block || below(before, next))) found.push(`page ${i + 1}: [LONE_BRACKET] a break cuts ${lone.sign} from its word: ${lone.node.data.trim().slice(-40)}`);
        before = next;
      }
    }
    if (OPEN.test(before?.sign ?? '')) found.push(`page ${i + 1}: [LONE_BRACKET] the page ends with ${before.sign}`);
  }
  return found;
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
export function layoutAdvice() {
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
    if (list > 234) advice.push(`page ${i + 1}: [PAGE_OVERFLOW] the list of chapters runs out of the page`);
    if (broken) tell(i, `[TITLE_SPLIT] ${pages.slice(i).flatMap((page) => page.floats)[0]?.name} breaks the title of its chapter, remove it from floats`);
    const next = pages[i + 1], last = !next || next.opens;
    for (const { name, source } of floats) {
      const intro = text.filter((e) => e.source < source).at(-1);
      if (opens || (last && !text.length)) tell(i, `[REMOVE_FLOAT] ${name} is too near to the end of its chapter, remove it from floats`);
      else if (intro && !pages[i - 1].text.some((e) => e.source === intro.source)) tell(i, `[REMOVE_FLOAT] ${name} fits on the page of its paragraph, remove it from floats`);
    }
    const empty = END - Math.max(...[...text, ...floats].map((e) => e.bottom));
    if (empty < -2) advice.push(`page ${i + 1}: [PAGE_OVERFLOW] ${last && chapter && !tight ? `[TIGHTEN] ${chapter} ` : ''}${Math.round(-empty)} mm run out of the page`);
    if (last && !opens && chapter && empty > END - (tight ? 45 : 85)) tell(i, `${tight ? '[TIGHT]' : `[TIGHTEN] ${chapter}`} the last page of the chapter is almost empty`);
    if (opens || last || !text.length || empty < 60) return; // an opening page may have empty space
    const at = next.text.findIndex((e) => e.name);
    if (at < 0 || at > 2 || next.text[at].top > 90) return;
    // Do not move the next heading ahead of the picture that ends this section.
    if (next.text[at + 1]?.heading) return;
    const end = pages.findIndex((page, k) => k > i && page.opens);
    const after = [next.text.slice(at + 1), ...pages.slice(i + 2, end < 0 ? undefined : end).map((page) => page.text)].flat();
    if (after.reduce((sum, e) => sum + e.bottom - e.top, 0) > empty + 40) tell(i, `[ADD_FLOAT] ${next.text[at].name} leaves ${Math.round(empty)} mm on the previous page`);
  });
  return advice;
}
