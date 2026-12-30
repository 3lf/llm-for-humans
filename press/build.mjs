// Runs README Press without changing it, with our own page design, longer browser timeouts and a faster layout.
// README Press writes the book as one HTML file. Before the layout, dress.mjs gives this file the form of the design,
// and after the layout it adds the running heads, the marks of the parts and the page numbers.
// Vivliostyle keeps the page busy during layout. Puppeteer gives up on a busy page after 180 s
// ("Waiting failed"), and README Press waits 300 s for the layout. A long book needs more.
// Usage: node build.mjs basics|engineering [print]
// For a release: RELEASE_VERSION=v2.0.0 node build.mjs basics. The version stands on the page of the book data and in the title of the PDF.
// README Press also has an edition with JPEG figures. The flat figures of these books are smaller without loss.
import { execFileSync } from 'node:child_process';
import fs, { readFileSync, realpathSync } from 'node:fs';
import { createRequire, syncBuiltinESMExports } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dress, furnish } from './dress.mjs';
import { cleanText, separateBookmarks } from './pdf-text.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const press = realpathSync(fileURLToPath(import.meta.resolve('readme-press')));
createRequire(press)('sharp').block({ operation: ['VipsForeignLoadSvg'] });
// The browser of Puppeteer has a fixed version, so the pages break at the same place on every machine. prepare.mjs uses it, too.
const { default: puppeteer } = await import(pathToFileURL(createRequire(press).resolve('puppeteer')).href);
const [book, edition, more] = process.argv.slice(2);
if (!['basics', 'engineering'].includes(book) || ![undefined, 'print'].includes(edition) || more) throw new Error('Usage: node build.mjs basics|engineering [print]');
if (process.env.SAMPLE && !/^\d+(?:-\d+)?$/u.test(process.env.SAMPLE)) throw new Error('SAMPLE needs one chapter or two, for example 9-11.');
if (edition === 'print') process.env.EDITION = 'print'; // white pages and pictures, see look.mjs

// The HTML goes to a new folder in each build, so we remember where README Press writes it. Its QR code is dark blue: here
// it is black on white.
const write = fs.writeFileSync;
// This file replaces functions inside README Press. After an update they can miss their place without an error, and then the
// PDF has no design. So every step reports itself, and the build stops when one is missing.
const AFTER_PRINTING = ['the bookmarks', 'the reading direction', 'the letters for search'];
const missing = new Set(['the colours of the QR code', 'the design of the pages', 'the memory of page starts', 'the page numbers', ...AFTER_PRINTING]);
if (book !== 'engineering') missing.delete('the bookmarks');
const mustBeComplete = (steps = [...missing]) => {
  if (steps.length) throw new Error(`README Press works in a new way, and build.mjs did not do this: ${steps.join(', ')}. Compare its build.mjs and render.mjs with version 0.4.0.`);
};
let bookFile = null;
fs.writeFileSync = (file, data, ...rest) => {
  if (/book[\w-]*\.html$/u.test(String(file))) bookFile = String(file);
  if (/-qr\.svg$/u.test(String(file)) && /#123F73/u.test(String(data))) {
    data = String(data).replace('#123F73', '#1b1c20').replace('#FFFDF7', '#ffffff');
    if (!/#123F73|#FFFDF7/u.test(data) && data.includes('#1b1c20')) missing.delete('the colours of the QR code');
  }
  return write(file, data, ...rest);
};
syncBuiltinESMExports();
const facts = () => JSON.parse(readFileSync(resolve(here, `.build/${book}/dress.json`), 'utf8'));

// README Press counts the chapters in the bookmarks. The titles of the specialised book have «فصل N» themselves, and its
// appendices have numbers of their own.
const { PDFDocument, PDFHexString, ReadingDirection } = await import(pathToFileURL(createRequire(press).resolve('pdf-lib')).href);
const digits = '۰۱۲۳۴۵۶۷۸۹', fromText = PDFHexString.fromText;
PDFHexString.fromText = (title) => {
  const [, n, name] = (book === 'engineering' && title.match(/^([۰-۹]+)\. (.*)$/u)) || [];
  if (name) missing.delete('the bookmarks');
  if (!name || name.startsWith('فصل ')) return fromText(name ?? title);
  const appendix = Number([...n].map((d) => digits.indexOf(d)).join('')) - facts().chapters;
  return fromText(appendix > 0 ? `پیوست ${digits[appendix]}: ${name}` : title);
};

// A viewer that shows two pages puts the first one on the right side.
const { setLanguage } = PDFDocument.prototype;
PDFDocument.prototype.setLanguage = function (language) {
  setLanguage.call(this, language);
  this.catalog.getOrCreateViewerPreferences().setReadingDirection(ReadingDirection.R2L);
  missing.delete('the reading direction');
};

// README Press saves the finished document one time, before qpdf.
const { save } = PDFDocument.prototype;
PDFDocument.prototype.save = async function (...options) {
  const cleaned = cleanText(this);
  if (cleaned) missing.delete('the letters for search');
  console.log(`${cleaned} letters cleaned for search and copy`);
  separateBookmarks(this);
  // Compress the streams without loss before README Press builds the index and records the file size.
  const bytes = await save.apply(this, options);
  const input = resolve(here, `.build/${book}/compress-${process.pid}.pdf`);
  write(input, bytes, { flag: 'wx' });
  try {
    return execFileSync('qpdf', ['--recompress-flate', '--compression-level=9', input, '-'], { maxBuffer: 2 * bytes.length });
  } finally { fs.unlinkSync(input); }
};

async function dressBook(tab) {
  tab.on('console', (message) => console.log(message.text()));
  await tab.setOfflineMode(true); // README Press does not watch this tab: the book may not load anything from the internet
  await tab.goto(pathToFileURL(bookFile).href, { waitUntil: 'load' });
  await tab.evaluate(dress, facts());
  write(bookFile, `<!doctype html>\n${await tab.evaluate(() => document.documentElement.outerHTML)}`);
  await tab.close();
  missing.delete('the design of the pages');
}

/**
 * The short contents list of a chapter needs the numbers of later pages, so Vivliostyle draws that page again for every
 * number. Each time it searches the whole book for the first element of all earlier pages. The answer never changes, so
 * it is enough to remember it: the specialised book needs a few minutes then, not more than half an hour.
 */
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

/**
 * A picture that does not fit on its page leaves an empty space there. With its name in "floats" of the settings, it goes to the
 * top of the next page and the text fills the space. A chapter in "tight" has a little less space between its lines, so that
 * a last page with only some lines goes away. What a chapter needs changes with the text, so every build tells it: one thing
 * for each chapter, because a change moves the pages after it. It also tells what does not fit on its page.
 */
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

const launch = puppeteer.launch.bind(puppeteer);
const LIMIT = 1_800_000;
puppeteer.launch = async (options = {}) => {
  const browser = await launch({ protocolTimeout: LIMIT, ...options });
  const newPage = browser.newPage.bind(browser);
  browser.newPage = async (...args) => {
    const page = await newPage(...args), goto = page.goto.bind(page);
    page.goto = async (url, ...rest) => {
      if (String(url).includes('/viewer/')) await dressBook(await newPage());
      return goto(url, ...rest);
    };
    const waitForFunction = page.waitForFunction.bind(page);
    page.waitForFunction = async (fn, opts, ...rest) => {
      const done = await waitForFunction(fn, { ...opts, timeout: LIMIT }, ...rest);
      if (String(fn).includes('readyState')) { // the layout is complete, the PDF comes next
        for (const line of await page.evaluate(layoutAdvice)) console.log(line);
        const { volume, parts, css } = facts();
        console.log(`${await page.evaluate(furnish, { volume, parts, css })} pages`);
        await page.evaluate(() => document.fonts.ready);
        missing.delete('the page numbers');
        if (await page.evaluate(() => globalThis.pageStartsAreKnown)) missing.delete('the memory of page starts');
      }
      return done;
    };
    const pdf = page.pdf.bind(page);
    page.pdf = (...rest) => {
      mustBeComplete([...missing].filter((step) => !AFTER_PRINTING.includes(step)));
      return pdf(...rest);
    };
    await page.evaluateOnNewDocument(rememberPageStarts);
    return page;
  };
  return browser;
};

const { runBuild } = await import('readme-press');
try {
  await runBuild({ configFile: resolve(here, `${book}.config.mjs`), quality: edition === 'print' ? 'print' : 'high', releaseVersion: process.env.RELEASE_VERSION });
  mustBeComplete();
  process.exit(0); // a timer of Puppeteer can wait for LIMIT
} catch (error) {
  for (let e = error; e; e = e.cause) console.error(e.stack ?? e);
  process.exit(1);
}
