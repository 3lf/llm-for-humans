// What dress.mjs makes from the HTML of README Press. Each test is one thing that a reader of the PDF saw wrong.
// It needs the browser of the PDF build, because only a browser knows on which side a letter stands.
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative } from 'node:path';
import { after, before, test } from 'node:test';
import puppeteer from 'puppeteer';
import { layoutHooks, layoutAdvice, printedBoxes } from '../layout.mjs';
import { dress, furnish } from '../dress.mjs';
import { repository, starNote } from '../book.mjs';

let browser;
before(async () => { browser = await puppeteer.launch({ args: process.env.CI ? ['--no-sandbox'] : [] }); });
after(() => browser.close());

const page = (body) => `<html dir="rtl"><head><style></style></head><body><section class="colophon"><dl class="colophon-grid"><dt>نسخه</dt><dd>${facts.edition}</dd></dl></section>
<nav class="book-toc" id="rp:contents"><header class="toc-intro"><div class="toc-head">فهرست</div></header></nav>
<section class="chapter in-part-1"><header class="chapter-opener"><h1 id="one">فصل ۱: نمونه</h1></header><div class="chapter-body">${body}</div></section></body></html>`;
const facts = {
  book: 'engineering', edition: 'ویرایش اول', date: 'دی ۱۴۰۵', print: false, sample: true, first: 1, notes: {}, tight: [], icons: ['tip'], legend: [['کادرها', [['tip', 'نکته']]]],
  volume: { n: '۲', name: 'جلد دوم', kind: 'تخصصی' }, cover: { first: 'مهندسی LLM', rest: 'به زبان آدمیزاد', deck: 'از معماری تا اجرا', author: 'علی' }, parts: [{ title: 'بخش' }],
};
/** Dresses this text and gives the answer of read, a function in the page. see(selector): the signs of a line from left to right. */
async function dressed(body, read, options = facts) {
  const tab = await browser.newPage();
  try {
    await tab.setContent(page(body));
    await tab.evaluate(dress, options);
    await tab.evaluate(() => {
      globalThis.see = (selector) => {
        const walk = document.createTreeWalker(document.querySelector(selector), NodeFilter.SHOW_TEXT), range = document.createRange(), signs = [];
        while (walk.nextNode()) [...walk.currentNode.data].forEach((sign, i) => { range.setStart(walk.currentNode, i); range.setEnd(walk.currentNode, i + 1); signs.push([range.getBoundingClientRect().left, sign]); });
        return signs.sort(([a], [b]) => a - b).map(([, sign]) => sign).join('');
      };
    });
    return await tab.evaluate(read);
  } finally { await tab.close(); }
}
const code = (line) => dressed(`<div class="codeblock" dir="ltr" data-lang="python"><pre><code dir="ltr"><span class="line"><span>${line}</span></span></code></pre></div>`, () => globalThis.see('.codeblock .line'));

test('the map covers the full viewport and fingerprints the original chapter files', async (t) => {
  const folder = mkdtempSync(join(tmpdir(), 'layout-'));
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  writeFileSync(join(folder, 'dress.json'), '{}');
  const hooks = layoutHooks('basics', relative(join(import.meta.dirname, '..'), folder));
  for (const file of ['README.md', 'part-01.md', 'part-09.md']) assert.ok(hooks.inputs.includes('../basics/' + file));
  const tab = await browser.newPage();
  t.after(() => tab.close());
  await hooks.beforeViewer({ page: tab });
  assert.ok(tab.viewport().height >= 240 * 96 / 25.4);
});

for (const name of ['جلد اول', 'جلد دوم']) test(`${name} keeps the head and project link without a tab on either side`, async t => {
  const tab = await browser.newPage();
  t.after(() => tab.close());
  const url = 'https://github.com/3lf/llm-for-humans';
  const chapter = '<section class="chapter" data-part="7" data-run="فصل ۱۸">متن</section>';
  await tab.setContent(['<i class="cover"></i>', `<a class="colophon-qr" href="${url}"></a>`, '<i class="part-transition"></i>', chapter, chapter, '<section class="last-page"></section>']
    .map((html, i) => `<div data-vivliostyle-page-container data-vivliostyle-page-side="${i % 2 ? 'right' : 'left'}">${html}</div>`).join(''));
  await tab.evaluate(furnish, { volume: { name }, css: '' });
  assert.deepEqual(await tab.$$eval('.on-number span', nodes => nodes.map(n => n.textContent)), ['۲', '۴', '۵']);
  assert.deepEqual(await tab.$$eval('.on-number a', nodes => nodes.map(a => [a.href, a.textContent])), Array(3).fill([url, url.slice(8)]));
  assert.deepEqual(await tab.$$eval('.on-head', nodes => nodes.map(n => n.textContent)), Array(2).fill(name + 'فصل ۱۸'));
  assert.equal(await tab.$('.on-tab'), null);
});
test('only full books end with the note and only print includes a QR code there', async () => {
  assert.equal(await dressed('', () => document.querySelector('.last-page')), null);
  for (const print of [false, true]) {
    const qr = `<a href="${repository}" class="colophon-qr"><img src="assets/repository-qr.svg" alt="هر دو جلد"></a>`;
    const note = await dressed(qr, () => {
      const last = document.querySelector('.chapter + .last-page');
      return {
        count: document.querySelectorAll('.last-page').length,
        hrefs: [...last.querySelectorAll('a')].map(a => a.href),
        messages: [...last.querySelectorAll('p')].map(p => p.innerText.replace(/\s+/gu, ' ')),
        image: last.querySelector('.device img').getAttribute('src'),
        code: last.querySelector('.project img')?.getAttribute('src'),
      };
    }, { ...facts, starNote, github: '<svg></svg>', sample: false, print });
    assert.equal(note.count, 1);
    assert.deepEqual(note.hrefs, Array(3).fill(repository));
    assert.deepEqual(note.messages, [starNote.opening.join(' '),
      'اگه خوندنش برات مفید بود، خوشحال می‌شم به ریپوی کتاب توی گیت‌هاب استار بدی.', starNote.thanks]);
    assert.equal(note.image, 'fonts/art/star-device.png');
    assert.equal(note.code, print ? 'assets/repository-qr.svg' : undefined);
  }
});
test('the cover is a picture, and its words are text that nobody sees', async () => {
  const read = () => [...document.querySelectorAll('.cover p')].map((p) => [p.textContent, getComputedStyle(p).color]);
  const seen = await dressed(`<style>${readFileSync(join(import.meta.dirname, '../theme.css'), 'utf8')}</style>`, read);
  assert.deepEqual(seen, ['جلد دوم، تخصصی', 'مهندسی LLM به زبان آدمیزاد', 'از معماری تا اجرا', 'علی'].map((words) => [words, 'rgba(0, 0, 0, 0)']));
  assert.match(await dressed('', () => document.querySelector('.cover').style.backgroundImage), /art\/cover\.jpg/u);
});
// epub.test.mjs looks for the same form on the title page of the EPUB.
test('the colophon shows the month of the facts beside the edition', async () => {
  assert.equal(await dressed('', () => document.querySelector('.colophon-grid dd').textContent), 'ویرایش اول، دی ۱۴۰۵');
});
test('a link to the contents reaches the navigation that README Press creates', async () => {
  const link = `<a href="#rp:contents">فهرست</a>`;
  assert.equal(await dressed(link, () => {
    const href = document.querySelector('.chapter-body a').getAttribute('href');
    return document.getElementById(href.slice(1)) === document.querySelector('.book-toc');
  }), true);
});
test('the keys of an exercise and its answer point to each other', async () => {
  const body = '<p><strong>۱. هزینه</strong> چقدره؟</p><div class="answer-details"><p><strong>۱.</strong>دو دلار</p></div>';
  assert.deepEqual(await dressed(body, () => [...document.querySelectorAll('.question a.key')].map((a) => document.querySelector(a.getAttribute('href')).textContent)), ['۱دو دلار', '۱هزینه چقدره؟']);
  await assert.rejects(dressed(body.replace('۱. هزینه', '۲. هزینه'), () => null), /exercise and answer/u);
});

test('a date and a Latin word in a Persian comment run from left to right', async () => {
  assert.match(await code('"تاریخ میلادی بده، مثل 2027-03-21."'), /2027-03-21/u);
  assert.match(await code('# توکن‌ها رو با gpt-6-luna بشمار'), /gpt-6-luna/u);
  assert.doesNotMatch(await code('# اگه a &lt; b باشه، Loss کم می‌شه'), /lt/u);
});
test('the bracket at the end of a Persian comment stays there', async () => {
  assert.match(await code('# ساخت کلاینت (کلید API)'), /^# \)API/u);
});
test('a Latin word at the start of a Persian comment stands at the right side', async () => {
  assert.match(await code('# weekday از دوشنبه شروع می‌شه'), /weekday$/u);
});
test('the first and the last sign of a Persian text in the code stand on the correct sides', async () => {
  assert.match(await code('question = "«بنی‌آدم» از کیه؟"'), /^question = "؟/u);
  assert.match(await code('question = "«بنی‌آدم» از کیه؟"'), /[«»]"$/u);
  assert.match(await code('# خروجی نمونه: 30'), /^# 30 :/u);
  assert.match(await code('"دلیل پایان:"'), /^":/u);
});
test('two English names with a slash or an ampersand keep their order in a heading', async () => {
  const see = (title) => dressed(`<h2 id="a">${title}</h2>`, () => globalThis.see('.chapter-body h2 .title'));
  assert.match(await see('حریم خصوصی و نشت داده (Privacy / Data Leakage)'), /Privacy \/ Data Leakage/u);
  assert.match(await see('سیاست استفاده Policy &amp; Moderation'), /Policy & Moderation/u);
});
test('a short last word stays with the number before it', async () => {
  const words = 'این جمله باید بلندتر از شصت حرف باشه تا قاعده آخر خط روش کار کنه، پس حالا می‌شه';
  assert.match(await dressed(`<p>${words} <bdi dir="ltr">2.5</bdi> برابر.</p>`, () => document.querySelector('.chapter-body p').textContent), /2\.5\u00a0برابر/u);
  assert.match(await dressed(`<p>${words} دو برابر.</p>`, () => document.querySelector('.chapter-body p').textContent), /دو\u00a0برابر/u);
});
test('a code box does not start or end with an empty line after a page break', async () => {
  const tab = await browser.newPage();
  await tab.setContent('<div class="codeblock"><code><span class="line"> </span><span class="line">def one():</span><span class="line"></span></code></div>');
  await tab.evaluate(furnish, { css: '' });
  assert.equal(await tab.evaluate(() => document.querySelectorAll('.line').length), 1);
  await tab.close();
});
test('8B stays 8B in a heading', async () => {
  assert.match(await dressed('<h2 id="a">نقشه حافظه مدل 8B</h2>', () => globalThis.see('.chapter-body h2 .name')), /^8B /u);
});
test('a Persian word in the bracket of a heading keeps its place', async () => {
  assert.match(await dressed('<h2 id="a">تبدیل لاجیت به احتمال (Softmax با دما)</h2>', () => globalThis.see('.chapter-body h2 .latin')), / Softmax$/u);
});
test('a small heading has a space before its second part', async () => {
  const words = await dressed('<h3 id="a">مثال عملی: استخراج اسم و سن آدم‌ها از یه پیام</h3>', () => document.querySelector('.chapter-body h3').textContent);
  assert.equal(words, 'مثال عملی استخراج اسم و سن آدم‌ها از یه پیام');
});
test('a list that starts with 7 shows ۷', async () => {
  assert.equal(await dressed('<ol start="7"><li>دروازه.</li></ol>', () => document.querySelector('.chapter-body ol').style.counterReset), 'item 6');
});
test('the picture of a long note stands in its first paragraph', async () => {
  const note = (words) => dressed(`<section class="note note-tip"><p>${words}</p><p>پایان.</p></section>`, () => document.querySelector('.note .icon').parentElement.tagName);
  assert.equal(await note('کلمه '.repeat(120)), 'P');
  assert.equal(await note('کلمه'), 'SECTION');
});

test('the first chapter of a sample keeps its real number in the contents and bookmark', async t => {
  const folder = mkdtempSync(join(tmpdir(), 'layout-'));
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  writeFileSync(join(folder, 'dress.json'), JSON.stringify({ ...facts, book: 'basics', first: 9 }));
  const hooks = layoutHooks('basics', relative(join(import.meta.dirname, '..'), folder));
  const tab = await browser.newPage();
  t.after(() => tab.close());
  await tab.setContent(page('').replace('فصل ۱: نمونه', 'نمونه')
    .replace('</nav>', '<li class="toc-chapter"><span class="no">۱</span><span class="t">نمونه</span></li></nav>')
    .replace('<header class="chapter-opener">', '<div class="part-transition" id="part-1"></div><header class="chapter-opener">'));
  await hooks.beforeLayout({ page: tab, quality: 'high' });
  assert.equal(await tab.$eval('.toc-chapter .no', el => el.textContent), '۹');
  assert.equal(hooks.bookmarkTitle({ title: '۱. نمونه', slug: 'one' }), '۹. نمونه');
  assert.equal(hooks.bookmarkTitle({ title: '۱. یک بخش', slug: 'section' }), '۱. یک بخش');
});

test('layout warnings use stable codes and the map skips empty fragments', async t => {
  const tab = await browser.newPage();
  t.after(() => tab.close());
  await tab.setContent(`<div data-vivliostyle-page-container>
    <div class="chapter-opener"></div><div class="diagram--top" data-name="test" data-book-block="0">test</div>
    <div hidden data-book-block="1"></div>
    <div class="chapter-body"><p style="height:300mm">متن</p></div></div>`);
  const warnings = await tab.evaluate(layoutAdvice);
  assert.match(warnings[0], /^page 1: \[TITLE_SPLIT\] test /u);
  assert.match(warnings[1], /^page 1: \[PAGE_OVERFLOW\]/u);
  assert.deepEqual((await tab.evaluate(printedBoxes)).map(b => [b.index, b.page]), [[0, 1]]);
});
