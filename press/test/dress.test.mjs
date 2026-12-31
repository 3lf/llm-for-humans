// What dress.mjs makes from the HTML of README Press. Each test is one thing that a reader of the PDF saw wrong.
// It needs the browser of the PDF build, because only a browser knows on which side a letter stands.
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative } from 'node:path';
import { after, before, test } from 'node:test';
import puppeteer from 'puppeteer';
import { layoutHooks, layoutAdvice, loneBrackets, printedBoxes } from '../layout.mjs';
import { dress, furnish } from '../dress.mjs';
import { inMillimetres } from '../look.mjs';

let browser;
before(async () => { browser = await puppeteer.launch({ args: process.env.CI ? ['--no-sandbox'] : [] }); });
after(() => browser.close());

const page = (body) => `<html dir="rtl"><head><style></style></head><body><section class="colophon"></section>
<nav class="book-toc" id="rp:contents"><header class="toc-intro"><div class="toc-head">فهرست</div></header></nav>
<section class="chapter in-part-1"><header class="chapter-opener"><h1 id="one">فصل ۱: نمونه</h1></header><div class="chapter-body">${body}</div></section></body></html>`;
const facts = {
  book: 'engineering', print: false, sample: true, first: 1, notes: {}, tight: [], layers: [], icons: ['tip'], legend: [['کادرها', [['tip', 'نکته']]]],
  volume: { n: '۲', name: 'جلد دوم', kind: 'تخصصی' }, cover: { first: '', rest: '', deck: '', author: '', date: '' }, parts: [{ title: 'بخش' }],
};
/** Dresses this text and gives the answer of read, a function in the page. see(selector): the signs of a line from left to right. */
async function dressed(body, read) {
  const tab = await browser.newPage();
  try {
    await tab.setContent(page(body));
    await tab.evaluate(dress, facts);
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
const styles = (...files) => `<style>${inMillimetres(files.map((file) => readFileSync(join(import.meta.dirname, '..', file), 'utf8')).join('\n'))}</style>`;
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
  await tab.setContent(['<i class="cover"></i>', `<a class="colophon-qr" href="${url}"></a>`, '<i class="part-transition"></i>', chapter, chapter]
    .map((html, i) => `<div data-vivliostyle-page-container data-vivliostyle-page-side="${i % 2 ? 'right' : 'left'}">${html}</div>`).join(''));
  await tab.evaluate(furnish, { volume: { name }, css: '' });
  assert.deepEqual(await tab.$$eval('.on-number span', nodes => nodes.map(n => n.textContent)), ['۲', '۴', '۵']);
  assert.deepEqual(await tab.$$eval('.on-number a', nodes => nodes.map(a => [a.href, a.textContent])), Array(3).fill([url, url.slice(8)]));
  assert.deepEqual(await tab.$$eval('.on-head', nodes => nodes.map(n => n.textContent)), Array(2).fill(name + 'فصل ۱۸'));
  assert.equal(await tab.$('.on-tab'), null);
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
test('a long prompt does not start or end with an empty line after a page break', async () => {
  const tab = await browser.newPage();
  await tab.setContent('<pre class="example example--long"><span class="bidi-line"></span><span class="bidi-line">یک</span><span class="bidi-line"></span></pre>');
  await tab.evaluate(furnish, { css: '' });
  assert.equal(await tab.evaluate(() => document.querySelectorAll('.bidi-line').length), 1);
  await tab.close();
});
test('no width of the page cuts a bracket or a quote mark from its word', async (t) => {
  const tab = await browser.newPage();
  t.after(() => tab.close());
  await tab.setContent(page('<p>به این کار می‌گن <strong>پیش‌بینی توکن بعدی (<bdi dir="ltr" class="latin-isolate">Next Token Prediction</bdi>)</strong>. بعدش « پر» و «لام » میاد.</p>') + styles('theme.css'));
  await tab.evaluate(dress, facts);
  const lone = async () => {
    const found = [];
    for (let width = 200; width < 500; width += 5) {
      await tab.evaluate((w) => { document.body.style.width = `${w}px`; document.body.dataset.vivliostylePageContainer = ''; }, width);
      found.push(...await tab.evaluate(loneBrackets));
    }
    return found;
  };
  assert.deepEqual(await lone(), []);
  await tab.addStyleTag({ content: '.chapter-body p strong bdi { display: inline-block !important; }' }); // the build must see this fault
  assert.match((await lone())[0], /^page 1: \[LONE_BRACKET\]/u);
});
test('inline code on paper has a visible box around its padding', async (t) => {
  const tab = await browser.newPage();
  t.after(() => tab.close());
  await tab.setContent(`${styles('theme.css', 'print.css')}<div class="chapter-body"><p><code>role</code></p><pre><code>role</code></pre></div>`);
  const [inline, block] = await tab.$$eval('code', (all) => all.map((e) => { const { paddingLeft, outlineStyle, boxShadow } = getComputedStyle(e); return { padding: parseFloat(paddingLeft), box: outlineStyle !== 'none' || boxShadow !== 'none' }; }));
  assert.ok(inline.padding > 0 && inline.box);
  assert.ok(!block.box);
});
test('a title and its Latin name break between them, not in the title', async () => {
  const lines = await dressed(`<h2 id="a">۵. با مثال بهش یاد بده چی می‌خوای (Few-Shot Prompting)</h2>${styles('theme.css')}`, () => {
    document.body.style.width = '134mm';
    const [name, latin] = ['.name', '.latin'].map((part) => document.querySelector(`h2 ${part}`).getClientRects());
    return [name.length, latin.length, latin[0].top > (name[0].top + name[0].bottom) / 2];
  });
  assert.deepEqual(lines, [1, 1, true]);
});
test('an English question in a Persian prompt ends with its question mark', async () => {
  const prompt = '<pre class="example" dir="rtl"><span class="bidi-line" dir="rtl">مشتری پرسیده «Hi, where’s my order?» جواب بده.</span></pre>';
  assert.match(await dressed(prompt, () => globalThis.see('pre')), /Hi, where’s my order\?/u);
});
test('a code box holds its pieces together, but not the block after it', async () => {
  const lines = ['def one():', '    a = 1', '    b = 2', '    return a + b', '', '', ...Array.from({ length: 12 }, (_, i) => `x${i} = ${i}`), '', 'def two():', '    return 2'];
  const box = `<div class="codeblock" dir="ltr" data-lang="python"><pre><code dir="ltr">${lines.map((line) => `<span class="line">${line}</span>`).join('')}</code></pre></div>`;
  const held = await dressed(box, () => [...document.querySelectorAll('.codeblock .line')].map((line) => line.classList.contains('hold')));
  assert.equal(held.at(-1), false);
  assert.equal(held[lines.indexOf('def two():')], true);
  assert.ok(held.slice(8, 10).includes(false)); // a page break may stand in the middle
});
test('the columns of a table are whole pixels inside the text, with and without bars', async () => {
  const table = (cell) => `<div class="table-wrap"><table><thead><tr><th>نشونه</th><th>علت</th><th>تست</th></tr></thead><tbody><tr><td>الف</td><td>${cell}</td><td>ب</td></tr></tbody></table></div>`;
  const all = await dressed(styles('theme.css') + table('متن بلندتر') + table('<i class="bar"></i>'), () => [...document.querySelectorAll('table')].map((t) => [...t.querySelectorAll('th')].map((th) => th.style.width)));
  for (const widths of all) {
    assert.ok(widths.every((width) => /^\d+px$/u.test(width)), widths.join());
    assert.equal(widths.reduce((sum, width) => sum + parseInt(width, 10), 0), 506);
  }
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
