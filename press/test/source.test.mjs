// The way from the GitHub page to the source of the PDF. Each test is one thing that a writer can do to the text.
import assert from 'node:assert/strict';
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { after, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { onePage } from '../github-page.mjs';
import { lint } from '../lint.mjs';
import { buildSource, joinParts } from '../prepare.mjs';
import { cleanTitle, readBook, sourceFiles } from '../parts.mjs';
import { sourceRoot } from '../book.mjs';
import { volumes } from '../volumes.mjs';

const repo = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const root = mkdtempSync(join(tmpdir(), 'press-'));
after(() => rmSync(root, { recursive: true, force: true }));
mkdirSync(join(root, 'book'));
cpSync(join(repo, 'images/vis-05-prompt-anatomy.webp'), join(root, 'images/figure.webp'));
writeFileSync(join(root, 'other.md'), '');

const page = (body) => `<div dir="rtl">\n\n# مقدمه\n\nسلام.\n\n# فهرست\n\n<table>\n<tr><td>فهرست</td></tr>\n</table>\n\n# فصل یک\n\n${body}\n\n</div>\n`;
let count = 0;
/** The source of the PDF for this text. */
async function press(body) {
  const outDir = join(root, `out-${count += 1}`);
  writeFileSync(join(root, 'book/README.md'), page(body));
  await buildSource({ root, file: 'book/README.md', outDir, repositoryBlob: 'https://example.org/blob/main', change: (text) => onePage(text, { first: 'مقدمه', contents: 'فهرست' }) });
  return readFileSync(join(outDir, 'book.md'), 'utf8');
}
const FIGURE = '<p align="center"><img src="../images/figure.webp" alt="شکل" width="720" height="540"></p>';

test('a math letter becomes a formula only in a sentence', async () => {
  assert.match(await press('اندازه 𝑘 مهمه.'), /class="math-inline"/u);
  assert.match(await press('## اندازه 𝑘'), /## اندازه 𝑘/u);
  assert.match(await press('متن.\n\n```python\n# sum over 𝑘\n```'), /# sum over 𝑘/u);
  assert.match(await press('مقدار `𝑘` اینه.'), /`𝑘`/u);
});
test('a picture keeps its caption', async () => {
  const caption = '\n\n<p align="center"><sub>زیر\nشکل</sub></p>';
  for (const figure of [FIGURE, '<p align="center"><img alt="شکل" src="../images/figure.webp" width="720" height="540"></p>']) {
    assert.match(await press(figure + caption), /<figure class="diagram"[^>]*><img[^>]*><figcaption>زیر\nشکل<\/figcaption><\/figure>/u);
  }
});
test('lint and the PDF accept the same quoted picture paths', async () => {
  const file = join(root, 'book/quotes.md');
  const check = (body) => {
    writeFileSync(file, page(body));
    return lint(file).filter((entry) => entry.level === 'error').map((entry) => entry.message);
  };
  const expected = await press(FIGURE);
  for (const tag of [FIGURE.replaceAll('"', "'"), FIGURE.replace('src="../images/figure.webp"', "src = '../images/figure.webp'")]) {
    assert.deepEqual(check(tag), []);
    assert.equal(await press(tag), expected);
    assert.match(check(tag.replace('540', '0')).join(), /width and height/u);
    assert.match(check(tag.replace('figure.webp', 'missing.webp')).join(), /image file not found/u);
  }
  const caption = FIGURE.replace('alt="شکل"', `alt='تصویر > "نمونه.webp"'`);
  assert.equal(await press(FIGURE.replaceAll('"', "'").replace('><img', '> <img')), expected);
  assert.match(await press(caption), /data-name="figure"><img src="pictures\/figure\.png" alt="تصویر &gt; &quot;نمونه.webp&quot;"/u);
  assert.match(check(FIGURE.replace('<img ', '<img srcset=foo.webp ')).join(), /quoted srcset/u);
  for (const value of ['../images/figure.webp', "''"]) {
    const tag = FIGURE.replace('"../images/figure.webp"', value);
    assert.match(check(tag).join(), /quoted src/u);
    await assert.rejects(press(tag), /quoted src/u);
  }
});

test('lint and the PDF ignore the fragment of a local picture URL', async () => {
  const file = join(root, 'book/fragment.md');
  const asset = 'images/vis-05-prompt-anatomy.webp';
  cpSync(join(repo, asset), join(root, asset));
  const figure = FIGURE.replace('../images/figure.webp', `../${asset}`);
  const expected = await press(figure);
  for (const quote of ["'", '"']) {
    const tag = figure.replaceAll('"', quote).replace(asset, `${asset}#diagram`);
    writeFileSync(file, page(tag));
    assert.deepEqual(lint(file).filter((entry) => entry.level === 'error'), []);
    assert.equal(await press(tag), expected);
  }
});

test('both quote styles count toward the picture size limit', () => {
  const file = join(root, 'book/weight.md');
  writeFileSync(join(root, 'images/large.webp'), Buffer.alloc(6e6));
  for (const quote of ["'", '"']) {
    const path = quote + '../images/large.webp' + quote;
    const picture = FIGURE.replace('"../images/figure.webp"', path);
    for (const body of [picture, `<picture><source srcset=${path}><img src="../images/figure.webp" width="720" height="540" alt="شکل"></picture>`]) {
      writeFileSync(file, page(body));
      assert.ok(lint(file).some((entry) => entry.level === 'error' && /6\.0 MB.*4\.5 MB/u.test(entry.message)));
    }
  }
});
test('two outputs in one <div dir="ltr"> are two boxes', async () => {
  const text = await press('<div dir="ltr">\n\n```text\none\n```\n\n```text\ntwo\n```\n\n</div>');
  assert.equal(text.match(/<pre class="example/gu).length, 2);
  assert.doesNotMatch(text, /```/u);
});
test('a note and a conversation', async () => {
  assert.match(await press('<table><tr><td width="1100"><img align="right" src="../images/ui/tip.svg" width="36" height="36" alt="💡">\n\n**نکته:** متن.\n\n</td></tr></table>'), /<section class="note note-tip">\n\n\*\*نکته:\*\* متن\.\n\n<\/section>/u);
  assert.match(await press('<table>\n<tr><td align="center" valign="top" width="70" nowrap><img src="../images/ui/user.svg" width="36" height="36" alt=""><br><sub><b>کاربر</b></sub></td><td width="1000">چای؟</td></tr>\n</table>'), /<div class="turn turn-user"><b class="who">کاربر<\/b><p>چای؟<\/p><\/div>/u);
  await assert.rejects(press('<img src="../images/ui/tip.svg" width="20" alt=""> متن'), /new form/u);
});
test('the PDF keeps the icon and removes its web anchor', async () => {
  const note = (icon) => `<table><tr><td width="1100">${icon}\n\nمتن.\n\n</td></tr></table>`, icon = '<img align="right" src="../images/ui/tip.svg" width="36" height="36" alt="">';
  const expected = await press(note(icon));
  assert.equal(await press(note(`<a id="ico1">${icon}</a>`)), expected);
  assert.equal(await press(note(`<picture>${icon}</picture>`)), expected);
  assert.equal(await press(note(icon.replaceAll('"', "'"))), await press(note(icon)));
});
test('an English term of a glossary runs from left to right as a whole', async () => {
  const row = await press('| **فارسی**<br>انگلیسی | توضیح |\n|---|---|\n| **مدل زبانی بزرگ**<br>LLM (Large Language Model) | متن |');
  assert.match(row.replaceAll('<!-- -->', ''), /\| مدل زبانی بزرگ \| <bdi dir="ltr">LLM \(Large Language Model\)<\/bdi> \| متن \|/u);
});
test('a formula keeps its text for a screen reader, and only a very long one may wrap', async () => {
  assert.match(await press('واژگان $`V = 2048`$ توکن داره.'), /<bdi dir="ltr" class="math-inline"><span class="katex" data-tex="V &#61; 2048">/u);
  assert.match(await press(`جمع $\`${'a + '.repeat(24)}b\`$ بلنده.`), /class="math-inline math-long"/u);
});
test('the multiplication sign is not a letter', async () => {
  assert.match(await press('روی ۸ × H100 اجرا کن.'), /۸ × H100/u);
  assert.match(await press('مدل Tülu 3 خوبه.'), /<bdi dir="ltr">Tülu 3<\/bdi>/u);
});
test('links', async () => {
  assert.match(await press('[راهنما](../other.md)'), /\(https:\/\/example\.org\/blob\/main\/other\.md\)/u);
  assert.match(await press('[راهنما](../other.md#بخش)'), /other\.md#%D8/u);
  assert.match(await press('[برو](#نام)\n\n<a id="نام"></a>\n\n## تیتر دو'), /\]\(#%D8%AA%DB%8C%D8%AA%D8%B1-%D8%AF%D9%88\)/u);
  assert.match(decodeURI(await press('[برو](#فهرست)')), /\]\(#فهرست\)/u);
  await assert.rejects(press('[برو](#نیست)'), /Link target not found/u);
  await assert.rejects(press('[برو](#نام)\n\n<a id="نام"></a>\n\nمتن.\n\n## تیتر دو'), /before a heading/u);
});
test('the questions keep their order at any column width and the last link stays last', () => {
  const first = 'از کجا معلومه ادامه یه جمله چیه؟', second = 'چرا «دلم تنگ شده» شبیه «جات خالیه» می‌شه؟';
  const one = `<tr><td align="right" width="960"><b><a href="#فصل-یک">فصل یک</a></b><br><sub>${first}</sub></td></tr>`;
  const two = `<tr><td><b><a href="#فصل-دو">فصل دو</a></b><br><sub>${second}</sub></td></tr>`;
  const tail = '# فصل دو\n\n## پروژه\n\n[پایان](https://example.org)';
  const headings = { first: 'مقدمه', contents: 'فهرست' };
  for (const [rows, expected] of [[one + two, [first, second]], [two + one, [second, first]]]) {
    const input = page(tail).replace('<tr><td>فهرست</td></tr>', rows);
    const questions = [];
    const text = onePage(input, headings, questions);
    assert.deepEqual(questions, expected);
    assert.ok(text.trimEnd().endsWith(`# فصل یک\n\n${tail}`));
    assert.throws(() => onePage(input.replace(first, ''), headings), /question/u);
  }
});

test('the file, folder, snippet and cross-volume links use the same revision', async () => {
  const sha = '7'.repeat(40), base = 'https://github.com/reader/books';
  const file = 'book/README.md', outDir = join(root, 'proof');
  const body = '[کد](code/) [کتاب](../other.md#intro)\n\n```python\nprint(1)\nprint(2)\n```\n\n<!-- src: code/demo.py -->\n```python\nrun()\n```';
  const lines = page(body).split('\n').indexOf('print(1)') + 1;
  mkdirSync(join(root, 'book/code'));
  writeFileSync(join(root, 'book/code/demo.py'), 'run()');
  writeFileSync(join(root, file), page(body));
  const repositoryBlob = sourceRoot({ GITHUB_REPOSITORY: 'reader/books', GITHUB_SHA: sha });
  await buildSource({ root, file, outDir, repositoryBlob, change: (s) => s });
  const text = readFileSync(join(outDir, 'book.md'), 'utf8');
  for (const target of [`tree/${sha}/book/code`, `blob/${sha}/book/code/demo.py`, `blob/${sha}/other.md#intro`, `blob/${sha}/${file}?plain=1#L${lines}-L${lines + 1}`]) assert.ok(text.includes(`${base}/${target}`), target);
  assert.equal(sourceRoot({ RELEASE_VERSION: 'v2.0.0' }), 'https://github.com/3lf/llm-for-humans/blob/v2.0.0');
  assert.equal(sourceRoot({ RELEASE_VERSION: 'v2.0.0', GITHUB_REPOSITORY: 'reader/books', GITHUB_SHA: sha }), 'https://github.com/3lf/llm-for-humans/blob/v2.0.0');
  assert.equal(sourceRoot({}), 'https://github.com/3lf/llm-for-humans/blob/main');
  assert.throws(() => sourceRoot({ GITHUB_REPOSITORY: 'reader/books', GITHUB_SHA: 'main' }));
});
test('parts for the web go away, and an open one stops the build', async () => {
  const [open, close] = ['<!-- web-only:start -->', '<!-- web-only:end -->'];
  assert.doesNotMatch(await press(`${open}\nوب\n${close}\n\nمتن.`), /وب/u);
  await assert.rejects(press(`${open}\nوب\n\nمتن.`), /web-only/u);
  await assert.rejects(press(`${open}\nوب\n\nمتن.\n\n${open}\nوب\n${close}`), /web-only/u);
});
test('a local diagram needs both dimensions for stable links', () => {
  const file = join(root, 'book/dimensions.md');
  const check = (dimensions) => {
    writeFileSync(file, page(`<img alt="شکل" ${dimensions} src="../images/figure.webp">`));
    return lint(file).filter((entry) => entry.level === 'error').map((entry) => entry.message);
  };
  assert.deepEqual(check('height="540" width="720"'), []);
  assert.deepEqual(check("width='720' height='540'"), []);
  for (const dimensions of ['', 'width="720"', 'height="540"', 'width="0" height="540"']) {
    assert.match(check(dimensions).join(), /width and height/u);
  }
});

test('lint accepts a link or a unique icon ID on each page', () => {
  const check = (body) => { const file = join(root, 'book/icon.md'); writeFileSync(file, page(body)); return lint(file).filter((f) => /an icon needs/u.test(f.message)).length; };
  const icon = '<img src="../images/ui/tip.svg" width="36" height="36" alt="">';
  assert.equal(check(`نکته ${icon} مهم`), 1);
  assert.equal(check(`<picture>${icon}</picture>`), 1);
  assert.equal(check(`<a id="">${icon}</a>`), 1);
  assert.equal(check(`نکته <a id="ico1">${icon}</a> و <a href="#فصل-یک">${icon} لینک</a>`), 0);
  assert.throws(() => check(`<a id="ico1">${icon}</a><a id="ico1">${icon}</a>`), /duplicate anchor/u);
});

test('lint finds a dead link, and leaves text with its own direction alone', () => {
  const check = (body) => { const file = join(root, 'book/lint.md'); writeFileSync(file, page(body)); return lint(file).filter((f) => f.level === 'error').map((f) => f.message); };
  assert.deepEqual(check('از <code dir="ltr">-2</code> تا ۲، و <span dir="ltr">3.8 Flash</span>.'), []);
  assert.equal(check('<p><a href="#نیست">برو</a></p>').length, 1);
  assert.equal(check('عدد -2 بده.').length, 1);
  const badge = '<a id="ico1"><img src="../images/ui/tip.svg" alt=""></a>';
  assert.doesNotMatch(check(`## ${badge} تیتر`).join(), /no HTML/u);
  assert.match(check(`## ${badge} <a id="ico2">تیتر</a>`).join(), /no HTML/u);
  assert.match(check(`## ${badge} تیتر\n\n[برو](#ico1)`).join(), /permanent anchor/u);
  writeFileSync(join(root, 'images/heavy.webp'), Buffer.alloc(6e6));
  assert.match(check('<p align="center"><img src="../images/heavy.webp" alt="شکل"></p>').join(), /6\.0 MB/u);
});
test('the heading must exist in the file that the link names', () => {
  const title = '## آزمون 🅰️';
  writeFileSync(join(root, 'book/first.md'), page(title));
  writeFileSync(join(root, 'book/second.md'), page('## نتیجه'));
  const file = join(root, 'book/links.md');
  const check = (url) => {
    writeFileSync(file, page(`${title}\n\n[برو](${url})\n\n<p><a href="${url}">برو</a></p>`));
    return lint(file).filter((f) => f.level === 'error').length;
  };
  assert.equal(check('first.md#آزمون-🅰️'), 0);
  assert.equal(check('second.md#آزمون-🅰️'), 2);
});

test('a book needs all its parts, in order, within the byte limit', () => {
  const file = join(root, 'basics/README.md');
  const copy = (name) => cpSync(join(repo, 'basics', name), join(root, 'basics', name));
  copy('README.md');
  for (let i = 1; i < 9; i++) copy(`part-0${i}.md`);
  assert.throws(() => readBook(file), /part-09/u);
  copy('part-09.md');
  const path = join(root, 'basics/part-01.md'), source = readFileSync(path, 'utf8');
  writeFileSync(path, source.replace('فصل ۱ از ۳۰', 'فصل ۲ از ۳۰'));
  assert.throws(() => readBook(file), /expected فصل ۱/u);
  writeFileSync(path, source.replace('فصل ۱ از ۳۰', 'ا'.repeat(150_000)));
  assert.throws(() => readBook(file), /300000 bytes/u);
  writeFileSync(path, source);
  writeFileSync(file, readFileSync(file, 'utf8').replace(/(<td width="1000"><b><a href=")part-01/u, '$1part-02'));
  assert.throws(() => readBook(file), /order/u);
});

test('a link in a chapter goes to the new contents, but the web still needs the original ID', () => {
  const folder = join(root, 'links'), file = 'basics/README.md';
  for (const path of sourceFiles(join(repo, file))) cpSync(path, join(folder, 'basics', basename(path)));
  const intro = join(folder, file), part = join(folder, 'basics/part-01.md'), body = readFileSync(part, 'utf8');
  const merge = () => onePage(joinParts(folder, file, 'https://example.org/blob/v1'), { first: 'مقدمه', contents: 'فهرست مطالب' });
  writeFileSync(intro, readFileSync(intro, 'utf8').replace('# مقدمه 📚', '# مقدمه 📚\n\n[فهرست](#فهرست-مطالب-) و [توکن](part-01.md#۱-توکن-token-آجرهای-سازنده-)'));
  const back = (url) => writeFileSync(part, body.replace(/^(# .+)$/mu, `$1\n\n[برگشت](${url}) و [شروع](README.md#مقدمه-)`));
  back('README.md#فهرست-مطالب-');
  const text = merge().replace(/\]\(#[^)]+\)/gu, (link) => decodeURI(link));
  assert.ok(text.includes('[فهرست](#فهرست-مطالب) و [توکن](#۱-توکن-token-آجرهای-سازنده-)'));
  assert.ok(text.includes('[برگشت](#فهرست-مطالب) و [شروع](#مقدمه-)'));
  assert.match(text, /^# فهرست مطالب$/mu);
  for (const url of ['README.md#فهرست-مطالب', 'part-02.md#فهرست-مطالب-']) {
    back(url);
    assert.throws(merge, /Link target not found/u);
  }
});

test('an ID that changes in print needs a stable alias', () => {
  const pages = readBook(join(repo, 'engineering/README.md'));
  const target = pages.find((p) => p.ids.has('trouble-10') && p.chapters.some((name) => name.startsWith('فصل-۱۰-')));
  assert.equal(target.ids.get('trouble-10'), 'trouble-10');
  assert.equal(target.ids.get('کجا-می‌شکنه'), null);
  assert.equal(pages[0].ids.get('کجا-می‌شکنه'), null);
});

test('each part has links to its neighbours and the contents at both ends', () => {
  for (const book of ['basics', 'engineering']) {
    const files = sourceFiles(join(repo, book, 'README.md'));
    for (const [i, path] of files.entries()) {
      if (!i) continue;
      const blocks = readFileSync(path, 'utf8').trim().split('\n\n');
      for (const bar of [blocks[1], blocks.at(-2)]) {
        assert.match(bar, /^<!-- web-only:start -->\n.*\n<!-- web-only:end -->$/u);
        const links = [...bar.matchAll(/href="([^"#]+)(#[^"]+)?"/gu)];
        assert.deepEqual(links.map((m) => m[1]), [files[i - 1], files[0], files[i + 1] ?? files[0]].map((f) => basename(f)));
        assert.match(links[1][2], /^#فهرست-مطالب/u);
      }
    }
  }
});

test('the PDF merge keeps code lines, part links and all chapter questions', () => {
  const blob = 'https://example.org/blob/v1';
  for (const [book, count] of [['basics', 30], ['engineering', 30]]) {
    const merged = joinParts(repo, `${book}/README.md`, blob);
    assert.doesNotMatch(merged, /<a id="ico[0-9]+"/u);
    const questions = [];
    const result = onePage(merged, volumes[book].page, questions);
    assert.equal(questions.length, count);
    assert.doesNotMatch(result, /\]\(part-\d+\.md#|web-only:/u);
    assert.match(result, /\]\(\.\.\/(basics|engineering)\/part-\d+\.md#/u);
    const ranges = [...result.matchAll(/\/(\w+\/(?:part-\d+|README)\.md)\?plain=1#L(\d+)-L(\d+)/gu)];
    assert.ok(ranges.length);
    for (const [, path, from, to] of ranges) {
      const lines = readFileSync(join(repo, path), 'utf8').split('\n');
      assert.match(lines[from - 2], /^```(python|bash|powershell|json)$/u);
      assert.equal(lines[to], '```');
    }
    if (book === 'engineering') assert.match(result, /\]\(#trouble-10\)/u);
  }
});

test('both volumes start with the introduction and end with the same page', () => {
  for (const { book, page } of Object.values(volumes)) {
    const text = onePage(joinParts(repo, `${book}/README.md`, 'https://example.org/blob/v1'), page);
    const titles = [...text.matchAll(/^# (.+)$/gmu)].map((m) => cleanTitle(m[1]));
    assert.deepEqual([...titles.slice(0, 2), titles.at(-1)], ['مقدمه', 'فهرست مطالب', 'کمک کردن به این پروژه!']);
  }
});

for (const file of ['README.md', 'basics/README.md', 'engineering/README.md']) {
  test(`${file} has no error`, () => assert.deepEqual(lint(join(repo, file)).filter((f) => f.level === 'error'), []));
}
