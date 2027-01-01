import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { checkDownloads, checkSize, designBooks, latest } from '../downloads.mjs';
import { volumes } from '../volumes.mjs';

const read = file => readFileSync(new URL('../../' + file, import.meta.url), 'utf8');
const front = read('README.md'), designs = designBooks(read('images/front/source/design.html'));
const pending = 'فایل‌های این ویرایش هنوز منتشر نشدن';

test('Only the books in the design supply sizes. Round to the nearest half MB.', () => {
  assert.equal(designs.length, Object.keys(volumes).length);
  checkSize('print.pdf', 9_169_208, '۹ مگابایت');
  assert.throws(() => checkSize('print.pdf', 9_169_208, '۱۰ مگابایت'), /print\.pdf/u);
  checkSize('book.epub', 13_250_000, '۱۳٫۵ مگابایت');
});

test('A size near a limit has the same number on a Mac and on GitHub.', () => {
  for (const bytes of [17_525_000, 17_775_000]) checkSize('print.pdf', bytes, '۱۷٫۵ مگابایت');
  assert.throws(() => checkSize('print.pdf', 17_775_000, '۱۷ مگابایت'), /۱۸ مگابایت/u);
  assert.throws(() => checkSize('print.pdf', 17_525_000, '۱۸ مگابایت'), /۱۷٫۵ مگابایت/u);
});

for (const spec of Object.values(volumes)) {
  const { book, number, stem } = spec;
  const page = read(book + '/README.md'), path = book + '/download.md', downloads = read(path);
  const pdf = latest + stem + '.pdf', print = latest + stem + '-print.pdf';
  const epub = latest + stem + '.epub', images = latest + stem + '-images.epub';
  const check = (home = front, index = page, files = downloads) =>
    checkDownloads(home, index, files, spec, designs[number - 1]);

  test(`The cover and text open ${path} without a jump.`, () => {
    assert.equal(check(), pdf);
    assert.doesNotMatch(downloads, /<a [^>]*href="[^"]+"[^>]*><img [^>]*-title\.webp/u);
    assert.ok(downloads.includes('<a href="README.md">مطالعهٔ آنلاین</a>'));
    if (spec.imageFormulas) assert.match(downloads, /اگه فرمول‌ها رو درست نمی‌بینی[^<]+<\/sub><\/p>\s*<\/details>/u);
    assert.throws(() => check(front.replace(path, `#pdf-${number}`)), /button/u);
    assert.throws(() => check(front.replace(path, number === 1 ? 'engineering/download.md' : 'basics/download.md')), /button/u);
    assert.throws(() => check(front.replace(`href="${path}">دانلود`, 'href="README.md">دانلود')), /button/u);
    assert.throws(() => check(front + `<a id="pdf-${number}"></a>`), /once/u);
  });

  test(`Every button and text link in ${path} downloads the correct edition.`, () => {
    for (const url of [pdf, print, epub, ...(number === 2 ? [images] : [])]) {
      assert.throws(() => check(front, page.replaceAll(url, '')), /Check/u);
      assert.throws(() => check(front, page, downloads.replace(url, '')), /Check/u);
      const last = downloads.lastIndexOf(url);
      assert.throws(() => check(front, page, downloads.slice(0, last) + downloads.slice(last + url.length)), /Check/u);
    }
    function checkSwap(a, b) {
      const swap = text => text.replaceAll(a, 'SWAP').replaceAll(b, a).replaceAll('SWAP', b);
      assert.throws(() => check(front, page, swap(downloads)), /Check/u);
      assert.throws(() => check(front, swap(page)), /Check/u);
    }
    checkSwap(pdf, print);
    if (number === 2) checkSwap(epub, images);
    const card = `download-${number}-pdf.webp`;
    assert.throws(() => check(front, page, downloads.replace(card, 'wrong.webp')), /Check/u);
    assert.throws(() => check(front, page, downloads.replaceAll(designs[number - 1].size, '۰ مگابایت')), /Check/u);
    assert.throws(() => check(front, page, downloads + `<a href="${latest}other.epub">EPUB</a>`), /Unexpected/u);
  });

  test(`Keep the release links for ${book} visible at the tag.`, () => {
    assert.throws(() => check(front + pending), /preview/u);
    assert.throws(() => check(front, page + pending), /preview/u);
    assert.throws(() => check(front, page, downloads + pending), /preview/u);
    assert.throws(() => check(front, page.replace('web-only:start', '')), /Check/u);
    assert.throws(() => check(front, page, downloads.replaceAll('/releases/latest"', '"')), /archive/u);
    assert.throws(() => check(front, page, downloads.replace('<details', '<!-- <details').replace('</details>', '</details> -->')), /Check/u);
  });
}
