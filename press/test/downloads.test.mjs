import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { checkMenu, latest } from '../downloads.mjs';
import { volumes } from '../volumes.mjs';

const read = file => readFileSync(new URL('../../' + file, import.meta.url), 'utf8');
const front = read('README.md');
const pending = 'فایل‌های این ویرایش هنوز منتشر نشدن';

for (const { book, number, stem } of Object.values(volumes)) {
  const page = read(book + '/README.md');
  const pdf = latest + stem + '.pdf', print = latest + stem + '-print.pdf';
  const epub = latest + stem + '.epub', images = latest + stem + '-images.epub';

  test(`Both menus for ${book} link to each public file.`, () => {
    assert.equal(checkMenu(front, page, number), pdf);
    for (const url of [pdf, print, epub, ...(number === 2 ? [images] : [])]) {
      assert.throws(() => checkMenu(front.replaceAll(url, ''), page, number), /Check/u);
      assert.throws(() => checkMenu(front, page.replaceAll(url, ''), number), /Check/u);
    }
    function checkSwap(a, b) {
      const swap = text => text.replaceAll(a, 'SWAP').replaceAll(b, a).replaceAll('SWAP', b);
      assert.throws(() => checkMenu(swap(front), page, number), /Check/u);
      assert.throws(() => checkMenu(front, swap(page), number), /Check/u);
    }
    checkSwap(pdf, print);
    if (number === 2) checkSwap(epub, images);
    assert.throws(() => checkMenu(front, page + `<a href="${latest}other.epub">EPUB</a>`, number), /Unexpected/u);
  });

  test(`The tag must not show a pending notice for ${book}.`, () => {
    assert.throws(() => checkMenu(front.replaceAll('<details', '<!-- <details').replaceAll('</details>', '</details> -->'), page, number), /once/u);
    assert.throws(() => checkMenu(front + pending, page, number), /preview/u);
    assert.throws(() => checkMenu(front, page + pending, number), /preview/u);
    assert.throws(() => checkMenu(front.replaceAll(latest, ''), page.replaceAll(latest, ''), number), /Check/u);
    assert.throws(() => checkMenu(front, page.replace('web-only:start', ''), number), /Check/u);
    assert.throws(() => checkMenu(front.replaceAll('/releases/latest"', '"'), page, number), /archive/u);
    assert.throws(() => checkMenu(front + `<a id="pdf-${number}"></a>`, page, number), /once/u);
  });
}
