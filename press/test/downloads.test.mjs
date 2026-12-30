import assert from 'node:assert/strict';
import { test } from 'node:test';
import { checkMenu, latest } from '../downloads.mjs';

const one = 'llm-for-humans-book', two = 'llm-engineering-for-humans-book';
const link = name => `<a href="${latest}${name}">Download</a>`;

test('the preview keeps the previous edition separate from both new volumes', () => {
  const pending = 'هنوز منتشر نشدن';
  const old = '<a href="https://github.com/3lf/llm-for-humans/releases/tag/v1.1.0">PDF</a>';
  const front = `<details><summary><a id="pdf-1"></a>جلد اول</summary>${pending}${old}</details>
    <details><summary><a id="pdf-2"></a>جلد دوم</summary>${pending}</details>`;
  const notice = n => `<!-- web-only:start -->
<sub><a id="release-${n}"></a>فایل‌های این ویرایش ${pending}. ${n === 1 ? old : ''}</sub>
<!-- web-only:end -->`;
  const first = notice(1), second = notice(2);
  assert.equal(checkMenu(front, first, 1), '#release-1');
  assert.equal(checkMenu(front, second, 2), '#release-2');
  assert.throws(() => checkMenu(front.replace('pdf-2', 'pdf-1'), first, 1), /once/u);
  assert.throws(() => checkMenu(front, second + link(two + '.pdf'), 2), /Unexpected download/u);
  assert.throws(() => checkMenu(front.replace('v1.1.0', 'latest'), first, 1), /previous edition/u);
  assert.throws(() => checkMenu(front, first.replace(old, ''), 1), /previous edition/u);
  for (const page of [first, second + second, second.replace('web-only:start', ''), second.replace(pending, '')]) {
    assert.throws(() => checkMenu(front, page, 2), /release-2/u);
  }
});

test('the published menu includes each file of the correct volume', () => {
  const home = `<details><summary><a id="pdf-2"></a>جلد دوم</summary>`;
  const print = link(two + '-print.pdf'), images = link(two + '-images.epub');
  const menu = home + link(two + '.pdf') + print + link(two + '.epub') + images + '</details>';
  assert.equal(checkMenu(menu, print, 2), latest + two + '.pdf');
  assert.throws(() => checkMenu(menu.replace(images, ''), print, 2), /Missing .*images/u);
  assert.throws(() => checkMenu(menu, print + link(one + '.epub'), 2), /Unexpected download/u);
});
