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
  assert.equal(checkMenu(front, pending, 1, one), '../README.md#pdf-1');
  assert.equal(checkMenu(front, pending, 2, two), '../README.md#pdf-2');
  assert.throws(() => checkMenu(front.replace('pdf-2', 'pdf-1'), pending, 1, one), /once/u);
  assert.throws(() => checkMenu(front, pending + link(two + '.pdf'), 2, two), /Unexpected download/u);
  assert.throws(() => checkMenu(front.replace('v1.1.0', 'latest'), pending, 1, one), /previous edition/u);
});

test('the published menu includes each file of the correct volume', () => {
  const home = `<details><summary><a id="pdf-2"></a>جلد دوم</summary>`;
  const print = link(two + '-print.pdf'), images = link(two + '-images.epub');
  const menu = home + link(two + '.pdf') + print + link(two + '.epub') + images + '</details>';
  assert.equal(checkMenu(menu, print, 2, two), latest + two + '.pdf');
  assert.throws(() => checkMenu(menu.replace(images, ''), print, 2, two), /Missing .*images/u);
  assert.throws(() => checkMenu(menu, print + link(one + '.epub'), 2, two), /Unexpected download/u);
});
