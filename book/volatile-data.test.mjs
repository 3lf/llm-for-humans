import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  extractContextWindowCells,
  fullCalendarMonthsBetween,
  readerVisibleSnapshotLabel,
  validateVolatileData,
} from './volatile-data.mjs';

const bookDirectory = path.dirname(fileURLToPath(import.meta.url));
const readme = fs.readFileSync(path.join(bookDirectory, '..', 'README.md'), 'utf8');
const juneSnapshot = '<!-- volatile-data-reviewed: 2026-06 -->\n'
  + 'خرداد ۱۴۰۵ (ژوئن ۲۰۲۶)\n'.repeat(6)
  + '| مدل | پنجره کانتکست |\n'
  + '| :--- | :--- |\n'
  + '| مدل نمونه | 262K توکن |\n\n'
  + '| مدل | ورودی (هر 1M توکن) | خروجی (هر 1M توکن) |\n'
  + '|---|---|---|\n'
  + '| مدل نمونه | $1.00 | $5.00 |\n'
  + '| مدل [Gemini 4 Neon](price)<br>۴ تیر ۱۴۰۵ | $3.00 | $15.00 |\n\n'
  + '| مدل | ارائه‌دهنده | نوع | کانتکست | ورودی و خروجی | نکته کلیدی |\n'
  + '|---|---|---|---|---|---|\n'
  + '| مدل نمونه | Google | بسته | 1M | متن | نمونه |\n'
  + '| مدل [Gemini 4 Neon](model) | Google | بسته | 1M | متن | (۴ تیر ۱۴۰۵) |\n';

test('both Neon rows need the same valid date, independently of the general review', () => {
  const check = (source) => validateVolatileData(source, new Date('2026-08-24T00:00:00Z'));
  assert.doesNotThrow(() => check(juneSnapshot.replaceAll('۴ تیر', '۵ تیر').replaceAll('\n', '\r\n')));
  assert.throws(() => check(juneSnapshot.replace('۴ تیر', '۵ تیر')), /review dates differ/u);
  assert.throws(() => check(juneSnapshot.replaceAll('۴ تیر', '۳۲ تیر')), /Invalid Gemini 4 Neon date/u);
  assert.throws(() => check(juneSnapshot.replaceAll('۴ تیر ۱۴۰۵', '')), /one Gemini 4 Neon date/u);
  for (const key of ['price', 'model']) {
    const removed = juneSnapshot.split('\n').filter((line) => !line.includes(`(${key})`)).join('\n');
    assert.throws(() => check(removed), /one Gemini 4 Neon row/u);
  }
  assert.throws(() => check(juneSnapshot.replace(' | $15.00', '')), /Expected 3 columns/u);
  assert.throws(() => check(juneSnapshot.replace(' | Google', '')), /Expected 6 columns/u);
});

test('the README marker agrees with all six reader-visible snapshot dates', () => {
  const [, yearText, monthText] = readme.match(/<!-- volatile-data-reviewed: (\d{4})-(\d{2}) -->/u);
  const reviewedMonth = { year: Number(yearText), month: Number(monthText) };
  const twoMonthsLater = new Date(Date.UTC(reviewedMonth.year, reviewedMonth.month + 1, 1));
  assert.deepEqual(validateVolatileData(readme, twoMonthsLater), {
    reviewedMonth,
    ageInMonths: 2,
    expectedLabel: readerVisibleSnapshotLabel(reviewedMonth),
  });
});

test('four calendar months old is still accepted', () => {
  assert.equal(
    validateVolatileData(juneSnapshot, new Date('2026-10-31T23:59:59Z')).ageInMonths,
    4,
  );
});

test('five calendar months old is rejected at the next month boundary', () => {
  assert.throws(
    () => validateVolatileData(juneSnapshot, new Date('2026-11-01T00:00:00Z')),
    /5 full calendar months old/,
  );
});

test('the age calculation depends only on injected calendar months', () => {
  assert.equal(
    fullCalendarMonthsBetween({ year: 2026, month: 6 }, new Date('2026-10-01T00:00:00Z')),
    4,
  );
});

test('a mismatched reader-visible date is rejected', () => {
  assert.throws(
    () => validateVolatileData(juneSnapshot.replace('خرداد', 'تیر'), new Date('2026-08-24T00:00:00Z')),
    /all 6 reader-visible snapshot dates/,
  );
});

test('a mismatched sixth snapshot date is rejected', () => {
  const labels = juneSnapshot.split('خرداد ۱۴۰۵ (ژوئن ۲۰۲۶)');
  const mismatched = labels.slice(0, 6).join('خرداد ۱۴۰۵ (ژوئن ۲۰۲۶)')
    + 'تیر ۱۴۰۵ (ژوئن ۲۰۲۶)' + labels[6];
  assert.throws(
    () => validateVolatileData(mismatched, new Date('2026-08-24T00:00:00Z')),
    /all 6 reader-visible snapshot dates/,
  );
});

test('an extra snapshot date cannot hide a mismatched label', () => {
  assert.throws(
    () => validateVolatileData(`${juneSnapshot}تیر ۱۴۰۵ (ژوئن ۲۰۲۶)\n`, new Date('2026-08-24T00:00:00Z')),
    /all 6 reader-visible snapshot dates/,
  );
});

test('a missing marker is rejected', () => {
  assert.throws(
    () => validateVolatileData(juneSnapshot.replace('<!-- volatile-data-reviewed: 2026-06 -->\n', ''), new Date('2026-08-24T00:00:00Z')),
    /found 0/,
  );
});

test('duplicate markers are rejected', () => {
  assert.throws(
    () => validateVolatileData(`<!-- volatile-data-reviewed: 2026-06 -->\n${juneSnapshot}`, new Date('2026-08-24T00:00:00Z')),
    /found 2/,
  );
});

test('an invalid marker month is rejected', () => {
  assert.throws(
    () => validateVolatileData(juneSnapshot.replace('2026-06', '2026-13'), new Date('2026-08-24T00:00:00Z')),
    /Invalid volatile-data month/,
  );
});

test('a future marker month is rejected', () => {
  assert.throws(
    () => validateVolatileData(juneSnapshot.replace('2026-06', '2026-09'), new Date('2026-08-24T00:00:00Z')),
    /cannot be in the future/,
  );
});

test('context-window qualifiers must live in the table note', () => {
  assert.throws(
    () => validateVolatileData(juneSnapshot.replace('262K توکن', 'حدود 262K توکن'), new Date('2026-08-24T00:00:00Z')),
    /Move context-window qualifiers to the table note/,
  );
});

test('context-window cells are extracted from the snapshot table', () => {
  assert.deepEqual(extractContextWindowCells(readme), [
    '1M توکن',
    '1M توکن',
    '1M توکن',
    '10M توکن',
    '1M توکن',
    '262K توکن',
  ]);
});

test('reader-visible labels are derived from the marker month', () => {
  assert.equal(
    readerVisibleSnapshotLabel({ year: 2026, month: 6 }),
    'خرداد ۱۴۰۵ (ژوئن ۲۰۲۶)',
  );
});
