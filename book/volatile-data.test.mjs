import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { MODEL_TABLE_HEADER, snapshotRows } from './source-contracts.mjs';
import {
  CONTEXT_TABLE_HEADER,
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
  + '| مدل نمونه | Google | بسته | 262K | متن | نمونه |\n'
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

test('a row date may be today but not tomorrow, even if both dates agree', () => {
  // 4 Tir 1405 is June 25, 2026.
  assert.throws(() => validateVolatileData(juneSnapshot, new Date('2026-06-24T23:59:59Z')), /Neon.*future/u);
  assert.doesNotThrow(() => validateVolatileData(juneSnapshot, new Date('2026-06-25T00:00:00Z')));
});

test('a December Neon update can leave the October snapshot unchanged', () => {
  const october = juneSnapshot.replace('2026-06', '2026-10')
    .replaceAll('خرداد ۱۴۰۵ (ژوئن ۲۰۲۶)', 'مهر ۱۴۰۵ (اکتبر ۲۰۲۶)');
  const check = (source) => validateVolatileData(source, new Date('2026-12-19T00:00:00Z'));
  const today = october.replaceAll('۴ تیر', '۲۸ آذر');
  assert.deepEqual(check(today), {
    reviewedMonth: { year: 2026, month: 10 },
    ageInMonths: 2,
    expectedLabel: 'مهر ۱۴۰۵ (اکتبر ۲۰۲۶)',
  });
  assert.throws(() => check(today.replaceAll('۲۸ آذر', '۲۹ آذر')), /Neon.*future/u);
  assert.throws(() => check(today.replace('۲۸ آذر', '۲۷ آذر')), /review dates differ/u);
});

function checkReadmeTables(source) {
  const [, yearText, monthText] = source.match(/<!-- volatile-data-reviewed: (\d{4})-(\d{2}) -->/u);
  const reviewedMonth = { year: Number(yearText), month: Number(monthText) };
  // Neon can be reviewed on any day the snapshot is valid. The CLI checks today's date.
  const lastValidDay = new Date(Date.UTC(reviewedMonth.year, reviewedMonth.month + 4, 0));
  assert.deepEqual(validateVolatileData(source, lastValidDay), {
    reviewedMonth,
    ageInMonths: 4,
    expectedLabel: readerVisibleSnapshotLabel(reviewedMonth),
  });
}

test('the README marker agrees with all six reader-visible snapshot dates', () => {
  checkReadmeTables(readme);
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

test('dates inside HTML comments are not visible snapshot or model dates', () => {
  const check = (source) => validateVolatileData(source, new Date('2026-08-24T00:00:00Z'));
  const label = 'خرداد ۱۴۰۵ (ژوئن ۲۰۲۶)';
  assert.throws(() => check(juneSnapshot.replace(label, `<!-- ${label} -->`)), /found 5\/5/);
  assert.throws(() => check(juneSnapshot.replace('۴ تیر ۱۴۰۵', '<!-- ۴ تیر ۱۴۰۵ -->')), /one Gemini 4 Neon date/);
  assert.doesNotThrow(() => check(`${juneSnapshot}<!--\n${label}\n-->\n`));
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
  assert.deepEqual(extractContextWindowCells(readme).sort(), [
    '1M توکن',
    '1M توکن',
    '1M توکن',
    '10M توکن',
    '1M توکن',
    '262K توکن',
  ].sort());
});

for (const name of ['مدل DeepSeek V4 Pro', 'مدل Qwen3.8-27B']) {
  test(`both README tables name ${name} and reject a one-sided window change`, () => {
    const row = (header) => {
      const matches = snapshotRows(readme, header).filter(([model]) => model === name);
      assert.equal(matches.length, 1, `Expected one ${name} row in ${header}`);
      return matches[0];
    };
    const summary = row(CONTEXT_TABLE_HEADER);
    const details = row(MODEL_TABLE_HEADER);
    assert.equal(summary[1], `${details[3]} توکن`);
    const changed = details[3] === '1M' ? '262K' : '1M';
    for (const cells of [summary, details]) {
      const original = cells.join(' | ');
      const mismatch = readme.replace(original, original.replace(details[3], changed));
      assert.throws(() => checkReadmeTables(mismatch), (error) =>
        error.message.includes(`Context window mismatch for ${name}`));
    }
  });
}

test('the two tables agree for matching models, including both names on a shared row', () => {
  const check = (source) => validateVolatileData(source, new Date('2026-08-24T00:00:00Z'));
  const grouped = juneSnapshot
    .replace('مدل نمونه | 262K توکن', 'مدل Claude Opus 5.5 / Sonnet 5.5 (Anthropic) | 262K توکن')
    .replace('| مدل نمونه | Google', '| مدل Claude Opus 5.5 | Anthropic')
    + '| مدل Claude Sonnet 5.5 | Anthropic | بسته | 262K | متن | نمونه |\n';
  assert.doesNotThrow(() => check(grouped));
  for (const model of ['Claude Opus 5.5', 'Claude Sonnet 5.5']) {
    const row = `${model} | Anthropic | بسته | `;
    const mismatch = grouped.replace(`${row}262K`, `${row}1M`);
    assert.throws(() => check(mismatch), (error) =>
      error.message.includes(model) && /262K.*1M/u.test(error.message));
  }
  const family = juneSnapshot.replace('مدل نمونه | Google | بسته | 262K', 'مدل نمونه Pro | Google | بسته | 1M');
  assert.doesNotThrow(() => check(family));
});

test('reader-visible labels are derived from the marker month', () => {
  assert.equal(
    readerVisibleSnapshotLabel({ year: 2026, month: 6 }),
    'خرداد ۱۴۰۵ (ژوئن ۲۰۲۶)',
  );
});

test('an old Neon review date fails even when the general snapshot is fresh', () => {
  const label = readerVisibleSnapshotLabel({ year: 2026, month: 11 });
  const fresh = juneSnapshot.replace('2026-06', '2026-11')
    .replaceAll('خرداد ۱۴۰۵ (ژوئن ۲۰۲۶)', label);
  const now = new Date('2026-11-01T06:17:00Z');
  assert.doesNotThrow(() => validateVolatileData(fresh.replaceAll('۴ تیر', '۴ آبان'), now));
  assert.throws(() => validateVolatileData(fresh, now), /more than 4 calendar months old/u);
});
