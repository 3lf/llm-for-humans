import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { isValidJalaaliDate, toGregorian, toJalaali } from 'jalaali-js';
import { MODEL_TABLE_HEADER, snapshotRows } from './source-contracts.mjs';

const MARKER_PATTERN = /<!-- volatile-data-reviewed: (\d{4})-(\d{2}) -->/g;
const PERSIAN_MONTHS = [
  'فروردین', 'اردیبهشت', 'خرداد', 'تیر', 'مرداد', 'شهریور',
  'مهر', 'آبان', 'آذر', 'دی', 'بهمن', 'اسفند',
];
const GREGORIAN_MONTHS = [
  'ژانویه', 'فوریه', 'مارس', 'آوریل', 'مه', 'ژوئن',
  'ژوئیه', 'اوت', 'سپتامبر', 'اکتبر', 'نوامبر', 'دسامبر',
];
const SNAPSHOT_LABEL_PATTERN = new RegExp(
  `(?:${PERSIAN_MONTHS.join('|')}) [۰-۹]{4} \\((?:${GREGORIAN_MONTHS.join('|')}) [۰-۹]{4}\\)`,
  'gu',
);
export const CONTEXT_TABLE_HEADER = '| مدل | پنجره کانتکست |';
const PRICE_TABLE_HEADER = '| مدل | ورودی (هر 1M توکن) | خروجی (هر 1M توکن) |';
const ROW_DATE = new RegExp(`(?<![۰-۹])([۰-۹]{1,2}) (${PERSIAN_MONTHS.join('|')}) ([۰-۹]{4})(?![۰-۹])`, 'gu');
const CONTEXT_QUALIFIER_PATTERN = /(?:^|\s)(?:حدود|تا)(?:\s|$)/u;

function toPersianDigits(value) {
  return String(value).replace(/\d/g, (digit) => '۰۱۲۳۴۵۶۷۸۹'[Number(digit)]);
}

export function fullCalendarMonthsBetween(reviewedMonth, now) {
  // The workflow runs well after midnight UTC. UTC keeps the calculation
  // deterministic across developer machines without creating a practical
  // Iran-time boundary gap for the scheduled check.
  const reviewedIndex = reviewedMonth.year * 12 + reviewedMonth.month - 1;
  const currentIndex = now.getUTCFullYear() * 12 + now.getUTCMonth();
  return currentIndex - reviewedIndex;
}

export function extractContextWindowCells(source) {
  return snapshotRows(source, CONTEXT_TABLE_HEADER).map(([model, context]) => {
    if (!context) throw new Error(`Missing context window for ${model}.`);
    return context;
  });
}

function checkSharedWindows(source) {
  const details = new Map(snapshotRows(source, MODEL_TABLE_HEADER).map((row) => [row[0], row[3]]));
  for (const [label, cell] of snapshotRows(source, CONTEXT_TABLE_HEADER)) {
    const model = label.replace(/ \([^)]+\)$/u, '');
    // The short table shares a single row for Claude Opus and Sonnet.
    // Match exact variants only: a family name need not describe each model.
    const names = model.startsWith('مدل Claude ')
      ? model.slice('مدل Claude '.length).split(' / ').map((name) => `مدل Claude ${name}`)
      : [model];
    for (const name of names) {
      const detailed = details.get(name);
      if (detailed !== undefined && cell !== `${detailed} توکن`) {
        throw new Error(`Context window mismatch for ${name}: summary ${cell}, details ${detailed}.`);
      }
    }
  }
}

function neonReviewDate(source, header, now) {
  const rows = snapshotRows(source, header).filter(([model]) => model.includes('[Gemini 4 Neon]'));
  if (rows.length !== 1) throw new Error(`Expected one Gemini 4 Neon row in ${header}`);
  const dates = [...rows[0].join('|').matchAll(ROW_DATE)];
  if (dates.length !== 1) throw new Error(`Expected one Gemini 4 Neon date in ${header}`);
  const [[date, day, month, year]] = dates;
  const number = (value) => Number(value.replace(/[۰-۹]/gu, (digit) => '۰۱۲۳۴۵۶۷۸۹'.indexOf(digit)));
  const parts = [number(year), PERSIAN_MONTHS.indexOf(month) + 1, number(day)];
  if (!isValidJalaaliDate(...parts)) {
    throw new Error(`Invalid Gemini 4 Neon date: ${date}`);
  }
  const { gy, gm, gd } = toGregorian(...parts);
  if (Date.UTC(gy, gm - 1, gd) > now.getTime()) {
    throw new Error(`Gemini 4 Neon review date cannot be in the future: ${date}`);
  }
  if (fullCalendarMonthsBetween({ year: gy, month: gm }, now) > 4) {
    throw new Error(`Gemini 4 Neon review date is more than 4 calendar months old: ${date}`);
  }
  return date;
}

export function readerVisibleSnapshotLabel({ year, month }) {
  const { jy, jm } = toJalaali(year, month, 15);
  return `${PERSIAN_MONTHS[jm - 1]} ${toPersianDigits(jy)} (${GREGORIAN_MONTHS[month - 1]} ${toPersianDigits(year)})`;
}

export function validateVolatileData(source, now = new Date()) {
  const markers = [...source.matchAll(MARKER_PATTERN)];
  if (markers.length !== 1) {
    throw new Error(`Expected exactly one volatile-data marker; found ${markers.length}.`);
  }

  const year = Number(markers[0][1]);
  const month = Number(markers[0][2]);
  if (month < 1 || month > 12) {
    throw new Error(`Invalid volatile-data month: ${markers[0][1]}-${markers[0][2]}.`);
  }

  const reviewedMonth = { year, month };
  const ageInMonths = fullCalendarMonthsBetween(reviewedMonth, now);
  if (ageInMonths < 0) {
    throw new Error('The volatile-data review month cannot be in the future.');
  }
  if (ageInMonths > 4) {
    throw new Error(`Volatile data is ${ageInMonths} full calendar months old; refresh it before it exceeds 4 months.`);
  }

  const expectedLabel = readerVisibleSnapshotLabel(reviewedMonth);
  const visible = source.replace(/<!--[\s\S]*?-->/gu, '');
  const visibleLabels = [...visible.matchAll(SNAPSHOT_LABEL_PATTERN)].map(([label]) => label);
  const visibleOccurrences = visibleLabels.filter((label) => label === expectedLabel).length;
  if (visibleLabels.length !== 6 || visibleOccurrences !== 6) {
    throw new Error(`Expected all 6 reader-visible snapshot dates to be "${expectedLabel}"; found ${visibleOccurrences}/${visibleLabels.length}.`);
  }
  if (neonReviewDate(visible, PRICE_TABLE_HEADER, now) !== neonReviewDate(visible, MODEL_TABLE_HEADER, now)) {
    throw new Error('Gemini 4 Neon review dates differ between prices and model details.');
  }

  const qualifiedContextCells = extractContextWindowCells(visible)
    .filter((cell) => CONTEXT_QUALIFIER_PATTERN.test(cell));
  if (qualifiedContextCells.length > 0) {
    throw new Error(`Move context-window qualifiers to the table note: ${qualifiedContextCells.join(', ')}.`);
  }
  checkSharedWindows(visible);

  return { reviewedMonth, ageInMonths, expectedLabel };
}

function runCli() {
  const sourcePath = process.argv[2];
  if (!sourcePath || process.argv.length !== 3) {
    throw new Error('Usage: node book/volatile-data.mjs README.md');
  }

  const source = fs.readFileSync(sourcePath, 'utf8');
  const result = validateVolatileData(source);
  console.log(`Volatile data is current: ${result.expectedLabel} (${result.ageInMonths} calendar months old).`);
}

const isDirectRun = process.argv[1]
  && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isDirectRun) {
  try {
    runCli();
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
