import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import test from 'node:test';
import { portable, volumeFiles } from '../content.mjs';
import { epubVariants, volumes } from '../volumes.mjs';

test('the study index resolves both links in all glossary rows and keeps chapter numbers', () => {
  const result = execFileSync(process.execPath, [join(import.meta.dirname, '../content.mjs'), 'study'], { encoding: 'utf8' });
  const rows = [...result.matchAll(/\[توضیح\]\(([^)]+)\) \| \[مثال\]\(([^)]+)\)/gu)];
  for (const [book, total, shared] of [['basics', 84, 35], ['engineering', 247, 103]]) {
    const entries = rows.filter(([, href]) => href.startsWith(book + '/'));
    assert.equal(entries.length, total);
    assert.equal(entries.filter(([, explanation, example]) => explanation === example).length, shared);
  }
  assert.ok(result.includes('[تمرین ۲۸](basics/part-09.md#b28-try)'));
  assert.ok(!result.includes('[تمرین ۲۷]'));
});

test('chapter references use portable paths and each book declares its own formats', () => {
  assert.equal(portable('basics\\part-01.md'), 'basics/part-01.md');
  assert.equal(portable('basics/part-01.md'), 'basics/part-01.md');
  assert.deepEqual(volumeFiles('engineering').slice(0, 2), ['engineering/README.md', 'engineering/part-01.md']);
  assert.deepEqual(epubVariants(volumes.basics).map(v => v.math), ['mathml']);
  assert.deepEqual(epubVariants(volumes.engineering).map(v => v.math), ['mathml', 'image']);
});
