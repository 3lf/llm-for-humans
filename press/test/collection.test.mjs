import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { checkPages } from '../collection.mjs';

test('the collection requires a PDF page for every EPUB section, including the introduction', () => {
  checkPages({ chapters: 3, pages: 3 }, 3);
  for (const pages of [0, 2, 4, undefined]) {
    assert.throws(() => checkPages({ chapters: 3, pages }, 3), /--pages/u);
  }
  assert.throws(() => checkPages({ chapters: 2, pages: 3 }, 3), /--pages/u);
});

test('a different source revision cannot produce a release folder', t => {
  const dir = mkdtempSync(join(tmpdir(), 'collection-'));
  t.after(() => rmSync(dir, { recursive: true }));
  const out = join(dir, 'output');
  assert.throws(() => execFileSync(process.execPath, [join(import.meta.dirname, '../collection.mjs'), '--out', out], {
    env: { ...process.env, GITHUB_SHA: '0'.repeat(40) }, stdio: 'pipe',
  }), /GITHUB_SHA must match HEAD/u);
  assert.equal(existsSync(out), false);
});
