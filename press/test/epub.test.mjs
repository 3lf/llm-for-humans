import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { runEpub } from 'readme-press';
import { volumeFiles } from '../content.mjs';
import { books } from '../parts.mjs';
import { volumes } from '../volumes.mjs';

const here = resolve(import.meta.dirname, '..');

test('both EPUBs use every original chapter and appendix, without print inputs', async (t) => {
  const folder = mkdtempSync(join(tmpdir(), 'epub-'));
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  for (const [book, { chapters, appendices }] of books) {
    const files = volumeFiles(book);
    const raw = files.map((file) => readFileSync(resolve(here, '..', file), 'utf8')).join('\n\n');
    const receipt = await runEpub({
      configFile: join(here, book + '.epub.mjs'), out: join(folder, book + '.epub'), sourceCommit: '1'.repeat(40),
    });
    assert.equal(receipt.sourceSha256, createHash('sha256').update(raw).digest('hex'));
    assert.equal(receipt.chapters, chapters + appendices + 1); // Include the introduction.
    assert.equal(receipt.title, volumes[book].title);
    assert.equal(receipt.edition, volumes[book].edition);
    assert.equal(receipt.pages, 0);
  }
});

test('the export command leaves an existing folder intact', (t) => {
  const out = mkdtempSync(join(tmpdir(), 'epub-'));
  t.after(() => rmSync(out, { recursive: true, force: true }));
  assert.throws(() => execFileSync(process.execPath, [join(here, 'epub.mjs'), '--out', out], { stdio: 'pipe' }), /Choose a new EPUB folder/u);
  assert.deepEqual(readdirSync(out), []);
});
