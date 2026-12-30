import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { runEpub } from 'readme-press';
import { volumeFiles } from '../content.mjs';
import { ltrOutputs } from '../epub.mjs';
import { finishEpub } from '../locations.mjs';
import { books } from '../parts.mjs';
import { volumes } from '../volumes.mjs';

const here = resolve(import.meta.dirname, '..');

test('both EPUBs use every original chapter and appendix, without print inputs', async (t) => {
  const folder = mkdtempSync(join(tmpdir(), 'epub-'));
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  for (const [book, { chapters, appendices }] of books) {
    const files = volumeFiles(book);
    const raw = files.map((file) => readFileSync(resolve(here, '..', file), 'utf8')).join('\n\n');
    const input = join(folder, book + '.epub'), output = join(folder, book + '-reader.epub');
    const receipt = await runEpub({
      configFile: join(here, book + '.epub.mjs'), out: input, sourceCommit: '1'.repeat(40),
    });
    assert.equal(receipt.sourceSha256, createHash('sha256').update(raw).digest('hex'));
    assert.equal(receipt.chapters, chapters + appendices + 1); // Include the introduction.
    assert.equal(receipt.title, volumes[book].title);
    assert.equal(receipt.edition, volumes[book].edition);
    const hints = ltrOutputs(book);
    assert.ok(hints.every(text => /\p{Script=Arabic}/u.test(text)));
    const final = finishEpub(null, receipt, input, output, hints);
    assert.equal(final.pages, 0);
    assert.equal(final.sha256, createHash('sha256').update(readFileSync(output)).digest('hex'));
    // Check the actual XHTML in each chapter, including the examples with Persian text.
    execFileSync('python3', ['-I', '-c', `
import sys, zipfile, re
from xml.etree.ElementTree import fromstring
def sections(path):
    with zipfile.ZipFile(path) as archive:
        return [fromstring(archive.read(f)) for f in archive.namelist() if f.startswith('EPUB/chapter-')]
def examples(chapters):
    return [(''.join(e.itertext()), e.get('dir')) for x in chapters for e in x.findall('.//{*}pre')]
before, after = map(sections, sys.argv[1:3])
assert not any(re.fullmatch('(فصل|پیوست) [۰-۹]+', i.get('alt', '')) for x in after for i in x.findall('.//{*}img'))
assert not any(x.findall('.//{*}sub/{*}a[@href="nav.xhtml#toc"]') for x in after)
assert sum(len(x.findall('.//{*}a[@href]')) for x in after) == int(sys.argv[3])
original, result = examples(before), examples(after)
assert [s for s, _ in original] == [s for s, _ in result]
if sys.argv[4] == 'basics':
    assert any(d == 'rtl' for _, d in result)
    assert any(x.findall('.//{*}pre/{*}code/{*}bdi') for x in after)
    assert sum(s.startswith('{') and d == 'ltr' for s, d in result) >= 3
else:
    assert any(s.startswith('bytes  tokens') and d == 'ltr' for s, d in result)
`, input, output, String(final.links), book]);
  }
});

test('the export command leaves an existing folder intact', (t) => {
  const out = mkdtempSync(join(tmpdir(), 'epub-'));
  t.after(() => rmSync(out, { recursive: true, force: true }));
  assert.throws(() => execFileSync(process.execPath, [join(here, 'epub.mjs'), '--out', out], { stdio: 'pipe' }), /Choose a new EPUB folder/u);
  assert.deepEqual(readdirSync(out), []);
});
