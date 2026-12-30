import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { runEpub } from 'readme-press';
import { addPageList, matchPages } from '../locations.mjs';
import { readPage } from '../parts.mjs';

const sha = bytes => createHash('sha256').update(bytes).digest('hex');
function fixture(t) {
  const dir = mkdtempSync(join(tmpdir(), 'pages-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test('the PDF map retains real source lines and reports uncertain ranges', t => {
  const file = join(fixture(t), 'intro.md');
  const original = '# فصل یک\n\nقبل\n\nباز\n\nباز';
  writeFileSync(file, '<!-- web-only:start -->\n# Web\n<!-- web-only:end -->\n' + original);
  const pages = [readPage(file)];
  const blocks = ['# فصل یک', 'قبل', 'باز', 'باز'].map((text, i) => ({
    kind: i ? 'paragraph' : 'heading', line: 2 * i + 1, id: 'id' + i, sha256: sha(text),
    boxes: [{ width: 0, height: 0, page: 1 }, { width: 2, height: 3, page: i + 2 }],
  }));
  const locations = [null, 1, 3, 5, 7].map((line, n) => ({ line, page: n + 1, printedPage: String(n + 1) }));
  const find = () => matchPages(pages, original, blocks, locations, [{ sourceId: 'id0' }]);
  const index = find(), source = index.chapters[0].file;
  assert.equal(index.locations[0].precision, 'generated');
  assert.equal(index.chapters[0].page, 2);
  assert.equal(index.source(source, 2), undefined);
  assert.equal(index.locations[2].line, 6);
  assert.deepEqual(index.source(source, 6).pages, [3]);
  assert.equal(index.locations[3].precision, 'section');
  assert.deepEqual(index.source(source, 8).pages, [2, 3, 4, 5]);
  locations[1].line = 3;
  assert.throws(find, /Unverified chapter/);
});

test('a chapter marker links to the printed label and identifies the exact PDF', async t => {
  const dir = fixture(t), raw = join(dir, 'raw.epub'), out = join(dir, 'book.epub'), configFile = join(dir, 'config.mjs');
  writeFileSync(join(dir, 'book.md'), '# مقدمه\n\nسلام');
  writeFileSync(configFile, `export default {
    source: ['book.md'], metadata: {title:'کتاب', author:'علی', edition:'۱', language:'fa'},
    repository: {url:'https://example.org/book'}
  }`);
  const receipt = await runEpub({ configFile, out: raw, sourceCommit: 'a'.repeat(40) });
  const index = { ...receipt, quality: 'high', pdfSha256: 'b'.repeat(64), chapters: [{ title: 'مقدمه', page: 10, label: '۱۰' }] };
  assert.throws(() => addPageList({ ...index, sourceSha256: sha('changed') }, receipt, raw, out), /same source/);
  assert.throws(() => addPageList({ ...index, quality: 'print' }, receipt, raw, out), /reading PDF/);
  assert.equal(existsSync(out), false);
  const published = addPageList(index, receipt, raw, out);
  assert.equal(published.pages, 1);
  assert.equal(published.sha256, sha(readFileSync(out)));
  const code = 'import sys, zipfile; print(zipfile.ZipFile(sys.argv[1]).read(sys.argv[2]).decode())';
  const entry = file => execFileSync('python3', ['-I', '-c', code, out, 'EPUB/' + file], { encoding: 'utf8' });
  assert.ok(entry('book.opf').includes(index.pdfSha256));
  assert.match(entry('nav.xhtml'), /chapter-1\.xhtml#page-10">۱۰</u);
  assert.match(entry('chapter-1.xhtml'), /id="page-10" aria-label="۱۰"/u);
});
