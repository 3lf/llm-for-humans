import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { runEpub } from 'readme-press';
import { finishEpub, matchPages } from '../locations.mjs';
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
  assert.deepEqual(index.source(source, 2), {
    file: source, line: 1, endLine: 3, precision: 'omitted', pages: [], message: 'در PDF نیست',
  });
  assert.equal(index.locations[2].line, 6);
  assert.deepEqual(index.source(source, 6).pages, [3]);
  assert.equal(index.locations[3].precision, 'section');
  assert.deepEqual(index.source(source, 8).pages, [2, 3, 4, 5]);
  locations[1].line = 3;
  assert.throws(find, /Unverified chapter/);
});

test('the source map omits the web contents between the introduction and the first chapter', t => {
  const dir = fixture(t), file = join(dir, 'README.md'), part = join(dir, 'part-01.md');
  const lines = ['# مقدمه', '', 'متن', '', '# فهرست مطالب ✨', '', 'راهنما', '', '<table>',
    '<tr><td>فصل اول</td></tr>', '</table>', '', '<!-- web-only:start -->', 'پایان', '<!-- web-only:end -->'];
  writeFileSync(file, lines.join('\n'));
  writeFileSync(part, '# فصل اول');
  const blocks = [1, 5].map((line, i) => ({
    kind: 'heading', id: 'id' + i, line, boxes: [{ page: i + 1, width: 2, height: 3 }],
  }));
  const locations = blocks.map(({ line }, i) => ({ line, page: i + 1, printedPage: String(i + 1) }));
  const index = matchPages([readPage(file), readPage(part)], '# مقدمه\n\nمتن\n\n# فصل اول', blocks, locations,
    blocks.map(({ id }) => ({ sourceId: id })));
  const source = index.chapters[0].file;
  assert.deepEqual(index.source(source, 3).pages, [1]);
  for (const line of [7, 9, 10, 11]) {
    assert.deepEqual(index.source(source, line), {
      file: source, line: 7, endLine: 11, precision: 'omitted', pages: [], message: 'در PDF نیست',
    });
  }
  assert.equal(index.source(source, 14).line, 13);
  assert.equal(index.source(source, 16), undefined);
  assert.deepEqual(index.source(index.chapters[1].file, 1).pages, [2]);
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
  assert.throws(() => finishEpub({ ...index, sourceSha256: sha('changed') }, receipt, raw, out), /same source/);
  assert.throws(() => finishEpub({ ...index, quality: 'print' }, receipt, raw, out), /reading PDF/);
  assert.equal(existsSync(out), false);
  const published = finishEpub(index, receipt, raw, out, { date: 'دی ۱۴۰۵' });
  assert.equal(published.pages, 1);
  assert.equal(published.sha256, sha(readFileSync(out)));
  const code = 'import sys, zipfile; print(zipfile.ZipFile(sys.argv[1]).read(sys.argv[2]).decode())';
  const entry = file => execFileSync('python3', ['-I', '-c', code, out, 'EPUB/' + file], { encoding: 'utf8' });
  assert.ok(entry('book.opf').includes(index.pdfSha256));
  const nav = entry('nav.xhtml'), tag = type => nav.match(new RegExp(`<nav epub:type="${type}"[^>]*>`))[0];
  assert.match(nav, /chapter-1\.xhtml#page-10">۱۰</u);
  assert.match(tag('page-list'), / hidden="hidden"/);
  assert.doesNotMatch(tag('toc'), / hidden/);
  assert.match(entry('chapter-1.xhtml'), /id="page-10" aria-label="۱۰"/u);
});

test('raw output and pictures map in both directions without interpolation', t => {
  const file = join(fixture(t), 'part.md');
  const text = ['# فصل', '', 'قبل', '', '<div dir="ltr">', '', '<!-- out: demo -->', '```text', '123', '```',
    '', '</div>', '', '<p align="center"><img src="figures/test.webp"></p>',
    '', '<p align="center"><sub>زیر شکل</sub></p>', '',
    '<p align="center"><sub>فصل ۲ از ۳ | <a href="#toc">فهرست</a></sub></p>', '', 'بعد'];
  writeFileSync(file, text.join('\n'));
  const pages = [readPage(file)];
  const blocks = [1, 3, 20].map((line, i) => ({
    kind: i ? 'paragraph' : 'heading', line, id: 'id' + i, sha256: sha(text[line - 1]),
    boxes: [{ width: 2, height: 3, page: i === 2 ? 97 : 95, y: 10 + i }],
  }));
  const locations = Array.from({ length: 97 }, (_, i) => ({
    line: i === 94 ? 1 : i === 96 ? 20 : undefined, page: i + 1, printedPage: String(i + 1),
  }));
  const media = [
    { kind: 'output', sha256: sha('123'), boxes: [{ page: 96, y: 10 }] },
    { kind: 'figure', sha256: sha('test'), boxes: [{ page: 96, y: 20 }] },
  ];
  const find = () => matchPages(pages, text.join('\n'), blocks, locations, [{ sourceId: 'id0' }], media);
  const index = find(), source = index.chapters[0].file;
  assert.equal(index.locations[95].line, 7);
  for (const line of [7, 9, 14, 16]) assert.deepEqual(index.source(source, line).pages, [96]);
  assert.equal(index.source(source, 18).message, 'در PDF نیست');
  media[0].boxes = [];
  const missing = find();
  assert.equal(missing.locations[95].line, 14);
  assert.equal(missing.source(source, 9).precision, 'unknown');
  assert.deepEqual(missing.source(source, 9).pages, []);
});
