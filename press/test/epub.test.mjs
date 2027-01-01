import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { runEpub } from 'readme-press';
import { DATE, repository, starNote } from '../book.mjs';
import { volumeFiles } from '../content.mjs';
import { finishEpub } from '../locations.mjs';
import { books } from '../parts.mjs';
import { coverFile, epubVariants, volumes } from '../volumes.mjs';

const here = resolve(import.meta.dirname, '..');
const sharp = createRequire(import.meta.resolve('readme-press'))('sharp');

test('both EPUBs use every original chapter and appendix, without print inputs', async (t) => {
  const folder = mkdtempSync(join(tmpdir(), 'epub-'));
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  for (const [book, { chapters, appendices }] of books) {
    const files = volumeFiles(book);
    const raw = files.map((file) => readFileSync(resolve(here, '..', file), 'utf8')).join('\n\n');
    const input = join(folder, book + '.epub'), output = join(folder, book + '-reader.epub');
    const receipt = await runEpub({
      configFile: join(here, book + '.epub.mjs'), cover: coverFile(book), out: input, sourceCommit: '1'.repeat(40), fonts: true,
    });
    assert.equal(receipt.sourceSha256, createHash('sha256').update(raw).digest('hex'));
    assert.equal(receipt.chapters, chapters + appendices + 1); // Include the introduction.
    assert.equal(receipt.title, volumes[book].title);
    assert.equal(receipt.edition, volumes[book].edition);
    const note = { ...starNote, book, repository };
    const final = finishEpub(null, receipt, input, output, { date: DATE, note });
    assert.equal(final.pages, 0);
    assert.equal(final.sha256, createHash('sha256').update(readFileSync(output)).digest('hex'));
    // The title page has the edition with its month, as the colophon of the PDF does. See dress.test.mjs.
    const front = execFileSync('python3', ['-I', '-c', 'import sys, zipfile; print(zipfile.ZipFile(sys.argv[1]).read("EPUB/title.xhtml").decode())', output], { encoding: 'utf8' });
    assert.ok(front.includes(`<p>${volumes[book].edition}، ${DATE}</p>`));
    // A library shows only this picture. It must be the complete cover.
    const embedded = execFileSync('python3', ['-I', '-c', `
import sys, zipfile
from xml.etree.ElementTree import fromstring
with zipfile.ZipFile(sys.argv[1]) as z:
    cover, = fromstring(z.read('EPUB/book.opf')).findall('.//{*}item[@properties="cover-image"]')
    sys.stdout.buffer.write(z.read('EPUB/' + cover.get('href')))
`, output], { maxBuffer: 10_000_000 });
    const { width, height } = await sharp(embedded).metadata();
    assert.deepEqual([width, height], [2000, 2824]);
    const finished = resolve(here, coverFile(book));
    const difference = await sharp(embedded).composite([{ input: finished, blend: 'difference' }]).removeAlpha().png().toBuffer();
    const { channels } = await sharp(difference).stats();
    assert.ok(channels.every(({ max }) => max < 50), 'The EPUB has another cover.'); // JPEG changes a colour by about 15 of 255.
    // The width of a bar is its value. So each bar and each dot of a table keeps its size from Markdown, in em.
    const marks = [...raw.matchAll(/<img [^>]*width="(\d+)" height="(\d+)"/gu)].map(([, wide, high]) => [wide / 16, high / 16]).filter(([, high]) => high <= 1);
    // Check the actual XHTML in each chapter, including the examples with Persian text.
    execFileSync('python3', ['-I', '-c', `
import json, re, sys, zipfile
from xml.etree.ElementTree import fromstring, tostring
def sections(path):
    with zipfile.ZipFile(path) as archive:
        return [fromstring(archive.read(f)) for f in archive.namelist() if f.startswith('EPUB/chapter-')]
def examples(chapters):
    return [(''.join(e.itertext()), e.get('dir')) for x in chapters for e in x.findall('.//{*}pre')]
before, after = map(sections, sys.argv[1:3])
assert not any(re.fullmatch('(فصل|پیوست) [۰-۹]+', i.get('alt', '')) for x in after for i in x.findall('.//{*}img'))
assert not any(x.findall('.//{*}sub/{*}a[@href="nav.xhtml#toc"]') for x in after)
with zipfile.ZipFile(sys.argv[2]) as archive:
    opf = fromstring(archive.read('EPUB/book.opf'))
    items = {x.get('id'): x.get('href') for x in opf.find('{*}manifest')}
    spine = [(items[x.get('idref')], x.get('linear')) for x in opf.find('{*}spine')]
    assert spine[-2:] == [('star.xhtml', None), ('fonts.xhtml', 'no')]
    assert len([name for name, _ in spine if name == 'star.xhtml']) == 1
    assert sum(path.startswith('images/') for path in items.values()) == int(sys.argv[6])
    end = fromstring(archive.read('EPUB/star.xhtml'))
    expected = json.loads(sys.argv[7])
    assert end.get('dir') == 'rtl' and end.get('class') == sys.argv[4]
    assert [''.join(p.itertext()) for p in end.findall('.//{*}p')] == [
        ' '.join(expected['opening']),
        expected['request'] + expected['beforeLink'] + expected['link'] + expected['afterLink'] + ' ' + expected['thanks'],
    ]
    assert [a.get('href') for a in end.findall('.//{*}a')] == [expected['repository']] * 3
    assert end.find('.//{*}img').get('src') == 'images/star-device.png'
    assert all('استار توی گیت‌هاب' not in ''.join(x.itertext()) for x in after)
assert sum(len(x.findall('.//{*}a[@href]')) for x in [*after, end]) == int(sys.argv[3])
original, result = examples(before), examples(after)
assert [s for s, _ in original] == [s for s, _ in result]
styles = [re.fullmatch('width:(.+)em;height:(.+)em', i.get('style', '')) for x in after for i in x.findall('.//{*}img')]
assert [[float(n) for n in style.groups()] for style in styles if style] == json.loads(sys.argv[5])
def tables(chapters):
    return [table for x in chapters for table in x.findall('.//{*}table')]
reader = tables(after)
assert list(map(tostring, reader)) == list(map(tostring, tables(before)))
assert all(len(t.findall('{*}thead/{*}tr/{*}th')) <= 6 for t in reader)
if sys.argv[4] == 'basics':
    assert (r'.\\.venv\\Scripts\\python.exe', 'ltr') in result
    assert any(d == 'rtl' for _, d in result)
    assert any(x.findall('.//{*}pre/{*}code/{*}bdi') for x in after)
    assert sum(s.startswith('{') and d == 'ltr' for s, d in result) >= 3
else:
    assert any(s.startswith('bytes  tokens') and d == 'ltr' for s, d in result)
    # Keep all ten requests in the three columns of the exercise.
    def values(cells):
        return [''.join(c.itertext()) for c in cells]
    headers = ['درخواست', 'توکن اول (ثانیه)', 'میانگین مکث (میلی‌ثانیه)']
    exercise, = [t for t in reader if values(t.findall('{*}thead/{*}tr/{*}th')) == headers]
    rows = [values(row.findall('{*}td')) for row in exercise.findall('{*}tbody/{*}tr')]
    ids, delays, gaps = zip(*rows, strict=True)
    assert ' '.join(ids) == '۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹ ۱۰'
    assert ' '.join(delays) == '۰٫۳ ۰٫۴ ۰٫۶ ۰٫۹ ۱٫۴ ۲٫۲ ۰٫۵ ۰٫۷ ۳٫۱ ۰٫۸'
    assert ' '.join(gaps) == '۲۸ ۳۵ ۳۱ ۳۸ ۳۰ ۲۹ ۴۴ ۳۹ ۳۳ ۵۲'
`, input, output, String(final.links), book, JSON.stringify(marks), String(final.assets), JSON.stringify(note)]);
  }
});

test('the export command leaves an existing folder intact', (t) => {
  const out = mkdtempSync(join(tmpdir(), 'epub-'));
  t.after(() => rmSync(out, { recursive: true, force: true }));
  assert.throws(() => execFileSync(process.execPath, [join(here, 'epub.mjs'), '--out', out], { stdio: 'pipe' }), /Choose a new EPUB folder/u);
  assert.deepEqual(readdirSync(out), []);
});

test('EPUB edits follow XML elements and preserve ordinary links and both publication identities', t => {
  const dir = mkdtempSync(join(tmpdir(), 'epub-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const raw = join(dir, 'raw.epub');
  execFileSync('python3', ['-I', '-c', `
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], 'w') as z:
    z.writestr('EPUB/nav.xhtml', '<html xmlns="urn:test" xmlns:epub="urn:epub"><body><nav id="toc"><ol><li><a href="chapter-1.xhtml#start">فصل</a></li></ol></nav></body ></html>')
    z.writestr('EPUB/book.opf', """<package xmlns="urn:opf" unique-identifier = 'book'><metadata xmlns:dc="urn:dc">
    <dc:identifier id="book">urn:sha256:original</dc:identifier><dc:title>کتاب</dc:title>
    </metadata ><manifest><item  media-type="image/png" href="badge.png" id="badge" /></manifest></package>""")
    z.writestr('EPUB/title.xhtml', '<html xmlns="urn:test"><body><p>علی</p><p >ویرایش ۱</p ></body></html>')
    z.writestr('EPUB/badge.png', b'badge')
    z.writestr('EPUB/chapter-1.xhtml', """<html xmlns="urn:test" xmlns:epub="urn:epub"><body><section>
    <h1 class="heading"  id = 'start'>فصل</h1>
    <p class="keep"><a href="nav.xhtml#toc">فهرست</a> <a href="https://example.org/">برو</a></p>
    <p class="badge"><a href="nav.xhtml#toc"><img src="badge.png" alt="فصل ۲" class="small" /></a></p>
    <p  dir="rtl"><sub>فصل ۲ از ۳ | <a href="nav.xhtml#toc">فهرست</a></sub></p>
    </section></body></html>""")
`, raw]);
  const receipt = { sha256: createHash('sha256').update(readFileSync(raw)).digest('hex'),
    chapters: 1, assets: 1, pages: 0, title: 'کتاب', edition: 'ویرایش ۱', sourceCommit: '1'.repeat(40) };
  const index = { ...receipt, quality: 'high', pdfSha256: 'b'.repeat(64), chapters: [{ title: 'فصل', page: 96, label: '۹۶' }] };
  const files = epubVariants(volumes.engineering).map(({ name, displayTitle }) => {
    const file = join(dir, name + '.epub');
    const final = finishEpub(index, receipt, raw, file, { date: DATE, displayTitle });
    assert.equal(final.links, 2);
    assert.equal(final.assets, 0);
    return file;
  });
  execFileSync('python3', ['-I', '-c', `
import sys, zipfile
from xml.etree.ElementTree import fromstring
ids, titles = set(), set()
for path in sys.argv[1:]:
    with zipfile.ZipFile(path) as z:
        assert 'EPUB/badge.png' not in z.namelist()
        doc = fromstring(z.read('EPUB/chapter-1.xhtml'))
        assert doc.find('.//{*}h1/{*}span').get('id') == 'page-96'
        assert [a.get('href') for a in doc.findall('.//{*}a')] == ['nav.xhtml#toc', 'https://example.org/']
        opf = fromstring(z.read('EPUB/book.opf'))
        assert not opf.findall('.//{*}item')
        uid = opf.get('unique-identifier')
        assert opf.find('.//{*}identifier').get('id') == uid
        ids.add(opf.find('.//{*}identifier').text)
        titles.add(opf.find('.//{*}title').text)
assert len(ids) == len(titles) == 2
`, ...files]);
  const check = (file, displayTitle) => execFileSync('python3', ['-I', join(here, 'page-list.py'), '--check', file, displayTitle], { stdio: 'pipe' });
  assert.throws(() => check(files[0], 'تصویری'), /image EPUB/u);
  assert.throws(() => check(files[1], ''), /main EPUB/u);
});
