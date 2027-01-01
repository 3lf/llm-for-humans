// The check of the finished EPUBs. Each broken book has one mistake.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { repository } from '../book.mjs';
import { coverFile } from '../volumes.mjs';

const here = resolve(import.meta.dirname, '..'), use = createRequire(import.meta.resolve('readme-press'));
const sharp = use('sharp'), { PDFDocument } = use('pdf-lib'), { strToU8, zipSync } = use('fflate');

test('check_epub.py finds each mistake that a reader would see', async (t) => {
  const dist = mkdtempSync(join(tmpdir(), 'dist-'));
  t.after(() => rmSync(dist, { recursive: true, force: true }));
  for (const folder of ['basics', 'epub']) mkdirSync(join(dist, folder));

  // Page 1 of the PDF is the finished cover. The first EPUBs had the same picture, but without its words.
  const finished = await sharp(resolve(here, coverFile('basics'))).resize(478, 675).png().toBuffer();
  const empty = await sharp(finished).composite([{ input: await sharp(finished).extract({ left: 0, top: 0, width: 24, height: 270 }).resize(478, 270, { fit: 'fill' }).toBuffer(), left: 0, top: 0 }]).png().toBuffer();
  const art = (picture, quality) => sharp(picture).jpeg({ quality }).toBuffer();
  const pdf = await PDFDocument.create();
  pdf.addPage([478, 675]).drawImage(await pdf.embedJpg(await art(finished, 95)), { x: 0, y: 0, width: 478, height: 675 });
  writeFileSync(join(dist, 'basics/llm-book.pdf'), await pdf.save());

  const page = (body) => `<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body>${body}</body></html>`;
  const numbers = `<ol>${'<li><a href="one.xhtml">۱۲</a></li>'.repeat(31)}</ol>`;
  const good = {
    'book.opf': `<package xmlns="http://www.idpf.org/2007/opf">
      <metadata><relation>${repository}</relation></metadata><manifest>
      <item id="cover" href="cover.xhtml"/><item id="one" href="one.xhtml"/>
      <item id="star" href="star.xhtml"/><item id="device" href="images/star-device.png"/>
      <item id="picture" href="images/cover.jpeg" properties="cover-image"/></manifest>
      <spine><itemref idref="cover"/><itemref idref="one"/><itemref idref="star"/></spine></package>`,
    'nav.xhtml': page(`<nav epub:type="toc"><ol><li><a href="one.xhtml">فصل</a></li></ol></nav><nav epub:type="page-list" hidden="hidden">${numbers}</nav>`),
    'cover.xhtml': page('<img src="images/cover.jpeg"/>'),
    'one.xhtml': page('<img src="images/figure.png"/>'),
    'star.xhtml': page(`<a href="${repository}"><img src="images/star-device.png"/></a>
      <p><a href="${repository}">ریپوی کتاب</a></p><footer><a href="${repository}">${repository}</a></footer>`),
    'images/star-device.png': 'device',
    'images/cover.jpeg': await art(finished, 80), 'images/figure.png': 'figure',
  };
  const build = (name, changes = {}) => {
    const files = Object.entries({ ...good, ...changes }).filter(([, data]) => data !== null);
    writeFileSync(join(dist, `epub/llm-book-${name}.epub`), zipSync(Object.fromEntries(files.map(([file, data]) => [`EPUB/${file}`, typeof data === 'string' ? strToU8(data) : data]))));
  };
  const check = () => {
    const { error, status, stdout, stderr } = spawnSync('uv', ['run', '--quiet', join(here, 'check_epub.py'), 'basics', '--dist', dist], { encoding: 'utf8' });
    assert.ifError(error);
    return { status, text: stdout + stderr };
  };

  let { status, text } = check();
  assert.equal(status, 1, text);
  assert.match(text, /no EPUB for llm-book\.pdf/u);
  build('good');
  ({ status, text } = check());
  assert.equal(status, 0, text);

  const broken = {
    nav: [{ 'nav.xhtml': good['nav.xhtml'].replace(' hidden="hidden"', '') }, 'nav.xhtml: the nav page-list is not hidden', 'nav.xhtml: a visible list of 31 page numbers'],
    numbers: [{ 'one.xhtml': good['one.xhtml'].replace('</body>', `<section>${numbers}</section></body>`) }, 'one.xhtml: a visible list of 31 page numbers'],
    empty: [{ 'images/cover.jpeg': await art(empty, 80) }, 'the cover does not look like page 1 of the PDF'],
    none: [{ 'book.opf': good['book.opf'].replace(' properties="cover-image"', '') }, '0 covers in the manifest'],
    start: [{ 'book.opf': good['book.opf'].replace('<itemref idref="cover"/>', '') }, 'the book starts with one.xhtml, without the cover'],
    note: [{ 'book.opf': good['book.opf'].replace('<itemref idref="star"/>', '') }, 'the reading order must end with one project note'],
    target: [{ 'star.xhtml': good['star.xhtml'].replace(repository, 'https://example.org/') }, 'check the device, text and address links on the last page'],
    lost: [{ 'images/figure.png': null }, 'one.xhtml: no file for images/figure.png'],
    unused: [{ 'images/old.png': 'old' }, 'no page shows images/old.png'],
  };
  for (const [name, [changes]] of Object.entries(broken)) build(name, changes);
  ({ status, text } = check());
  assert.equal(status, 1, text);
  const lines = text.trim().split('\n');
  for (const [name, [, ...messages]] of Object.entries(broken)) {
    for (const message of messages) assert.ok(lines.includes(`llm-book-${name}.epub: ${message}`), `${name}\n${text}`);
  }
  // The good book has no mistake, and no book has a second one.
  assert.equal(lines.at(-1), `${Object.values(broken).flatMap(([, ...messages]) => messages).length} problem(s)`, text);
});
