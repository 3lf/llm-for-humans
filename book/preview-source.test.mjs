import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const read = (path) => readFileSync(new URL(path, import.meta.url));
const preview = JSON.parse(read('./preview-source.json'));
const instructions = read('./README.md').toString();
const source = read('../README.md').toString();

// An export records its own source commit. The PNGs land in a later commit,
// and unrelated edits in other chapters don't require new screenshots.
test('README previews, page numbers and documented export commands agree', () => {
  assert.deepEqual(preview.selections.map(({ kind }) => kind), ['intro', 'cover', 'concepts']);
  assert.match(preview.source_commit, /^[0-9a-f]{40}$/u, 'Record the commit of the build that the pictures come from.');
  for (const image of preview.selections) {
    const { physical_pdf_page: page, dpi, kind, path } = image;
    assert.equal(path, `images/book-preview-${kind}.png`);
    assert.ok(source.includes(`src="${path}"`), path);
    const png = read(`../${path}`);
    assert.equal(createHash('sha256').update(png).digest('hex'), image.sha256, path);
    assert.deepEqual([png.readUInt32BE(16), png.readUInt32BE(20)], image.dimensions);
    assert.equal(image.printed_page_number, page - 1);
    const command = `pdftoppm -f ${page} -l ${page} -singlefile -r ${dpi} -png ${preview.source_pdf} book/dist/preview-${kind}`;
    assert.ok(instructions.includes(command), command);
  }
});
