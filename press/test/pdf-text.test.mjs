// The letters inside the finished PDF. A reader sees no difference when they are wrong, but a search finds nothing.
import assert from 'node:assert/strict';
import { realpathSync } from 'node:fs';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { cleanText, separateBookmarks } from '../pdf-text.mjs';

const { PDFDocument, PDFHexString, PDFName, decodePDFRawStream } = createRequire(realpathSync(fileURLToPath(import.meta.resolve('readme-press'))))('pdf-lib');
const hex = (text) => Buffer.from(text, 'utf16le').swap16().toString('hex').toUpperCase();
const mark = (letters, commands) => `/Span<</ActualText <FEFF${hex(letters)}> >> BDC\n${commands}\nEMC\n`; // as Chrome writes it

/** Cleans a page with these commands. table: the letters of each glyph. */
async function clean(table, commands, extras = () => ({})) {
  const doc = await PDFDocument.create(), { context } = doc, { node } = doc.addPage();
  const stream = (text) => context.register(context.flateStream(text)), read = (value) => Buffer.from(decodePDFRawStream(context.lookup(value)).decode()).toString('latin1');
  const rows = Object.entries(table).map(([glyph, letters]) => `<${glyph}> <${hex(letters)}>`);
  const font = context.obj({ Type: 'Font', ...extras(context), ToUnicode: stream(`${rows.length} beginbfchar\n${rows.join('\n')}\nendbfchar`) });
  node.set(PDFName.of('Resources'), context.obj({ Font: { F1: context.register(font) } }));
  node.set(PDFName.of('Contents'), stream(commands));
  const removed = cleanText(doc);
  return { removed, page: read(node.get(PDFName.of('Contents'))), table: read(font.get(PDFName.of('ToUnicode'))) };
}

test('an old form of a letter becomes the letter, and its mark goes away', async () => {
  const { removed, page, table } = await clean({ '0001': '\ufeed' }, `/F1 11 Tf\n${mark('و', '<0001> Tj')}`);
  assert.equal(removed, 1);
  assert.equal(page, '/F1 11 Tf\n<0001> Tj\n');
  assert.match(table, /<0001> <0648>/u);
});
test('the first letter of a line has the font inside its mark', async () => {
  const { page } = await clean({ '0001': '\ufeed' }, mark('و', '/F1 11 Tf\n1 0 0 1 9 9 Tm\n<0001> Tj'));
  assert.equal(page, '/F1 11 Tf\n1 0 0 1 9 9 Tm\n<0001> Tj\n');
});
test('«لا» is one glyph on the page and two letters for a search', async () => {
  const { page, table } = await clean({ '0001': '\ufefb', '0002': '\ufe8d' }, `/F1 11 Tf\n${mark('لا', '9 0 Td <0001> Tj')}`);
  assert.equal(page, '/F1 11 Tf\n9 0 Td 3 Tr 1 Tz <0002> Tj 100 Tz 0 Tr <0001> Tj\n');
  assert.match(table, /<0001> <0644>\n<0002> <0627>/u);
});
test('a mark that says more than its glyphs stays', async () => {
  const commands = `/F1 11 Tf\n${mark('خ', '<0001> Tj\n<0002> Tj')}`;
  assert.equal((await clean({ '0001': '\0', '0002': '\ufea3' }, commands)).page, commands);
});

// A small subset with the two TrueType tables that describe the empty glyph.
function subset({ name = 'Vazirmatn', width = 0, outline = false } = {}) {
  const data = Buffer.alloc(104);
  data.writeUInt16BE(2, 4);
  data.write('head', 12);
  data.writeUInt32BE(44, 20);
  data.write('loca', 28);
  data.writeUInt32BE(96, 36);
  if (outline) data.writeUInt16BE(7, 100);
  return (context) => ({
    BaseFont: `ABCDEF+${name}-Regular`, Encoding: 'Identity-H',
    DescendantFonts: [{ CIDToGIDMap: 'Identity', W: [0, [443, width, 681]], FontDescriptor: { FontFile2: context.register(context.flateStream(data)) } }],
  });
}

test('the half space keeps its Unicode mark and consumes no width in Vazirmatn', async () => {
  const z = mark('\u200c', '89 0 Td <0190> Tj');
  const commands = `/F1 100 Tf\n<0190> Tj\n${z}0 0 Td <0567> Tj\n`;
  const result = await clean({ '0190': ' ' }, commands, subset());
  assert.equal(result.page, commands.replace(z, z.replace('0190', '0001')));
  for (const other of [subset({ width: 10 }), subset({ outline: true }), subset({ name: 'Estedad' })]) {
    assert.equal((await clean({ '0190': ' ' }, commands, other)).page, commands);
  }
  assert.equal((await clean({ '0190': ' ', '0001': 'ب' }, commands, subset())).page, commands);
  assert.equal((await clean({ '0190': 'ب' }, commands, subset())).page, commands);
});

test('the next letter starts at its own position, even inside another mark', async () => {
  const z = mark('\u200c', '<0190> Tj');
  const start = `/F1 100 Tf\n${z}`;
  const positioned = start + mark('ب', '0 0 Td <0567> Tj');
  const relative = start + '<0567> Tj\n';
  assert.equal((await clean({ '0190': ' ' }, positioned, subset())).page, start.replace('0190', '0001') + '0 0 Td <0567> Tj\n');
  assert.equal((await clean({ '0190': ' ' }, relative, subset())).page, relative);
});

test('a document without bookmarks stays the same', async () => {
  const doc = await PDFDocument.create();
  doc.addPage();
  const before = await doc.save();
  separateBookmarks(doc);
  assert.deepEqual(await doc.save(), before);
});

test('the bookmark links and their destinations survive a save', async () => {
  const doc = await PDFDocument.create(), { context, catalog } = doc;
  const page = doc.addPage(), name = PDFName.of;
  const refs = Array.from({ length: 4 }, () => context.nextRef());
  const [root, a, b, sub] = refs;
  const item = { Title: PDFHexString.fromText('فصل'), Dest: [page.ref, 'Fit'] };
  context.assign(root, context.obj({ Type: 'Outlines', Count: 3, First: a, Last: b }));
  context.assign(a, context.obj({ ...item, Parent: root, Next: b, First: sub, Last: sub, Count: 1 }));
  context.assign(b, context.obj({ ...item, Parent: root, Prev: a }));
  context.assign(sub, context.obj({ ...item, Parent: a }));
  catalog.set(name('Outlines'), root);
  separateBookmarks(doc);
  const bytes = await doc.save();
  const saved = await PDFDocument.load(bytes);
  const link = (ref, key) => saved.context.lookup(ref).get(name(key));
  const top = saved.catalog.get(name('Outlines'));
  const first = link(top, 'First'), last = link(top, 'Last'), inner = link(first, 'First');
  for (const ref of [top, first, last, inner]) assert.equal(ref.generationNumber, 1);
  assert.equal(link(first, 'Next'), last);
  assert.equal(link(last, 'Prev'), first);
  assert.equal(link(first, 'Last'), inner);
  assert.equal(link(inner, 'Parent'), first);
  assert.equal(link(last, 'Parent'), top);
  assert.equal(link(inner, 'Title').decodeText(), 'فصل');
  assert.equal(link(inner, 'Dest').get(0), saved.getPage(0).ref);
});

test('a broken bookmark tree stops the build before any change', async () => {
  const doc = await PDFDocument.create(), { context } = doc;
  doc.addPage();
  const root = context.nextRef(), child = context.nextRef();
  context.assign(root, context.obj({ Type: 'Outlines', Count: 1, First: child, Last: child }));
  context.assign(child, context.obj({ Parent: root, Next: child }));
  doc.catalog.set(PDFName.of('Outlines'), root);
  const before = await doc.save();
  assert.throws(() => separateBookmarks(doc), /Unexpected bookmark/u);
  assert.deepEqual(await doc.save(), before);
});
