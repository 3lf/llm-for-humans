// Chrome writes the letter behind every Arabic glyph two times: in the table of the font (ToUnicode), often as an old
// "presentation form", and in an ActualText around the glyph. The PDF viewer of Chrome then turns words around: a search
// for «توکن» finds nothing and a copy gives «نکوت». So the tables get normal letters, and an ActualText that says the
// same as its table goes away. The shapes on the page do not change.
// The font draws «لا» with one glyph. As one old form, Preview and the iPhone do not find it. As two letters of one glyph,
// Chrome reads «ال». So this glyph becomes the ل, and an ا that nobody sees stands at its left side.
import { createRequire } from 'node:module';
import { realpathSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const press = realpathSync(fileURLToPath(import.meta.resolve('readme-press')));
const { PDFArray, PDFDict, PDFName, PDFNumber, PDFRawStream, PDFRef, decodePDFRawStream } = createRequire(press)('pdf-lib');

const fromHex = (hex) => Buffer.from(hex, 'hex').swap16().toString('utf16le');
const toHex = (text) => Buffer.from(text, 'utf16le').swap16().toString('hex').toUpperCase();
const code = (glyph) => glyph.toString(16).toUpperCase().padStart(4, '0');
const OLD_FORMS = /^[\uFB50-\uFDFF\uFE70-\uFEF4]+$/u, LAM_ALEF = /^[\uFEF5-\uFEFC]$/u;
const same = (a, b) => a.normalize('NFKC') === b.normalize('NFKC');

function readTable(stream) {
  const text = Buffer.from(decodePDFRawStream(stream).decode()).toString('latin1'), table = new Map();
  const add = (glyph, letters) => table.set(glyph, OLD_FORMS.test(letters) ? letters.normalize('NFKC') : letters);
  for (const [, part] of text.matchAll(/beginbfchar(.*?)endbfchar/gsu)) for (const [, glyph, hex] of part.matchAll(/<(\w+)>\s*<(\w+)>/gu)) add(parseInt(glyph, 16), fromHex(hex));
  for (const [, part] of text.matchAll(/beginbfrange(.*?)endbfrange/gsu)) {
    for (const [, from, to, hex] of part.matchAll(/<(\w+)>\s*<(\w+)>\s*<(\w+)>/gu)) {
      const first = fromHex(hex), start = parseInt(from, 16);
      for (let glyph = start; glyph <= parseInt(to, 16); glyph++) add(glyph, first.slice(0, -1) + String.fromCharCode(first.charCodeAt(first.length - 1) + glyph - start));
    }
  }
  return table;
}

function writeTable(table) {
  const rows = [...table].sort(([a], [b]) => a - b).map(([glyph, letters]) => `<${code(glyph)}> <${toHex(letters)}>`);
  const parts = [];
  for (let i = 0; i < rows.length; i += 100) parts.push(`${Math.min(100, rows.length - i)} beginbfchar\n${rows.slice(i, i + 100).join('\n')}\nendbfchar`);
  return `/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo\n<< /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n${parts.join('\n')}\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n`;
}

// In Vazirmatn the second glyph has no width or outline. Check both in the actual PDF subset.
function hasBlankGlyph(font) {
  if (!/\+Vazirmatn-Regular$/u.test(font.get(PDFName.of('BaseFont'))) || font.get(PDFName.of('Encoding')) !== PDFName.of('Identity-H')) return false;
  const cid = font.lookupMaybe(PDFName.of('DescendantFonts'), PDFArray)?.lookupMaybe(0, PDFDict);
  if (cid?.get(PDFName.of('CIDToGIDMap')) !== PDFName.of('Identity')) return false;
  const widths = cid.lookupMaybe(PDFName.of('W'), PDFArray), first = widths?.lookup(1);
  if (!(first instanceof PDFArray) || widths.lookupMaybe(0, PDFNumber)?.asNumber() !== 0 || first.lookupMaybe(1, PDFNumber)?.asNumber() !== 0) return false;
  const file = cid.lookupMaybe(PDFName.of('FontDescriptor'), PDFDict)?.lookupMaybe(PDFName.of('FontFile2'), PDFRawStream);
  if (!file) return false;
  const data = Buffer.from(decodePDFRawStream(file).decode());
  // TrueType stores one offset per glyph in loca. Equal offsets mean no outline.
  const offsets = new Map();
  for (let i = 12; i + 16 <= data.length && i < 12 + data.readUInt16BE(4) * 16; i += 16) {
    offsets.set(data.toString('latin1', i, i + 4), data.readUInt32BE(i + 8));
  }
  const head = offsets.get('head'), loca = offsets.get('loca');
  if (!head || !loca || head + 52 > data.length) return false;
  const format = data.readUInt16BE(head + 50);
  if (format > 1) return false;
  const size = format === 0 ? 2 : 4;
  return loca + 3 * size <= data.length && data.readUIntBE(loca + size, size) === data.readUIntBE(loca + 2 * size, size);
}

/** Gives every mark with an ActualText to change(mark). Without an answer the mark stays. */
function changeMarks(source, tableOf, change) {
  let table = new Map();
  return source.replace(/\/(F\d+) [\d.]+ Tf|\/Span ?<<\/ActualText <FEFF([0-9A-F]*)> >> BDC\n(.*?)EMC\n/gsu, (all, font, hex, inside, offset) => {
    const name = font ?? inside.match(/\/(F\d+) [\d.]+ Tf/u)?.[1]; // the first letter of a line has its font inside the mark
    if (name) table = tableOf(name);
    const shown = [...(inside ?? '').matchAll(/<([0-9A-F]+)> Tj/gu)].map((m) => m[1]);
    if (font || !shown.length || shown.some((hexCode) => hexCode.length !== 4)) return all;
    return change({ table, glyphs: shown.map((hexCode) => parseInt(hexCode, 16)), letters: fromHex(hex), inside, all, next: offset + all.length }) ?? all;
  });
}

/** Works on the finished document and gives the number of ActualText entries that went away. */
export function cleanText(doc) {
  const { context } = doc, tables = new Map(), TABLE = PDFName.of('ToUnicode'), CONTENTS = PDFName.of('Contents');
  for (const [, font] of context.enumerateIndirectObjects()) {
    if (!(font instanceof PDFDict) || font.get(PDFName.of('Type')) !== PDFName.of('Font') || !font.has(TABLE)) continue;
    tables.set(font, readTable(context.lookup(font.get(TABLE))));
  }
  const pages = doc.getPages().flatMap(({ node }) => {
    const contents = node.Contents(), fonts = node.Resources()?.lookupMaybe(PDFName.of('Font'), PDFDict);
    const streams = contents instanceof PDFArray ? contents.asArray().map((ref) => context.lookup(ref)) : [contents];
    if (!fonts || !streams.every((stream) => stream instanceof PDFRawStream)) return [];
    const source = streams.map((stream) => Buffer.from(decodePDFRawStream(stream).decode()).toString('latin1')).join('\n');
    return [{ node, source, tableOf: (name) => tables.get(fonts.lookup(PDFName.of(name))) ?? new Map() }];
  });
  for (const { source, tableOf } of pages) { // a table can have no letter, or a zero, for a glyph
    changeMarks(source, tableOf, ({ table, glyphs: [glyph, ...more], letters }) => { if (!more.length && (table.get(glyph) ?? '\0') === '\0' && /^[\p{L}\p{N}]$/u.test(letters)) table.set(glyph, letters); });
  }
  const halfSpaces = new Set();
  for (const [font, table] of tables) if (!table.has(1) && hasBlankGlyph(font)) halfSpaces.add(table);
  const seconds = new Map([...tables.values()].map((table) => { // for each glyph of «لا»: a glyph with its second letter
    const glyphOf = (letter) => [...table].find(([, letters]) => letters === letter)?.[0];
    return [table, new Map([...table].filter(([, letters]) => LAM_ALEF.test(letters)).map(([glyph, letters]) => [glyph, glyphOf(letters.normalize('NFKC')[1])]).filter(([, second]) => second !== undefined))];
  }));
  let removed = 0;
  for (const { node, source, tableOf } of pages) {
    const clean = changeMarks(source, tableOf, ({ table, glyphs, letters, inside, all, next }) => {
      // Chrome uses a space for the Persian half space. Its width splits the word in Apple PDFKit.
      // Keep U+200C. Replace only a blank before an explicit position or the end of the line.
      if (letters === '\u200c' && glyphs.length === 1 && table.get(glyphs[0]) === ' ' && halfSpaces.has(table)
        && /^(?:\/Span ?<<\/ActualText <[0-9A-F]+> >> BDC\n)?(?:[-.\d]+ 0 Td |EMC\nET\n)/u.test(source.slice(next, next + 100))) {
        return all.replace(/<[0-9A-F]{4}> Tj/u, '<0001> Tj');
      }
      // The glyphs stand from left to right, so the last one is the first letter.
      if (!glyphs.every((glyph) => table.has(glyph)) || !same(glyphs.map((glyph) => table.get(glyph)).reverse().join(''), letters)) return null;
      removed += 1;
      return inside.replace(/<([0-9A-F]{4})> Tj/gu, (show, hexCode) => {
        const second = seconds.get(table).get(parseInt(hexCode, 16));
        return second === undefined ? show : `3 Tr 1 Tz <${code(second)}> Tj 100 Tz 0 Tr ${show}`; // invisible, with 1 % of its width
      });
    });
    const contents = node.Contents(), old = node.get(CONTENTS);
    node.set(CONTENTS, context.register(context.flateStream(Buffer.from(clean, 'latin1'))));
    for (const ref of contents instanceof PDFArray ? [...contents.asArray(), old] : [old]) if (ref !== contents) context.delete(ref);
  }
  for (const [font, table] of tables) {
    for (const glyph of seconds.get(table).keys()) table.set(glyph, 'ل');
    font.set(TABLE, context.register(context.flateStream(writeTable(table))));
  }
  return removed;
}

// qpdf needs the bookmarks in one block for its fast web view index.
// PDF 1.7 section 3.4.6 keeps references with a nonzero generation outside object streams.
// Reuse only the object numbers of the new README Press bookmarks. qpdf resets the generations to zero.
export function separateBookmarks({ catalog, context }) {
  const name = PDFName.of, root = catalog.get(name('Outlines'));
  if (!root) return;
  const refs = new Map();
  function visit(ref, parent, prev) {
    const item = context.lookup(ref, PDFDict);
    if (!(ref instanceof PDFRef) || ref.generationNumber !== 0 || refs.has(ref)
      || item.get(name('Parent')) !== parent || item.get(name('Prev')) !== prev) {
      throw new Error('Unexpected bookmark links in README Press');
    }
    refs.set(ref, PDFRef.of(ref.objectNumber, 1));
    let last;
    let child = item.get(name('First'));
    while (child) {
      const next = visit(child, ref, last);
      last = child;
      child = next;
    }
    if (item.get(name('Last')) !== last) throw new Error('Unexpected last bookmark in README Press');
    return item.get(name('Next'));
  }
  if (visit(root) || context.lookup(root).get(name('Count'))?.asNumber() !== refs.size - 1) {
    throw new Error('Unexpected bookmark tree in README Press');
  }
  for (const [ref, replacement] of refs) {
    const item = context.lookup(ref);
    for (const key of ['Parent', 'First', 'Last', 'Prev', 'Next']) {
      const field = name(key);
      if (item.has(field)) item.set(field, refs.get(item.get(field)));
    }
    context.delete(ref);
    context.assign(replacement, item);
  }
  catalog.set(name('Outlines'), refs.get(root));
}
