// Read the same pages, in the same order, for the web checks and the PDF.
import { readFileSync, readdirSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import { visit } from 'unist-util-visit';
import { toString } from 'mdast-util-to-string';
import { GithubSlugger } from 'readme-press';
import { contentsRows } from './github-page.mjs';

const parser = unified().use(remarkParse).use(remarkGfm);
export const books = new Map([
  ['basics', { parts: 9, chapters: 30, appendices: 0 }],
  ['engineering', { parts: 8, chapters: 24, appendices: 6 }],
]);

export function sourceFiles(readme) {
  const file = resolve(readme), folder = dirname(file);
  const book = basename(file) === 'README.md' && books.get(basename(folder));
  if (!book) return [file];
  const parts = readdirSync(folder).filter((name) => /^part-.*\.md$/iu.test(name)).sort();
  const expected = Array.from({ length: book.parts }, (_, i) => `part-${String(i + 1).padStart(2, '0')}.md`);
  if (parts.length !== expected.length || parts.some((name, i) => name !== expected[i])) throw new Error(`${folder} needs exactly these parts: ${expected.join(', ')}`);
  return [file, ...parts.map((name) => join(folder, name))];
}

export function bookText(file) {
  return sourceFiles(file).map((path) => readFileSync(path, 'utf8')).join('\n');
}

// GitHub keeps the joiner and the letters in emoji such as 🅰️. README Press drops them.
function headingId(title) {
  return title.toLowerCase().replace(/[^\p{L}\p{N}\p{M}\u200c\u200d\u{1f130}-\u{1f189} _-]/gu, '').replaceAll(' ', '-');
}

const EMOJI_AT_END = /(?:\s|\/|️|‍|⃣|\p{Extended_Pictographic}|\p{Emoji_Modifier}|[\u{1F1E6}-\u{1F1FF}])+$/u; // README Press removes them, too
export const cleanTitle = (title) => title.replace(EMOJI_AT_END, '').trim();

// The PDF uses only headings from this volume. Lint can also look up a different book.
export function bookLink(file, url, lookup) {
  if (/^[a-z][a-z\d+.-]*:/iu.test(url)) return {};
  const [path, hash] = decodeURIComponent(url).split('#');
  const target = path ? resolve(dirname(file), path) : file;
  const ids = target.endsWith('.md') && (hash !== undefined || !path) ? lookup(target) : null;
  return { path, target, hash, missing: ids && !ids.has(hash), id: ids?.get(hash) };
}

/** Each web ID maps to its ID in the PDF. A null value means that the link needs a permanent anchor. */
export function readPage(file, book = null) {
  const source = readFileSync(file, 'utf8');
  if (Buffer.byteLength(source) > 300_000) throw new Error(`${file}: a book page cannot exceed 300000 bytes.`);
  const tree = parser.parse(source);
  // The last top-level heading in the index is the contents. Only this title loses its emoji in onePage.
  const contents = book && basename(file) === 'README.md' && tree.children.findLast((n) => n.type === 'heading' && n.depth === 1);
  const ids = new Map(), chapters = [], counts = new Map();
  function add(name, printable) {
    if (ids.has(name)) throw new Error(`${file}: duplicate anchor #${name}`);
    ids.set(name, printable);
  }
  visit(tree, (node) => {
    if (node.type === 'html') {
      for (const [, id] of node.value.matchAll(/<a (?:id|name)="([^"]+)"/gu)) {
        // The PDF has no icon IDs or old bookmarks from the web contents table.
        add(id, node.value.startsWith('<a ') && !/^ico[1-9]\d*$/u.test(id) ? id : null);
      }
    }
    if (node.type !== 'heading') return;
    const title = toString(node, { includeHtml: false }).trim();
    const base = headingId(title), n = counts.get(base) ?? 0;
    counts.set(base, n + 1);
    const local = n ? `${base}-${n}` : base;
    const slug = book ? book.slug(node === contents ? cleanTitle(title) : title) : local;
    add(local, local === slug || node === contents ? slug : null);
    if (node.depth === 1) chapters.push(local);
  });
  return { file, source, tree, ids, chapters };
}

const persian = (n) => String(n).replace(/\d/gu, (d) => '۰۱۲۳۴۵۶۷۸۹'[d]);

/** The contents must list each chapter once, in the order of the files. */
export function readBook(file) {
  const paths = sourceFiles(file), slugger = paths.length > 1 ? new GithubSlugger() : null;
  const pages = paths.map((path) => readPage(path, slugger));
  if (pages.length === 1) return pages;
  const volume = basename(dirname(pages[0].file));
  const { chapters, appendices } = books.get(volume);
  const rows = [...pages[0].source.matchAll(contentsRows)].map((m) => m[1]);
  const actual = pages.slice(1).flatMap((part) => part.chapters.map((name) => `${basename(part.file)}#${name}`));
  if (rows.length !== chapters + appendices || rows.length !== actual.length || rows.some((row, i) => row !== actual[i])) {
    throw new Error(`${file}: check the chapter order and links in the contents. Expected ${chapters} chapters and ${appendices} appendices.`);
  }
  let index = 0;
  for (let i = 1; i < pages.length; i += 1) {
    const part = pages[i];
    const labels = [...part.source.matchAll(/^<p align="center"><sub>((?:فصل|پیوست) [۰-۹]+ از [۰-۹]+) \|/gmu)];
    if (!labels.length || labels.length !== part.chapters.length || !part.source.includes(`/ui/${volume}-${i}.svg"`)) {
      throw new Error(`${part.file}: check the part banner and chapter labels.`);
    }
    for (const [, label] of labels) {
      index += 1;
      const expected = index <= chapters ? `فصل ${persian(index)} از ${persian(chapters)}` : `پیوست ${persian(index - chapters)} از ${persian(appendices)}`;
      if (label !== expected) throw new Error(`${part.file}: expected ${expected}, found ${label}`);
    }
  }
  return pages;
}
