// Print preparation rewrites the Markdown. Keep both sets of source coordinates private.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { toString } from 'mdast-util-to-string';
import { inspectSourceMap, runLocate } from 'readme-press';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import { visit } from 'unist-util-visit';
import { contentsEnd, imageAttributes, webRanges } from './github-page.mjs';
import { books, cleanTitle, readBook } from './parts.mjs';

const here = import.meta.dirname;

const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const title = (node) => cleanTitle(toString(node, { includeHtml: false, includeImageAlt: false }))
  .normalize().replace(/[\u200e\u200f]/gu, '').replace(/\s+/gu, ' ');
const range = (node) => ({ line: node.position.start.line, endLine: node.position.end.line });

// Only the first visible section of the index page is part of the book. The PDF has its own contents.
function originalSections(pages) {
  const sections = [], omitted = [], media = [];
  const root = dirname(dirname(pages[0].file));
  for (const page of pages) {
    const file = relative(root, page.file).replaceAll('\\', '/');
    const excluded = webRanges(page.source);
    omitted.push(...excluded.map(r => ({ file, ...r })));
    let section, ltr = false;
    const nodes = page.tree.children;
    for (const [i, node] of nodes.entries()) {
      const { line, endLine } = range(node);
      if (excluded.some(r => r.line <= line && line <= r.endLine)) continue;
      if (node.type === 'heading') {
        if (page === pages[0] && section && node.depth === 1) {
          const end = contentsEnd(page.source, node.position.start.offset);
          omitted.push({ file, line: range(nodes[i + 1]).line, endLine: page.source.slice(0, end).split('\n').length });
          break;
        }
        section = { file, ...range(node),
          depth: node.depth, title: title(node), originals: new Map(), blocks: [] };
        sections.push(section);
      }
      if (!section) continue;
      section.endLine = endLine;
      // Raw HTML has no Markdown block ID. Match the complete output or the original picture name.
      if (node.type === 'html' && node.value === '<div dir="ltr">') ltr = true;
      if (node.type === 'html' && node.value === '</div>') ltr = false;
      if (ltr && node.type === 'code' && (!node.lang || node.lang === 'text')) {
        const previous = nodes[i - 1];
        const recorded = previous?.type === 'html' && previous.value.startsWith('<!-- out:');
        media.push({ section, kind: 'output', sha256: sha(node.value), line: recorded ? range(previous).line : line, endLine });
      }
      if (node.type === 'html' && /^<p align=["']center["']>\s*<img\s/u.test(node.value)) {
        const { src } = imageAttributes(node.value);
        const caption = nodes[i + 1];
        const separate = caption?.type === 'html' && /^<p align=["']center["']><sub>/u.test(caption.value);
        if (src) media.push({ section, kind: 'figure', sha256: sha(basename(src.split('#')[0]).replace(/\.\w+$/u, '')),
          line, endLine: separate ? range(caption).endLine : endLine });
      }
      visit(node, (child) => {
        const { start, end } = child.position;
        const key = child.type + sha(page.source.slice(start.offset, end.offset));
        section.originals.set(key, section.originals.has(key) ? null : range(child));
      });
    }
  }
  return { sections, omitted, media };
}

// Require the same headings in the same order. A repeated sentence alone cannot identify a source line.
export function matchPages(pages, assembled, blocks, locations, chapters, printedMedia = []) {
  const { sections, omitted, media } = originalSections(pages);
  const printed = unified().use(remarkParse).use(remarkGfm).parse(assembled);
  const titles = new Map(printed.children.filter(n => n.type === 'heading').map(n => [n.position.start.line, n]));
  let current, next = 0;
  for (const block of blocks) {
    if (block.kind === 'heading') {
      current = sections[next++];
      const heading = titles.get(block.line);
      if (!current || current.depth !== heading?.depth || current.title !== title(heading)) {
        throw new Error('Check the heading at book.md line ' + block.line);
      }
    }
    if (!current) throw new Error('Expected the book to begin with a heading.');
    current.blocks.push(block);
  }
  if (next !== sections.length) throw new Error('The source and PDF heading counts differ.');

  const byLine = new Map(), starts = [], ranges = [], first = new Map();
  const top = (box, record) => {
    if (!first.has(box.page) || box.y < first.get(box.page).y) first.set(box.page, { y: box.y, record });
  };
  const originals = Map.groupBy(media, item => item.kind + item.sha256);
  const rendered = Map.groupBy(printedMedia, item => item.kind + item.sha256);
  for (const [key, candidates] of originals) {
    const matches = rendered.get(key);
    const unique = candidates.length === 1 && matches?.length === 1;
    for (const { section, line, endLine } of candidates) {
      const boxes = unique ? matches[0].boxes : [];
      const numbers = [...new Set(boxes.map(b => b.page))];
      const record = { file: section.file, line, endLine, precision: numbers.length ? 'block' : 'unknown', pages: numbers };
      ranges.push(record);
      for (const box of boxes) top(box, record);
      section.mediaPages ??= [];
      section.mediaPages.push(...numbers);
    }
  }
  for (const section of sections) {
    const { file, line, endLine, blocks, originals } = section;
    const fallback = { file, line, endLine, precision: 'section', pages: section.mediaPages ?? [] };
    const repeated = new Set();
    for (const block of blocks) {
      const key = block.kind + block.sha256;
      if (repeated.has(key)) originals.set(key, null);
      repeated.add(key);
    }
    for (const block of blocks) {
      const visible = block.boxes.filter(b => b.width > 0 && b.height > 0);
      const numbers = [...new Set(visible.map(b => b.page))];
      if (!numbers.length) continue;
      fallback.pages.push(...numbers);
      const match = block.kind === 'heading' ? { line, endLine: line } : originals.get(block.kind + block.sha256);
      const record = match ? { file, ...match, precision: 'block', pages: numbers } : fallback;
      if (match) ranges.push(record);
      for (const box of visible) top(box, record);
      if (!byLine.has(block.line)) byLine.set(block.line, record);
    }
    fallback.pages = [...new Set(fallback.pages)].sort((a, b) => a - b);
    if (fallback.pages.length) ranges.push(fallback);
    if (section.depth !== 1) continue;
    const chapter = chapters[starts.length], heading = blocks[0];
    const page = byLine.get(heading.line)?.pages[0];
    const start = locations[page - 1];
    if (chapter?.sourceId !== heading.id || !start?.printedPage || start.line !== heading.line
      || page <= (starts.at(-1)?.page ?? 0)) throw new Error('Unverified chapter start: ' + section.title);
    starts.push({ title: section.title, page, label: start.printedPage, file, line });
  }
  if (starts.length !== chapters.length) throw new Error('Check the chapter count.');
  return {
    chapters: starts,
    locations: locations.map(({ page, printedPage, line }) => ({
      page, printedPage, precision: 'generated', ...(first.get(page)?.record ?? byLine.get(line)),
    })),
    source(file, line) {
      const covers = (r) => r.file === file && r.line <= line && line <= r.endLine;
      const missing = omitted.find(covers);
      if (missing) return { ...missing, precision: 'omitted', pages: [], message: 'در PDF نیست' };
      const found = ranges.filter(covers);
      return found.sort((a, b) => (a.endLine - a.line) - (b.endLine - b.line))[0];
    },
  };
}

export async function bookLocations(book, { quality = 'high', manifestPath } = {}) {
  if (!books.has(book) || !['high', 'print'].includes(quality)) throw new Error('Select a book and PDF edition.');
  const folder = book + (quality === 'print' ? '-print' : '');
  manifestPath ??= join(here, 'dist', folder, 'manifest.json');
  const root = resolve(dirname(manifestPath), '../../..');
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
  const source = 'press/.build/' + folder + '/book.md';
  const assembled = readFileSync(join(root, source), 'utf8');
  if (sha(assembled) !== manifest.sourceSha256) throw new Error('The print source changed. Build the PDF again.');
  const pages = readBook(join(root, book, 'README.md'));
  const inputs = new Map(manifest.renderInputs.files.map(f => [f.path, f.sha256]));
  for (const { file, source } of pages) {
    if (inputs.get(file) !== sha(source)) throw new Error('Build a new PDF from ' + file);
  }
  const map = await inspectSourceMap({ manifestPath, quality, source });
  const name = manifest.generatedFiles.find(file => file.startsWith('media-' + quality + '-'));
  if (!name || !/^media-(?:high|print)-[a-f0-9]{64}\.json$/u.test(name)) throw new Error('Rebuild the PDF with the output and figure map.');
  const bytes = readFileSync(join(dirname(manifestPath), name));
  const media = JSON.parse(bytes);
  if (name !== `media-${quality}-${sha(bytes)}.json` || media.pdfSha256 !== map.pdfSha256 || media.sourceSha256 !== manifest.sourceSha256) {
    throw new Error('The output and figure map does not match the PDF.');
  }
  const { locations, title, edition, sourceCommit, releaseVersion } = await runLocate({ manifestPath, quality });
  return {
    title, edition, repository: manifest.repository.url, quality, sourceCommit, releaseVersion,
    sourceSha256: sha(pages.map(p => p.source).join('\n\n')), pdfSha256: map.pdfSha256,
    ...matchPages(pages, assembled, map.blocks, locations, manifest.chapters, media.blocks),
  };
}

/** date: the month beside the edition. */
export function finishEpub(index, receipt, rawPath, finalPath, { date, displayTitle, note } = {}) {
  if (index && (index.quality !== 'high' || !index.sourceCommit || !/^[a-f0-9]{64}$/u.test(index.pdfSha256) ||
      receipt.pages !== 0 || receipt.chapters !== index.chapters.length ||
      ['repository', 'sourceCommit', 'releaseVersion', 'title', 'edition', 'sourceSha256'].some(k => receipt[k] !== index[k]))) {
    throw new Error('The EPUB and the reading PDF need the same source and edition.');
  }
  const { links, assetDelta } = JSON.parse(execFileSync('python3', ['-I', join(here, 'page-list.py'), rawPath, finalPath], {
    input: JSON.stringify({ sha256: receipt.sha256, pdf: index?.pdfSha256, chapters: index?.chapters ?? null,
      edition: receipt.edition, date, displayTitle, note }),
  }));
  const data = readFileSync(finalPath);
  return { ...receipt, file: basename(finalPath), pages: index?.chapters.length ?? 0, links,
    assets: receipt.assets + assetDelta, bytes: data.length, sha256: sha(data) };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const number = s => Number(s.replace(/[۰-۹٠-٩]/gu, d => d.charCodeAt(0) & 15));
  const [book, target = '', line] = process.argv.slice(2).filter(s => s !== '--print');
  const index = await bookLocations(book, { quality: process.argv.includes('--print') ? 'print' : 'high' });
  const hit = line ? index.source(target, number(line)) : index.locations[number(target) - 1];
  if (!hit) throw new Error('Specify a printed page or an original Markdown file and line.');
  if (hit.file && index.sourceCommit) {
    hit.sourceUrl = `${index.repository}/blob/${index.sourceCommit}/${hit.file}#L${hit.line}-L${hit.endLine}`;
  }
  console.log(JSON.stringify(hit, null, 2));
}
