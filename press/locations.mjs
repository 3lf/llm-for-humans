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
import { books, cleanTitle, readBook } from './parts.mjs';

const here = import.meta.dirname;

const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const title = (node) => cleanTitle(toString(node, { includeHtml: false, includeImageAlt: false }))
  .normalize().replace(/[\u200e\u200f]/gu, '').replace(/\s+/gu, ' ');
const range = (node) => ({ line: node.position.start.line, endLine: node.position.end.line });

// Only the first visible section of the index page is part of the book. The PDF has its own contents.
function originalSections(pages) {
  const sections = [], omitted = [];
  const root = dirname(dirname(pages[0].file));
  for (const page of pages) {
    const file = relative(root, page.file).replaceAll('\\', '/');
    let hidden = false, section;
    for (const node of page.tree.children) {
      if (node.type === 'html' && node.value.includes('<!-- web-only:start -->')) hidden = true;
      if (hidden) {
        omitted.push({ file, ...range(node) });
        if (node.type === 'html' && node.value.includes('<!-- web-only:end -->')) hidden = false;
        continue;
      }
      if (node.type === 'heading') {
        if (page === pages[0] && section && node.depth === 1) break;
        section = { file, ...range(node),
          depth: node.depth, title: title(node), originals: new Map(), blocks: [] };
        sections.push(section);
      }
      if (!section) continue;
      section.endLine = node.position.end.line;
      visit(node, (child) => {
        const { start, end } = child.position;
        const key = child.type + sha(page.source.slice(start.offset, end.offset));
        section.originals.set(key, section.originals.has(key) ? null : range(child));
      });
    }
  }
  return { sections, omitted };
}

// Require the same headings in the same order. A repeated sentence alone cannot identify a source line.
export function matchPages(pages, assembled, blocks, locations, chapters) {
  const { sections, omitted } = originalSections(pages);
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

  const byLine = new Map(), starts = [], ranges = [];
  for (const section of sections) {
    const { file, line, endLine, blocks, originals } = section;
    const fallback = { file, line, endLine, precision: 'section', pages: [] };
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
      page, printedPage, precision: 'generated', ...byLine.get(line),
    })),
    source(file, line) {
      const covers = (r) => r.file === file && r.line <= line && line <= r.endLine;
      if (omitted.some(covers)) return;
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
  const { locations, title, edition, sourceCommit, releaseVersion } = await runLocate({ manifestPath, quality });
  return {
    title, edition, repository: manifest.repository.url, quality, sourceCommit, releaseVersion,
    sourceSha256: sha(pages.map(p => p.source).join('\n\n')), pdfSha256: map.pdfSha256,
    ...matchPages(pages, assembled, map.blocks, locations, manifest.chapters),
  };
}

export function finishEpub(index, receipt, rawPath, finalPath, outputs = []) {
  if (index && (index.quality !== 'high' || !index.sourceCommit || !/^[a-f0-9]{64}$/u.test(index.pdfSha256) ||
      receipt.pages !== 0 || receipt.chapters !== index.chapters.length ||
      ['repository', 'sourceCommit', 'releaseVersion', 'title', 'edition', 'sourceSha256'].some(k => receipt[k] !== index[k]))) {
    throw new Error('The EPUB and the reading PDF need the same source and edition.');
  }
  const { links, removed } = JSON.parse(execFileSync('python3', ['-I', join(here, 'page-list.py'), rawPath, finalPath], {
    input: JSON.stringify({ sha256: receipt.sha256, pdf: index?.pdfSha256, chapters: index?.chapters ?? null, outputs }),
  }));
  const data = readFileSync(finalPath);
  return { ...receipt, file: basename(finalPath), pages: index?.chapters.length ?? 0, links,
    assets: receipt.assets - removed, bytes: data.length, sha256: sha(data) };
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
