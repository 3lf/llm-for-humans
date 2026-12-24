// Joins README.md and chapters/*.md into one README Press source, with formulas already set.
//
// README Press 0.4.0 has no math support. Its bidi pass leaves <bdi> subtrees alone, so each
// formula becomes KaTeX HTML inside <bdi dir="ltr">. The engine itself is not changed.
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, posix, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import katex from 'katex';
import { chromium } from 'playwright-core';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import { SKIP, visit } from 'unist-util-visit';
import { toString } from 'mdast-util-to-string';
import { GithubSlugger } from 'readme-press';
import { toSafeMath } from './convert-math.mjs';

const parser = unified().use(remarkParse).use(remarkGfm);
const WEB_ONLY = /<!-- web-only:start -->[\s\S]*?<!-- web-only:end -->\n*/gu;
const ANCHOR = /<a (?:id|name)="([^"]+)"><\/a>/gu;
const ANCHOR_OPEN = /^<a (?:id|name)="([^"]+)">/u;
const FIGURE = /<p align="center">\s*(<img [^>]+>)(?:\s*<br\s*\/?>\s*<em>([\s\S]*?)<\/em>)?\s*<\/p>/gu;

export function renderMath(tex, displayMode, where, nested = false) {
  let html;
  try {
    // A long list of numbers may wrap after a comma.
    const list = !displayMode && tex.split(',').length > 4 ? tex.replace(/, /gu, ',\\allowbreak ') : tex;
    html = katex.renderToString(list, { displayMode, output: 'html', throwOnError: true, strict: 'ignore' });
  } catch (error) {
    throw new Error(`${where}: ${error.message}`);
  }
  const long = html.replace(/<[^>]*>|&[^;]*;/gu, '').length > 12; // it may wrap after an operator
  // Text between inline tags is still Markdown, so encode every active character.
  html = html.replace(/\s*\n\s*/gu, ' ').replace(/>([^<]+)</gu, (_, text) => `>${text
    .replace(/&(?:#\d+|#x[\da-f]+|\w+);|[!-/:-@[-`{-~]/giu, (c) => (c.length > 1 ? c : `&#${c.codePointAt(0)};`))}<`);
  html = html.replaceAll('|', '&#124;');
  return displayMode
    ? `<figure class="math-block" data-where="${where}"${nested ? ' data-nested' : ''}><bdi dir="ltr">${html}</bdi></figure>`
    : `<bdi dir="ltr" class="math-inline${long ? ' math-long' : ''}">${html}</bdi>`;
}

// README Press isolates each Latin run in Persian text, but its runs are not always right.
// An empty comment splits a text node, and a <bdi> of our own stays as it is.
const RULES = [
  // "KV cache." and "RTX 4090.": the full stop ends the Persian sentence, not the name.
  [/([A-Za-z][A-Za-z0-9+#%_-]*(?: \d+)*)\.(?=\s+[^\sA-Za-z0-9]|\s*$)/gu, '$1<!-- -->.'],
  // "(Model Collapse)" can wrap. Then each bracket must stay next to its Persian neighbour.
  [/\(([A-Za-z][^()\u0600-\u06ff]*[ -][^()\u0600-\u06ff]*)\)/gu, '(<!-- -->$1<!-- -->)'],
  // "(EAGLE-3، MTP)": the names follow each other from right to left.
  [/\(([A-Za-z][^()]*،[^()]*)\)/gu, (all, inner) => (/[\u0621-\u06d3]/u.test(inner) ? all : `(<!-- -->${inner}<!-- -->)`)],
  // An apostrophe or an accent cuts a name in two runs: Cohen's Kappa, Tülu 3.
  [/[A-Za-zÀ-ɏ]*(?:['’](?=[a-z])|[À-ɏ])[A-Za-zÀ-ɏ]*(?: [A-Za-z0-9]+)*/gu, '<bdi dir="ltr">$&</bdi>'],
  // Names and quantities that must not break at the end of a line.
  [/\b(?:Apple )?(?:RTX \d{4}|[HB]\d00 SXM|DGX Spark|M\d (?:Pro|Max|Ultra))\b/gu, '<bdi dir="ltr" class="keep">$&</bdi>'],
  [/([۰-۹]) (?=[KMGT]i?B\b|TFLOP|kW\b|W\b)/gu, '$1\u00a0'],
];
const PERSIAN = /[\u0600-\u06ff]/u;

function fixLatinRuns(source) {
  const edits = [];
  visit(parser.parse(source), (node, _index, parent) => {
    if (node.type === 'heading') {
      // The running header is plain text: a mark after "،" keeps the order of "MTP، Mamba".
      if (node.depth !== 1) return SKIP;
      const { start, end } = node.position;
      const raw = source.slice(start.offset, end.offset);
      edits.push({ start: start.offset, end: end.offset, text: raw.replace(/([A-Za-z0-9])،/gu, '$1،\u200f') });
      return SKIP;
    }
    if (node.type === 'inlineCode' && node.value.length <= (parent.type === 'tableCell' ? 30 : 48)) {
      const { start, end } = node.position;
      edits.push({ start: start.offset, end: end.offset, text: `<span class="keep">${source.slice(start.offset, end.offset)}</span>` });
    }
    if (node.type !== 'text') return undefined;
    const { start, end } = node.position;
    const raw = source.slice(start.offset, end.offset);
    const title = parent.type === 'link' && parent.children.length === 1 && !PERSIAN.test(raw) && /[^\w\s.-]/u.test(raw);
    const text = title ? `<bdi dir="ltr">${raw}</bdi>` : RULES.reduce((value, [pattern, to]) => value.replace(pattern, to), raw);
    if (text !== raw) edits.push({ start: start.offset, end: end.offset, text });
    return undefined;
  });
  return splice(source, edits);
}

const escapeHtml = (value) => value.replace(/&/gu, '&amp;').replace(/</gu, '&lt;').replace(/>/gu, '&gt;');

/** README Press splits Latin text into words, but it leaves a <bdi> alone. */
const keepLtrSpans = (source) => source.replace(/<span dir="ltr">(.*?)<\/span>/gu, '<bdi dir="ltr">$1</bdi>');

/** Printed output runs from left to right. Each Persian piece keeps its own direction and its last mark. */
const PIECE = /[\u0600-\u06ff\u200c]+(?:(?: ?[|:.,،؛؟!()«»0-9A-Za-z_/-]+)* ?[\u0600-\u06ff\u200c]+)*[.:،؛؟!]*/gu;
const isolatePersian = (text) => text.replace(PIECE, '<bdi dir="rtl">$&</bdi>');

/** 88 characters of printed output fit in one line. A wider block gets a smaller font. */
function smallerWhenWide(text) {
  const latin = text.split('\n').filter((line) => !/[\u0600-\u06ff]/u.test(line)); // Persian letters are narrower
  const widest = Math.max(0, ...latin.map((line) => line.length));
  return widest > 88 ? ` style="font-size: ${(7 * 88 / widest).toFixed(2)}pt"` : '';
}

const GAP = '\n\n\n';
/** Cuts at the empty lines that are nearest to the middle. */
function twoParts(code) {
  const parts = code.split(GAP);
  const cuts = parts.slice(1).map((_, i) => [parts.slice(0, i + 1).join(GAP), parts.slice(i + 1).join(GAP)]);
  return cuts.sort((a, b) => Math.abs(a[0].length - a[1].length) - Math.abs(b[0].length - b[1].length))[0];
}

/** A long excerpt with two definitions becomes two boxes, so a page break falls between them. */
const splitLongCode = (source) => source.replace(/^```python\n([\s\S]*?)\n```$/gmu, (block, code) => (
  code.split('\n').length > 24 && code.includes('\n\n\n') ? `\`\`\`python\n${twoParts(code).join('\n```\n\n```python\n')}\n\`\`\`` : block));

/** README Press drops every <div>, and it can take an output block for a prompt. Fix both here. */
function convertLtrParts(source) {
  return source.replace(/<div dir="ltr">\n\n(?:<!--[^\n]*-->\n)?([\s\S]*?)\n\n<\/div>/gu, (_, inner) => {
    const fence = inner.match(/^```(?:text)?\n([\s\S]*?)\n```$/u);
    if (fence) return `<pre class="example example--ltr output" dir="ltr"${smallerWhenWide(fence[1])}>${isolatePersian(escapeHtml(fence[1]))}</pre>`;
    return inner.startsWith('```') ? inner : `<section dir="ltr">\n\n${inner}\n\n</section>`;
  });
}

function splice(source, edits) {
  let out = source;
  for (const { start, end, text } of edits.sort((a, b) => b.start - a.start)) out = out.slice(0, start) + text + out.slice(end);
  return out;
}

/** Replaces $`...`$ and ```math with KaTeX HTML. Code fences are never touched. */
function convertMath(source, file) {
  const edits = [];
  visit(parser.parse(source), ['inlineCode', 'code'], (node, _index, parent) => {
    const { start, end } = node.position;
    const where = `${file}:${start.line}`;
    const before = source.slice(0, start.offset);
    const inBox = before.split('<details').length > before.split('</details>').length;
    if (node.type === 'code') {
      if (node.lang !== 'math') return;
      edits.push({ start: start.offset, end: end.offset, text: renderMath(node.value, true, where, inBox || start.column > 1) });
      return;
    }
    if (source[start.offset - 1] !== '$' || source[end.offset] !== '$') return;
    // A paragraph that is only $`\\displaystyle ...`$ is the block form for lists and answer boxes.
    const alone = parent.type === 'paragraph' && node.value.startsWith('\\displaystyle')
      && parent.position.start.offset === start.offset - 1 && parent.position.end.offset === end.offset + 1;
    edits.push({
      start: start.offset - 1,
      end: end.offset + 1,
      text: renderMath(node.value, alone, where, inBox || start.column > 2),
    });
  });
  return splice(source, edits);
}

/** Removes the navigation lines (only links to other .md files) and whole sections by title. */
function dropWebParts(source, dropSections) {
  const edits = [];
  const { children } = parser.parse(source);
  let from = null;
  for (const node of children) {
    if (node.type === 'heading') {
      const title = toString(node).trim();
      if (from && node.depth <= from.depth) { edits.push({ start: from.start, end: node.position.start.offset, text: '' }); from = null; }
      if (!from && dropSections.includes(title)) from = { depth: node.depth, start: node.position.start.offset };
    }
    const isNav = node.type === 'paragraph' && !from && node.children.some((c) => c.type === 'link')
      && node.children.every((c) => (c.type === 'link' && /\.md$/u.test(c.url)) || c.type === 'strong' || (c.type === 'text' && /^[\s·|]*$/u.test(c.value)));
    if (isNav) edits.push({ start: node.position.start.offset, end: node.position.end.offset, text: '' });
  }
  return splice(source, edits);
}

export function buildSource({ root, outDir, repositoryBlob, dropSections = [], extraFiles = [], allowMissing = false, include = () => true }) {
  const files = ['README.md', ...readdirSync(join(root, 'chapters')).filter((f) => f.endsWith('.md')).sort().map((f) => `chapters/${f}`), ...extraFiles].filter(include);
  const outFromRoot = relative(outDir, root) || '.';
  const slugger = new GithubSlugger();
  const targets = new Map();
  const chapters = [];

  for (const file of files) {
    const raw = readFileSync(join(root, file), 'utf8').replace(WEB_ONLY, '');
    const source = toSafeMath(dropWebParts(raw, dropSections)).text;
    // Names from <a id> point to the heading after them. The PDF only links to headings.
    const local = new GithubSlugger();
    let waiting = [];
    let first = true;
    visit(parser.parse(source), (node) => {
      const id = node.type === 'html' && node.value.match(ANCHOR_OPEN)?.[1];
      if (id) waiting.push(id);
      if (node.type !== 'heading') return;
      const slug = slugger.slug(toString(node).trim());
      if (first) targets.set(file, slug);
      first = false;
      for (const id of [...waiting, local.slug(toString(node).trim())]) targets.set(`${file}#${id}`, slug);
      waiting = [];
    });
    chapters.push({ file, source });
  }

  const body = chapters.map(({ file, source }) => {
    let text = fixLatinRuns(convertMath(convertLtrParts(keepLtrSpans(splitLongCode(source))), file));
    text = text.replace(ANCHOR, '');
    text = text.replace(FIGURE, (_, img, caption) => {
      const image = img.replace(/src="([^"]+)"/u, (_m, src) => `src="${posix.join(outFromRoot, posix.dirname(file), src)}"`).replace(/ width="[^"]*"/u, '');
      return `<figure class="diagram">${image}${caption ? `<figcaption>${caption.trim()}</figcaption>` : ''}</figure>`;
    });
    const edits = [];
    const toFigure = (src, alt) => `<figure class="diagram"><img src="${posix.join(outFromRoot, posix.dirname(file), src)}" alt="${alt.replace(/"/gu, '&quot;')}"></figure>`;
    visit(parser.parse(text), 'image', (node) => {
      if (/^https?:/u.test(node.url)) throw new Error(`${file}:${node.position.start.line}: remote image: ${node.url}`);
      edits.push({ start: node.position.start.offset, end: node.position.end.offset, text: toFigure(node.url, node.alt ?? '') });
    });
    visit(parser.parse(text), 'link', (node) => {
      if (/^[a-z][a-z\d+.-]*:/iu.test(node.url)) return;
      const [path, hash] = decodeURIComponent(node.url).split('#');
      const target = path ? posix.normalize(posix.join(posix.dirname(file), path)) : file;
      const key = hash ? `${target}#${hash}` : target;
      let url = targets.has(key) ? `#${targets.get(key)}` : null;
      const found = existsSync(join(root, target));
      if (!url && (allowMissing || (found && !hash))) url = new URL(target, `${repositoryBlob}/`).href;
      if (!url) throw new Error(`${file}:${node.position.start.line}: link target not found: ${node.url}`);
      const raw = text.slice(node.position.start.offset, node.position.end.offset);
      const at = raw.lastIndexOf(`](`);
      edits.push({ start: node.position.start.offset, end: node.position.end.offset, text: `${raw.slice(0, at)}](${url.startsWith('#') ? encodeURI(url) : url})` });
    });
    return splice(text, edits).trim();
  });
  // README Press needs a level-one contents heading between the introduction and chapter one.
  const merged = [body[0], '# فهرست مطالب', ...body.slice(1)].join('\n\n');
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, 'book.md'), merged);
  return { files, chapters: files.slice(1) };
}

/** Copies the lapis-rtl theme and adds the KaTeX fonts and rules. */
export function buildTheme({ outDir, extraCss }) {
  const theme = join(outDir, 'theme');
  rmSync(theme, { recursive: true, force: true });
  const press = resolve(dirname(fileURLToPath(import.meta.resolve('readme-press'))), '..');
  cpSync(join(press, 'themes/lapis-rtl'), theme, { recursive: true });
  const dist = dirname(fileURLToPath(import.meta.resolve('katex')));
  cpSync(join(dist, 'fonts'), join(theme, 'fonts/katex'), { recursive: true, filter: (f) => !/\.(?:ttf|woff)$/u.test(f) });
  const css = readFileSync(join(dist, 'katex.css'), 'utf8')
    .replace(/,\s*url\([^)]*\.(?:woff|ttf)\)\s*format\(["'](?:woff|truetype)["']\)/gu, '')
    .replace(/url\((["']?)fonts\//gu, 'url($1fonts/katex/');
  writeFileSync(join(theme, 'book.css'), `${readFileSync(join(theme, 'book.css'), 'utf8')}\n${css}\n${readFileSync(extraCss, 'utf8')}`);
  return theme;
}

const TEXT_WIDTH_MM = 138; // 17 cm page, two 16 mm margins
const NESTED_WIDTH_MM = 118; // inside a list, a callout or an answer box
const SMALLEST_SCALE = 0.8;

/** Shrinks display formulas that are a little too wide. Stops the build for the others. */
export async function fitDisplayMath({ outDir, executablePath }) {
  const file = join(outDir, 'book.md');
  const source = readFileSync(file, 'utf8');
  const blocks = source.match(/<figure class="math-block"[\s\S]*?<\/figure>/gu) ?? [];
  const page = join(outDir, 'theme/measure.html');
  writeFileSync(page, `<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><link rel="stylesheet" href="book.css"><style>figure.math-block{width:max-content}</style><body>${blocks.join('')}</body></html>`);
  const browser = await chromium.launch({ executablePath });
  try {
    const tab = await browser.newPage();
    await tab.goto(pathToFileURL(page).href);
    await tab.evaluate(() => document.fonts.ready);
    const widths = await tab.evaluate(() => [...document.querySelectorAll('figure.math-block')].map((e) => ({
      mm: e.getBoundingClientRect().width / 96 * 25.4, nested: 'nested' in e.dataset, where: e.dataset.where,
    })));
    let next = 0;
    const tooWide = [];
    const fitted = source.replace(/<figure class="math-block"[^>]*>/gu, () => {
      const { mm, nested, where } = widths[next++];
      const scale = Math.min(1, (nested ? NESTED_WIDTH_MM : TEXT_WIDTH_MM) / mm);
      if (scale < SMALLEST_SCALE) tooWide.push(`${where}: formula is ${Math.round(mm)} mm wide`);
      return scale < 1 ? `<figure class="math-block" style="font-size:${(1.04 * scale * 0.995).toFixed(3)}em">` : '<figure class="math-block">';
    });
    if (tooWide.length) throw new Error(`Split these formulas over lines with aligned:\n${tooWide.join('\n')}`);
    writeFileSync(file, fitted);
    return widths;
  } finally {
    await browser.close();
    rmSync(page, { force: true });
  }
}
