// Make one PDF source from the book pages. Set the formulas before the layout.
//
// README Press 0.4.0 has no math support. Its bidi pass leaves <bdi> subtrees alone, so each
// formula becomes KaTeX HTML inside <bdi dir="ltr">. The engine itself is not changed.
import { existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { basename, dirname, join, posix } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import katex from 'katex';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import { SKIP, visit } from 'unist-util-visit';
import { toString } from 'mdast-util-to-string';
import { GithubSlugger } from 'readme-press';
import { bookLink, cleanTitle as clean, readBook } from './parts.mjs';
import { imageAttributes, imageTag, UI_ICON } from './github-page.mjs';

const fromPress = createRequire(realpathSync(fileURLToPath(import.meta.resolve('readme-press'))));
const sharp = fromPress('sharp');
const { default: puppeteer } = await import(pathToFileURL(fromPress.resolve('puppeteer')).href);
const parser = unified().use(remarkParse).use(remarkGfm);
const WEB_ONLY = /<!-- web-only:start -->((?:(?!<!-- web-only:start -->)[\s\S])*?)<!-- web-only:end -->\n*/gu;
function withoutWebParts(page) {
  const text = page.replace(WEB_ONLY, '');
  const lost = text.match(/^.*web-only:(?:start|end).*$/mu);
  if (lost) throw new Error(`Line ${page.slice(0, page.indexOf(lost[0])).split('\n').length}: each web-only:start needs a web-only:end`);
  return text;
}
const ANCHOR = /<a (?:id|name)="([^"]+)"><\/a>/gu;
const ANCHOR_OPEN = /^<a (?:id|name)="([^"]+)">/u;
const FIGURE = /<p align="center">\s*(<img\s[^>]+>)(?:\s*<br\s*\/?>\s*<em>([\s\S]*?)<\/em>)?\s*<\/p>/gu;

function renderMath(tex, displayMode, where, nested = false) {
  let html;
  try {
    // A long list of numbers may wrap after a comma.
    const list = !displayMode && tex.split(',').length > 4 ? tex.replace(/, /gu, ',\\allowbreak ') : tex;
    html = katex.renderToString(list, { displayMode, output: 'html', throwOnError: true, strict: 'ignore' });
  } catch (error) {
    throw new Error(`${where}: ${error.message}`);
  }
  const long = html.replace(/<[^>]*>|&[^;]*;/gu, '').length > 40; // it may wrap after an operator
  // Text between inline tags is still Markdown, so encode every active character.
  html = html.replace(/\s*\n\s*/gu, ' ').replace(/>([^<]+)</gu, (_, text) => `>${text
    .replace(/&(?:#\d+|#x[\da-f]+|\w+);|[!-/:-@[-`{-~]/giu, (c) => (c.length > 1 ? c : `&#${c.codePointAt(0)};`))}<`);
  html = html.replaceAll('|', '&#124;');
  // Chrome gives hidden KaTeX letters no tag. furnish() in dress.mjs puts this text on an invisible picture for a screen reader.
  const words = tex.replace(/\s+/gu, ' ').trim().replace(/[^\p{L}\p{N} ]/gu, (c) => `&#${c.codePointAt(0)};`);
  html = html.replace('<span class="katex">', () => `<span class="katex" data-tex="${words}">`);
  return displayMode
    ? `<figure class="math-block" data-where="${escapeHtml(where)}"${nested ? ' data-nested' : ''}><bdi dir="ltr">${html}</bdi></figure>`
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
  [/[A-Za-zÀ-ÖØ-öø-ɏ]*(?:['’](?=[a-z])|[À-ÖØ-öø-ɏ])[A-Za-zÀ-ÖØ-öø-ɏ]*(?: [A-Za-z0-9]+)*/gu, '<bdi dir="ltr">$&</bdi>'],
  // "(RAG + نقل‌قول)" and "RAG/جست‌وجو": the sign stands between the two words, not at the other side of the name.
  [/([A-Za-z0-9])( \+|\/)(?= ?[\u0600-\u06ff])/gu, '$1<!-- -->$2'],
  // Names and quantities that must not break at the end of a line.
  [/\b(?:Apple )?(?:RTX \d{4}|[HB]\d00 SXM|DGX Spark|M\d (?:Pro|Max|Ultra))\b/gu, '<bdi dir="ltr" class="keep">$&</bdi>'],
  [/([۰-۹]) (?=[KMGT]i?B\b|TFLOP|kW\b|W\b)/gu, '$1\u00a0'],
  [/(?<![\u0600-\u06ff\u200c])(فصل|بخش) (?=[۰-۹])/gu, '$1\u00a0'],
];
const PERSIAN = /[\u0600-\u06ff]/u;

function fixLatinRuns(source) {
  const edits = [];
  visit(parser.parse(source), (node, _index, parent) => {
    if (node.type === 'heading') {
      // README Press keeps only the text of a heading, so the address of its link goes under it.
      let link = null;
      visit(node, 'link', (inside) => { link = inside; });
      if (/^https?:/u.test(link?.url)) edits.push({ start: node.position.end.offset, end: node.position.end.offset, text: `\n\n<p class="address"><a href="${link.url}">${link.url.replace(/^https?:\/\/|\/$/gu, '')}</a></p>\n` });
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
const PIECE = /[\u0600-\u06ff\u200c]+(?:[|:.,،؛؟!()«»0-9A-Za-z_/-]*(?: [|:.,،؛؟!()«»0-9A-Za-z_/-]+)* ?[\u0600-\u06ff\u200c]+)*[.:،؛؟!]*/gu;
const isolatePersian = (text) => text.replace(PIECE, '<bdi dir="rtl">$&</bdi>');

const FIT = 86; // characters of printed output in one line, with the font of theme.css
/** A wider block gets a smaller font. */
function smallerWhenWide(text) {
  const latin = text.split('\n').filter((line) => !/[\u0600-\u06ff]/u.test(line)); // Persian letters are narrower
  const widest = Math.max(0, ...latin.map((line) => line.length));
  return widest > FIT ? ` style="font-size: ${(6.85 * FIT / widest).toFixed(2)}pt"` : '';
}

const GAP = '\n\n\n';
/** Cuts at the empty lines that are nearest to the middle. */
function twoParts(code) {
  const parts = code.split(GAP);
  const cuts = parts.slice(1).map((_, i) => [parts.slice(0, i + 1).join(GAP), parts.slice(i + 1).join(GAP)]);
  return cuts.sort((a, b) => Math.abs(a[0].length - a[1].length) - Math.abs(b[0].length - b[1].length))[0];
}

/** A long excerpt with two definitions becomes two boxes, so a page break falls between them. */
const splitLongCode = (source) => source.replace(/^(<!-- src: [^\n]*-->\n)?```python\n([\s\S]*?)\n```$/gmu, (block, name = '', code) => (
  code.split('\n').length > 24 && code.includes('\n\n\n') ? `${name}\`\`\`python\n${twoParts(code).join(`\n\`\`\`\n\n${name}\`\`\`python\n`)}\n\`\`\`` : block));

/** README Press drops every <div>, and it can take an output block for a prompt. Fix both here. */
function convertLtrParts(source) {
  return source.replace(/<div dir="ltr">\n\n(?:<!--(?! src:)[^\n]*-->\n)?([\s\S]*?)\n\n<\/div>/gu, (_, inner) => {
    if (!inner.startsWith('```')) return `<section dir="ltr">\n\n${inner}\n\n</section>`;
    return inner.replace(/^```(\w*)\n([\s\S]*?)\n```$/gmu, (block, lang, text) => (lang && lang !== 'text' ? block
      : `<pre class="example example--ltr output" dir="ltr"${smallerWhenWide(text)}>${isolatePersian(escapeHtml(text))}</pre>`));
  });
}

function splice(source, edits) {
  let out = source;
  for (const { start, end, text } of edits.sort((a, b) => b.start - a.start)) out = out.slice(0, start) + text + out.slice(end);
  return out;
}

/** Replaces $`...`$ and ```math with KaTeX HTML. Code fences are never touched. */
function convertMath(source) {
  const edits = [];
  visit(parser.parse(source), ['inlineCode', 'code'], (node, _index, parent) => {
    const { start, end } = node.position;
    const where = `the formula ${node.value.slice(0, 60)}`;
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

/** A paragraph that is only bold text is a small title. It gets a class, so it does not stay alone at the end of a page. */
function markLabels(source) {
  const edits = [];
  let open = 0;
  for (const node of parser.parse(source).children) {
    if (node.type === 'html') open += (node.value.match(/<section\b/gu)?.length ?? 0) - (node.value.match(/<\/section>/gu)?.length ?? 0);
    const rest = node.type === 'paragraph' && node.children.filter((c) => c.type !== 'strong' && c.type !== 'html');
    if (open || !rest || rest.length === node.children.length || rest.some((c) => c.type !== 'text' || /[\p{L}\p{N}]/u.test(c.value))) continue;
    const { start, end } = node.position;
    edits.push({ start: start.offset, end: end.offset, text: `<section class="label">\n\n${source.slice(start.offset, end.offset)}\n\n</section>\n` }); // Markdown starts after an empty line
  }
  return splice(source, edits);
}

/** Record the line numbers before we remove the web layout or split a long example. */
function pageLinks({ source, tree, file: origin }, targets, root, file, repositoryBlob) {
  const edits = [];
  // A heading number can change after the merge. Use a stable anchor for those links.
  visit(tree, 'link', ({ url, position }) => {
    const { path, hash, missing, id } = bookLink(origin, url, (target) => targets.get(target));
    if (missing) throw new Error(`Link target not found: ${file} -> ${url}`);
    if (id === null) throw new Error(`Use a permanent anchor for ${url}. The heading ID changes in print.`);
    if (!id || (!path && id === hash)) return;
    const raw = source.slice(position.start.offset, position.end.offset);
    const start = position.start.offset + raw.lastIndexOf('](') + 2;
    edits.push({ start, end: position.end.offset - 1, text: `#${encodeURI(id)}` });
  });
  visit(tree, 'code', ({ lang, position }, index, parent) => {
    if (!['python', 'bash', 'json', 'powershell'].includes(lang)) return;
    const { start, end } = position, before = parent.children[index - 1];
    const src = before?.type === 'html' && before.value.match(/^<!-- src: ([\w./-]+\.py)(#[\w-]+)? -->$/u);
    let link = `${repositoryBlob}/${file}?plain=1#L${start.line + 1}-L${end.line - 1}`;
    if (src) {
      const path = posix.join(file.startsWith('engineering/') ? 'engineering/code' : posix.dirname(file), src[1]);
      if (src[1].includes('..') || !existsSync(join(root, path))) throw new Error(`No example at ${path}`);
      link = `${repositoryBlob}/${path}`;
    }
    const label = src ? src[1] + (src[2] ?? '') : lang;
    // README Press prints PowerShell as plain text, without a title bar.
    const text = lang === 'powershell' ? `[دستورهای پاورشل](${link})\n\n` : `<!-- src: ${label} ${link} -->\n`;
    edits.push({ start: src ? before.position.start.offset : start.offset, end: start.offset, text });
  });
  return splice(source, edits);
}

export function joinParts(root, file, repositoryBlob) {
  const pages = readBook(join(root, file));
  const targets = new Map(pages.map((page) => [page.file, page.ids]));
  const bodies = [];
  for (const page of pages) {
    const path = posix.join(posix.dirname(file), basename(page.file));
    const text = withoutWebParts(pageLinks(page, targets, root, path, repositoryBlob));
    const body = text.match(/^<div dir="rtl">\n\n([\s\S]*)\n\n<\/div>\s*$/u);
    if (!body) throw new Error(`${path}: wrap this page in one RTL div.`);
    // Icon IDs belong to one web page. Remove them before the pages become one book.
    bodies.push(body[1].trimEnd().replace(UI_ICON, '$1')
      .replace(/<picture>(?:<source [^>]*>)?(<img [^>]*images\/ui\/[^>]*>)<\/picture>/gu, '$1'));
  }
  return `<div dir="rtl">\n\n${bodies.join('\n\n')}\n\n</div>\n`;
}

/** file: the page of a book. change: gives its text other clothes. onlyChapters: [from, to] for a sample.
    pictures: a folder with a white copy of each picture, for paper. floats: the pictures that go to the top of the next page. */
export async function buildSource({ root, file, outDir, repositoryBlob, change, onlyChapters = null, pictures = null, floats = [] }) {
  // Transparent corners cost much space in a PDF. So each picture becomes a PNG without them, and theme.css cuts the corners.
  const images = new Map();
  const imagePath = (url) => {
    const [src] = url.split('#');
    const name = `pictures/${basename(src).replace(/\.\w+$/u, '.png')}`;
    images.set(name, pictures ? join(root, pictures, basename(src)) : join(root, dirname(file), src));
    return name;
  };
  const source = change(joinParts(root, file, repositoryBlob));
  // Names from <a id> point to the heading after them. The PDF only links to headings.
  const slugger = new GithubSlugger(), targets = new Map(), chapters = [];
  let waiting = [];
  const document = parser.parse(source);
  const words = (node) => toString(node, { includeHtml: false, includeImageAlt: false }).trim();
  for (const node of document.children) { // the PDF has no place for a name that stands in the middle of a section
    if (node.type === 'heading') waiting = [];
    else if (waiting.length && words(node)) throw new Error(`Put <a id="${waiting[0]}"> on the line before a heading. The PDF cannot link to another place.`);
    visit(node, 'html', (inside) => { const id = inside.value.match(ANCHOR_OPEN)?.[1]; if (id) waiting.push(id); });
  }
  if (waiting.length) throw new Error(`No heading comes after <a id="${waiting[0]}">.`);
  visit(document, (node) => {
    const id = node.type === 'html' && node.value.match(ANCHOR_OPEN)?.[1];
    if (id) waiting.push(id);
    if (node.type !== 'heading') return;
    const slug = slugger.slug(toString(node).trim());
    if (node.depth === 1) chapters.push(slug);
    for (const name of [...waiting, slug]) {
      if (targets.has(name)) throw new Error(`Duplicate PDF anchor: #${name}`);
      targets.set(name, slug);
    }
    waiting = [];
  });

  let text = fixLatinRuns(convertMath(convertLtrParts(keepLtrSpans(splitLongCode(source)))));
  text = text.replace(ANCHOR, '');
  text = text.replace(FIGURE, (_, img, caption) => {
    const { src, width, height, ...attrs } = imageAttributes(img);
    if (!src) throw new Error(`The image needs a quoted src. ${img.slice(0, 160)}`);
    const path = imagePath(src), name = basename(path, '.png');
    const image = imageTag({ src: path, ...attrs });
    return `<figure class="diagram${floats.includes(name) ? ' diagram--top' : ''}" data-name="${name}">${image}${caption ? `<figcaption>${caption.trim()}</figcaption>` : ''}</figure>`;
  });
  const unknown = floats.filter((name) => !images.has(`pictures/${name}.png`));
  if (unknown.length && !onlyChapters) throw new Error(`These names in "floats" are not pictures of this book: ${unknown.join(', ')}`);
  const missing = [...images.values()].filter((path) => !existsSync(path));
  if (missing.length) throw new Error(`These pictures are missing. Run "npm run figures" first.\n${missing.join('\n')}`);
  const edits = [], tree = parser.parse(text);
  visit(tree, 'image', (node) => { throw new Error(`Write this picture as <p align="center"><img>, like the others: ${node.url}`); });
  visit(tree, 'link', (node) => {
    if (/^[a-z][a-z\d+.-]*:/iu.test(node.url)) return;
    const [path, hash] = decodeURIComponent(node.url).split('#');
    const target = path && posix.normalize(posix.join(posix.dirname(file), path));
    let url = !path && targets.has(hash) ? `#${encodeURI(targets.get(hash))}` : null;
    // README Press removes the second heading. Keep a self-link until dress adds the new contents.
    if (url && targets.get(hash) === chapters[1]) url = `book.md${url}`;
    if (path && existsSync(join(root, target))) {
      const base = statSync(join(root, target)).isDirectory() ? repositoryBlob.replace(/\/blob\/([^/]+)$/u, '/tree/$1') : repositoryBlob;
      url = new URL(target, `${base}/`).href + (hash ? `#${encodeURI(hash)}` : '');
    }
    if (!url) throw new Error(`Link target not found: ${node.url}`);
    const raw = text.slice(node.position.start.offset, node.position.end.offset);
    edits.push({ start: node.position.start.offset, end: node.position.end.offset, text: `${raw.slice(0, raw.lastIndexOf(']('))}](${url})` });
  });
  let merged = markLabels(splice(text, edits).trim());
  if (onlyChapters) { // a sample: the introduction, the contents list and some chapters
    const heads = parser.parse(merged).children.filter((n) => n.type === 'heading' && n.depth === 1).map((n) => n.position.start.offset);
    merged = merged.slice(0, heads[2]) + merged.slice(heads[onlyChapters[0] + 1], heads[onlyChapters[1] + 2]);
    const here = new Set(), names = new GithubSlugger();
    visit(parser.parse(merged), 'heading', (node) => { here.add(names.slug(toString(node).trim())); });
    merged = merged.replace(/\]\(#([^)\s]+)\)/gu, (all, slug) => (here.has(decodeURIComponent(slug)) ? all : `](${repositoryBlob}/${file})`));
  }
  const lost = merged.match(/<\/(?:p|section|figure|pre|table|nav)>\n(?=[^\s<]).*/u);
  if (lost) throw new Error(`Markdown needs an empty line after an element: ${lost[0].slice(0, 160)}`);
  rmSync(join(outDir, 'pictures'), { recursive: true, force: true });
  mkdirSync(join(outDir, 'pictures'), { recursive: true });
  await Promise.all([...images].map(([name, from]) => sharp(from).flatten({ background: '#ffffff' }).png({ compressionLevel: 9 }).toFile(join(outDir, name))));
  writeFileSync(join(outDir, 'book.md'), merged);
}

/** The figures in .build do not change with the code that draws them. */
export function warnOldFigures(root, code, pictures) {
  if (!existsSync(join(root, pictures))) return; // buildSource tells what is missing
  const times = (folder, end) => readdirSync(join(root, folder)).filter((f) => f.endsWith(end)).map((f) => statSync(join(root, folder, f)).mtimeMs);
  if (Math.max(...code.flatMap((folder) => times(folder, '.py'))) > Math.min(...times(pictures, '.webp'))) console.warn(`The code of the figures is newer than ${pictures}. Run "npm run figures".`);
}

/** The chapters of each part, and a short contents list with page numbers at the start of each chapter. */
export function addContents({ outDir, starts, skip = [] }) {
  const file = join(outDir, 'book.md'), source = readFileSync(file, 'utf8'), slugger = new GithubSlugger();
  const chapters = [];
  for (const node of parser.parse(source).children) {
    if (node.type !== 'heading') continue;
    const title = toString(node).trim(), slug = slugger.slug(title);
    if (node.depth === 1) chapters.push({ title: clean(title), end: node.position.end.offset, sections: [] });
    else if (node.depth === 2) chapters.at(-1)?.sections.push({ title: clean(title), slug });
  }
  const parts = [];
  const found = [];
  for (const chapter of chapters) {
    const start = starts.find(({ startHeading }) => chapter.title.startsWith(clean(startHeading)));
    if (start) { found.push(start); parts.push({ title: start.title, chapters: [] }); }
    if (parts.length) { parts.at(-1).chapters.push(chapter.title); chapter.part = parts.length; }
  }
  const edits = chapters.filter((c) => c.part).map(({ end, sections }) => {
    const shown = sections.filter((s) => !skip.includes(s.title));
    const rows = shown.map((s) => `<a class="plain" href="#${encodeURI(s.slug)}"><span>${escapeHtml(s.title)}</span></a>`).join('');
    return shown.length > 2 ? { start: end, end, text: `\n\n<nav class="mini-toc">${rows}</nav>\n` } : null;
  }).filter(Boolean);
  writeFileSync(file, splice(source, edits));
  return { parts, found, rules: chapters.filter((c) => c.part).map((c) => ({ label: c.title, titleStartsWith: c.title, className: `in-part-${c.part}` })) };
}

const TEXT_WIDTH_MM = 134; // 17 cm page, two 18 mm margins
const NESTED_WIDTH_MM = 114; // inside a list, a callout or an answer box
const SMALLEST_SCALE = 0.8;

/** Shrinks display formulas that are a little too wide. Stops the build for the others. */
export async function fitDisplayMath({ outDir }) {
  const file = join(outDir, 'book.md');
  const source = readFileSync(file, 'utf8');
  const blocks = source.match(/<figure class="math-block"[\s\S]*?<\/figure>/gu) ?? [];
  if (!blocks.length) return;
  const page = join(outDir, 'theme/measure.html');
  writeFileSync(page, `<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><link rel="stylesheet" href="book.css"><style>figure.math-block{width:max-content}</style><body>${blocks.join('')}</body></html>`);
  const browser = await puppeteer.launch({ args: process.env.CI ? ['--no-sandbox'] : [] }); // README Press does the same: a runner of GitHub has no sandbox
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
  } finally {
    await browser.close();
    rmSync(page, { force: true });
  }
}
