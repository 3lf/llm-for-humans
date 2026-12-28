// Checks the page of a book for patterns that break on GitHub or in the PDF.
// Usage: node lint.mjs FILE.md [FILE.md ...]   (exit code 1 when there is an error)
import { existsSync, statSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import katex from 'katex';
import { visit } from 'unist-util-visit';
import { bookLink, readBook, readPage } from './parts.mjs';
import { IMAGE_TAG, imageAttributes, UI_ICON } from './github-page.mjs';
import { codeNotes } from './code-notes.mjs';

const ARABIC = /(?=\p{Script=Arabic})\p{Letter}/u;
const STRONG = /[A-Za-z\u0370-\u03ff\u0400-\u04ff]|(?=\p{Script=Arabic})\p{Letter}/u;
const BLOCKED = /\\(operatorname\*?|DeclareMathOperator|newcommand|renewcommand|def|bm|phantom|hphantom|vphantom|unicode|style|class|cssId|require|href|label|ref|eqref)(?![A-Za-z])/gu;
const LOSES_STYLE = /\\(mathbb|mathcal|mathbf|boldsymbol|mathit|mathsf|mathtt|texttt|textbf|tag|boxed|hline)(?![A-Za-z])/gu;
const PLAIN_LANGS = new Set(['', 'text', 'txt', 'plain', 'prompt', 'output']);

export function lint(file) {
  const pages = readBook(file);
  const targets = new Map(pages.map((page) => [page.file, page.ids]));
  const pictures = new Set();
  const found = pages.flatMap((page) => lintPage(page, targets, pictures));
  // Count each image once, even if several parts use it.
  const weight = [...pictures].reduce((sum, path) => sum + statSync(path).size, 0) / 1e6;
  const engineering = pages.length > 1 && basename(dirname(pages[0].file)) === 'engineering';
  const most = engineering ? 6 : 4.5;
  if (weight > most) found.push({ file, level: 'error', line: 1, message: `the pictures have ${weight.toFixed(1)} MB, and ${most} MB is the limit for this book` });
  if (engineering) {
    for (const note of lostNotes(pages.map((p) => p.source).join('\n'))) {
      found.push({ file: 'press/code-notes.mjs', level: 'error', line: 1, message: `this note needs one line in the book: ${note}` });
    }
  }
  return found;
}

function lintPage({ file, source, tree }, targets, pictures) {
  const found = [];
  const add = (level, node, message) => found.push({ file, level, line: node?.position?.start.line ?? 1, message });
  const isMath = (n) => n.type === 'inlineCode' && source[n.position.start.offset - 1] === '$' && source[n.position.end.offset] === '$';
  const checkTex = (tex, node, displayMode) => {
    for (const [, name] of tex.matchAll(BLOCKED)) add('error', node, `\\${name} does not work on GitHub`);
    for (const [, name] of tex.matchAll(LOSES_STYLE)) add('warn', node, `\\${name} loses its look on GitHub in Chrome; use a Unicode letter or \\mathrm`);
    if (/<[A-Za-z/!?]/u.test(tex)) add('error', node, 'GitHub reads "<" before a letter in a formula as an HTML tag; write \\lt');
    try { katex.renderToString(tex, { displayMode, strict: 'ignore' }); } catch (e) { add('error', node, `KaTeX: ${e.message}`); }
  };
  const flat = (node) => {
    let text = '', ltr = null; // <code dir="ltr"> and <span dir="ltr"> have their own direction, so their text does not count
    visit(node, (n) => {
      if (n.type === 'html') {
        if (ltr) { if (n.value === `</${ltr}>`) ltr = null; } else ltr = n.value.match(/^<(code|span|bdi) dir="ltr">$/u)?.[1] ?? null;
        return;
      }
      if (ltr) return;
      if (n.type === 'text') text += n.value.replace(/^\$|\$$/gu, '');
      else if (n.type === 'inlineCode') text += isMath(n) ? 'x' : n.value;
      else if (n.type === 'break') text += '\n';
    });
    return text;
  };

  // GitHub counts every formula of a page as one, and every { as one more. After 2,000 it shows an error in the place of a formula.
  let cost = 0;
  visit(tree, ['inlineCode', 'code'], (n) => { if (n.lang === 'math' || (n.type === 'inlineCode' && isMath(n))) cost += n.value.split('{').length; });
  if (cost > 1000) add('info', null, `the formulas cost ${cost} of the 2000 that GitHub shows on a page`);
  if (cost > 2000) add('error', null, `too many formulas: write a sign of one letter as a letter (𝑘), and x_\\text{kv} in the place of x_{\\text{kv}}`);
  if (/[\u200e\u200f\u202a-\u202e\u2066-\u2069]/u.test(source)) add('error', null, 'invisible direction control character');
  // A bare icon becomes a file link on GitHub. The mobile app can skip images inside <picture>.
  let fence = false;
  source.split('\n').forEach((text, i) => {
    if (/^\s*```/u.test(text)) fence = !fence;
    else if (!fence && /<img [^>]*images\/ui\//u.test(text.replace(UI_ICON, '').replace(/<a [^>]*\bhref="[^"]+"[^>]*>.*?<\/a>/gu, ''))) {
      add('error', { position: { start: { line: i + 1 } } }, 'an icon needs a link or an anchor with a unique ID such as <a id="ico1">');
    }
  });
  const open = (source.match(/<div[\s>]/gu) ?? []).length;
  if (open !== (source.match(/<\/div>/gu) ?? []).length) add('error', null, '<div> and </div> counts differ');
  if (!/^<div dir="rtl">\n\n/u.test(source)) add('error', null, 'file must start with <div dir="rtl"> and an empty line');

  // GitHub gives each file its own heading IDs.
  const lookup = (path) => {
    if (!targets.has(path) && existsSync(path)) targets.set(path, readPage(path).ids);
    return targets.get(path);
  };
  const checkLink = (node, url) => {
    const { path, target, missing, id } = bookLink(file, url, lookup);
    if (path && !existsSync(target)) add('error', node, `link to a missing file: ${path}`);
    else if (missing) add('error', node, `no heading for this link: ${url}`);
    else if (node.type === 'link' && id === null) add('error', node, `use a permanent anchor for ${url}`);
  };
  visit(tree, (node) => {
    if (node.type === 'link') checkLink(node, node.url);
    if (node.type === 'html') for (const [, , url] of node.value.matchAll(/<a [^>]*href\s*=\s*(["'])(.*?)\1/gu)) checkLink(node, url);
  });

  // In a list or a <details>, one inline formula stops every ```math block there.
  const hasBoth = (nodes) => {
    let inline = false;
    let block = null;
    for (const root of nodes) visit(root, (n) => {
      if (n.type === 'inlineCode' && isMath(n)) inline = true;
      if (n.type === 'code' && n.lang === 'math') block ??= n;
    });
    return inline && block;
  };
  const mixed = 'a ```math block next to inline formulas in a list or <details> stays raw on GitHub; use a centered $`\\displaystyle ...`$ paragraph';
  visit(tree, 'list', (node) => { const block = hasBoth([node]); if (block) add('error', block, mixed); });
  let opened = -1;
  tree.children.forEach((node, i) => {
    if (node.type !== 'html') return;
    if (node.value.includes('<details')) opened = i;
    if (node.value.includes('</details>') && opened >= 0) {
      const block = hasBoth(tree.children.slice(opened, i));
      if (block) add('error', block, mixed);
      opened = -1;
    }
  });

  // GitHub adds dir="auto" to <p>, but a tight list has no <p>: only its first letter counts.
  const tight = new Set();
  visit(tree, 'list', (list) => {
    if (list.spread || list.children.some((item) => item.spread)) {
      add('error', list, 'loose list: GitHub puts its numbers and bullets on the left; remove the empty lines between items');
      return;
    }
    for (const item of list.children) for (const child of item.children) tight.add(child);
  });

  visit(tree, (node, index, parent) => {
    if (node.type === 'code') {
      const lang = (node.lang ?? '').toLowerCase();
      if (lang === 'math') return checkTex(node.value, node, true);
      const first = node.value.match(STRONG)?.[0];
      if (PLAIN_LANGS.has(lang)) {
        const before = parent.children.slice(0, index).reverse().find((n) => !(n.type === 'html' && n.value.startsWith('<!--')));
        const wrapped = before?.type === 'html' && /<div dir="ltr">\s*$/u.test(before.value);
        if (!wrapped && !(first && ARABIC.test(first))) add('error', node, 'plain fence needs <div dir="ltr"> around it');
      } else if (first && ARABIC.test(first)) add('error', node, 'first letter in this code fence is Persian, so GitHub shows the block right to left');
      return;
    }
    if (node.type === 'inlineCode' && isMath(node)) {
      if (node.value.length > 70 && !node.value.startsWith('\\displaystyle')) add('warn', node, 'long inline formula; use a ```math block');
      return checkTex(node.value, node, false);
    }
    if (node.type === 'inlineCode' && /[A-Za-z]/u.test(node.value) && !ARABIC.test(node.value) && !/^[A-Za-z0-9].*[A-Za-z0-9]$|^.$/su.test(node.value) && !/^(__).*\1$/u.test(node.value)) {
      add('error', node, `the sign at the edge of ${node.value} moves to the other side in Persian text; write <code dir="ltr">`);
    }
    if (node.type === 'text') {
      if (/\$\$/u.test(node.value)) add('error', node, '$$ loses \\, \\; \\{ on GitHub; use a ```math block');
      else if (/\$(?:[^\s$][^$]*)?[^\s$]\$(?![\dA-Za-z])/u.test(node.value.replace(/^\$|\$$/gu, ''))) add('error', node, 'use $`...`$ and not $...$');
      if (/\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]/u.test(node.value)) add('error', node, 'GitHub alerts do not work inside <div dir="rtl">');
    }
    if (node.type === 'link') visit(node, 'inlineCode', (n) => { if (isMath(n)) add('error', n, 'formula inside a link does not render'); });
    if (node.type === 'heading') {
      const start = node.position.start.offset;
      const icons = [...source.slice(start, node.position.end.offset).matchAll(UI_ICON)];
      visit(node, (n) => {
        if (n.type === 'html' && !icons.some((m) => start + m.index <= n.position.start.offset && n.position.end.offset <= start + m.index + m[0].length)) {
          add('error', n, 'no HTML in a heading except an icon. Put a bookmark on the line before it');
        }
        if (n.type === 'inlineCode' && isMath(n)) add('error', n, 'a formula in a heading is lost in the PDF'); // code keeps its words there
      });
    }
    if (['paragraph', 'heading', 'list'].includes(node.type) && !tight.has(node)) {
      const text = flat(node);
      const first = text.match(STRONG)?.[0];
      if (ARABIC.test(text) && first && !ARABIC.test(first)) add('error', node, `${node.type} starts with a Latin word, code or formula, so GitHub shows it left to right: ${text.slice(0, 30)}`);
    }
    if (['paragraph', 'heading', 'tableCell'].includes(node.type)) {
      const text = flat(node);
      for (const m of text.matchAll(/(?<![A-Za-z0-9۰-۹.])[0-9][0-9.,]*[ ]+[A-Za-z]+/gu)) {
        const before = text.slice(0, m.index).match(new RegExp(STRONG.source, 'gu'))?.at(-1);
        if (!before || ARABIC.test(before)) add('error', node, `"${m[0]}" shows with the unit first on GitHub; write Persian digits («۳۲ GB») or $\`32\\ \\mathrm{GB}\`$`);
      }
      if (/(?<![\w۰-۹])[-−][0-9۰-۹]/u.test(text)) add('error', node, 'negative number shows with the sign on the wrong side; write it as a formula');
    }
    if (node.type === 'image' || node.type === 'html') {
      const tags = node.type === 'image' ? [null] : node.value.match(IMAGE_TAG) ?? [];
      for (const tag of tags) {
        const { src, srcset, alt, width, height } = tag ? imageAttributes(tag) : { src: node.url, alt: node.alt };
        const variants = srcset ? srcset.split(',').map((part) => part.trim().split(/\s/u)[0]) : [];
        for (const url of [src, ...variants]) {
          if (!url || /^https?:/u.test(url)) continue;
          const path = join(dirname(file), url.split('#')[0]);
          if (existsSync(path)) pictures.add(path);
          else add('error', node, `image file not found: ${url}`);
        }
        if (srcset === '') add('error', node, 'use a quoted srcset for the image paths');
        if (tag?.startsWith('<source')) {
          if (srcset === undefined && !src) add('error', node, 'a source needs a quoted srcset or src');
          continue;
        }
        if (!src) { add('error', node, 'an image needs a quoted src'); continue; }
        const sized = [width, height].every((n) => /^[1-9]\d*$/u.test(n));
        const badge = /images\/ui\//u.test(src); // only a mark: a screen reader must skip it, so its alt text is empty
        if (badge ? alt === undefined : !alt) add('error', node, `image without alt text: ${src}`);
        // Front cards use responsive widths. Diagrams need both dimensions before GitHub loads them.
        if (!badge && !/^https?:|images\/front\//u.test(src) && !sized) add('error', node, `set the width and height of this image: ${src}`);
        if (!badge && /\.svg$/u.test(src)) add('warn', node, 'an SVG file has no Persian font on GitHub: embed a picture');
      }
    }
  });
  return found;
}

/** Every note of code-notes.mjs belongs to exactly one line of the specialised book. */
export function lostNotes(source) {
  const code = new Map();
  for (const [, name, lines] of source.matchAll(/^<!-- src: (\S+#[\w-]+)[^\n]*-->\n```python\n([\s\S]*?)\n```$/gmu)) code.set(name, [...(code.get(name) ?? []), ...lines.split('\n').map((line) => line.trim())]);
  return Object.entries(codeNotes).flatMap(([name, notes]) => notes.filter(([line]) => code.get(name)?.filter((l) => l === line).length !== 1).map(([line]) => `${name}: ${line}`));
}

if (process.argv[1]?.endsWith('lint.mjs')) {
  if (process.argv.length < 3) { console.error('Usage: node lint.mjs FILE.md [FILE.md ...]'); process.exit(2); }
  let errors = 0;
  for (const file of process.argv.slice(2)) {
    for (const { file: path, level, line, message } of lint(file)) {
      console.log(`${path}:${line}: ${level}: ${message}`);
      if (level === 'error') errors += 1;
    }
  }
  console.log(`${errors} error(s)`);
  process.exit(errors ? 1 : 0);
}
