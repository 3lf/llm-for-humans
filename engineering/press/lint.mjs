// Checks chapter files for patterns that break on GitHub or in the PDF.
// Usage: node lint.mjs FILE.md [FILE.md ...]   (exit code 1 when there is an error)
import { existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import katex from 'katex';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import { visit } from 'unist-util-visit';

const parser = unified().use(remarkParse).use(remarkGfm);
const ARABIC = /(?=\p{Script=Arabic})\p{Letter}/u;
const STRONG = /[A-Za-z\u0370-\u03ff\u0400-\u04ff]|(?=\p{Script=Arabic})\p{Letter}/u;
const BLOCKED = /\\(operatorname\*?|DeclareMathOperator|newcommand|renewcommand|def|bm|phantom|hphantom|vphantom|unicode|style|class|cssId|require|href|label|ref|eqref)(?![A-Za-z])/gu;
const LOSES_STYLE = /\\(mathbb|mathcal|mathbf|boldsymbol|mathit|mathsf|mathtt|texttt|textbf|tag|boxed|hline)(?![A-Za-z])/gu;
const PLAIN_LANGS = new Set(['', 'text', 'txt', 'plain', 'prompt', 'output']);

export function lint(file) {
  const source = readFileSync(file, 'utf8');
  const tree = parser.parse(source);
  const found = [];
  const add = (level, node, message) => found.push({ level, line: node?.position?.start.line ?? 1, message });
  const isMath = (n) => n.type === 'inlineCode' && source[n.position.start.offset - 1] === '$' && source[n.position.end.offset] === '$';
  const checkTex = (tex, node, displayMode) => {
    for (const [, name] of tex.matchAll(BLOCKED)) add('error', node, `\\${name} does not work on GitHub`);
    for (const [, name] of tex.matchAll(LOSES_STYLE)) add('warn', node, `\\${name} loses its look on GitHub in Chrome; use a Unicode letter or \\mathrm`);
    if (/<[A-Za-z/!?]/u.test(tex)) add('error', node, 'GitHub reads "<" before a letter in a formula as an HTML tag; write \\lt');
    try { katex.renderToString(tex, { displayMode, strict: 'ignore' }); } catch (e) { add('error', node, `KaTeX: ${e.message}`); }
  };
  const flat = (node) => {
    let text = '';
    visit(node, (n) => {
      if (n.type === 'text') text += n.value.replace(/^\$|\$$/gu, '');
      else if (n.type === 'inlineCode') text += isMath(n) ? 'x' : n.value;
      else if (n.type === 'break') text += '\n';
    });
    return text;
  };

  const size = statSync(file).size;
  if (size > 500 * 1024) add('error', null, `file is ${Math.round(size / 1024)} KiB; GitHub cuts a README at 500 KiB`);
  else if (size > 200 * 1024) add('warn', null, `file is ${Math.round(size / 1024)} KiB; split the chapter`);
  if (/[\u200e\u200f\u202a-\u202e\u2066-\u2069]/u.test(source)) add('error', null, 'invisible direction control character');
  const open = (source.match(/<div[\s>]/gu) ?? []).length;
  if (open !== (source.match(/<\/div>/gu) ?? []).length) add('error', null, '<div> and </div> counts differ');
  if (!/^<div dir="rtl">\n\n/u.test(source)) add('error', null, 'file must start with <div dir="rtl"> and an empty line');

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
    if (node.type === 'text') {
      if (/\$\$/u.test(node.value)) add('error', node, '$$ loses \\, \\; \\{ on GitHub; use a ```math block');
      else if (/\$(?:[^\s$][^$]*)?[^\s$]\$(?![\dA-Za-z])/u.test(node.value.replace(/^\$|\$$/gu, ''))) add('error', node, 'use $`...`$ and not $...$');
      if (/\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]/u.test(node.value)) add('error', node, 'GitHub alerts do not work inside <div dir="rtl">');
    }
    if (node.type === 'link') visit(node, 'inlineCode', (n) => { if (isMath(n)) add('error', n, 'formula inside a link does not render'); });
    if (node.type === 'heading') {
      visit(node, (n) => {
        if (n.type === 'html') add('error', n, 'no HTML in a heading; put <a id> on the line before it');
        if (n.type === 'inlineCode') add(isMath(n) ? 'error' : 'warn', n, 'formula or code in a heading is lost in the PDF');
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
    if (node.type === 'image' || (node.type === 'html' && /<img /u.test(node.value))) {
      const list = node.type === 'image' ? [{ src: node.url, alt: node.alt }]
        : [...node.value.matchAll(/<img [^>]*>/gu)].map(([t]) => ({ src: t.match(/src="([^"]*)"/u)?.[1], alt: t.match(/alt="([^"]*)"/u)?.[1] }));
      for (const { src, alt } of list) {
        if (!alt) add('error', node, `image without alt text: ${src}`);
        if (src && !/^https?:/u.test(src) && !existsSync(join(dirname(file), src))) add('error', node, `image file not found: ${src}`);
        if (/\.svg$/u.test(src ?? '')) add('warn', node, 'embed the PNG, not the SVG, when the figure has Persian text');
      }
    }
  });
  return found;
}

if (process.argv[1]?.endsWith('lint.mjs')) {
  let errors = 0;
  for (const file of process.argv.slice(2)) {
    for (const { level, line, message } of lint(file)) {
      console.log(`${file}:${line}: ${level}: ${message}`);
      if (level === 'error') errors += 1;
    }
  }
  console.log(`${errors} error(s)`);
  process.exit(errors ? 1 : 0);
}
