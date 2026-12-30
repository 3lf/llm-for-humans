import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, posix, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runGithub, runStudy } from 'readme-press';
import { toString } from 'mdast-util-to-string';
import { visit } from 'unist-util-visit';
import { books, readPage, sourceFiles } from './parts.mjs';

const root = resolve(import.meta.dirname, '..');

export const portable = path => path.replaceAll('\\', '/');

export function volumeFiles(book) {
  if (!books.has(book)) throw new Error(`Unknown volume: ${book}`);
  return sourceFiles(join(root, book, 'README.md')).map((path) => portable(relative(root, path)));
}

export function githubSettings() {
  return { files: [...books.keys()].flatMap(volumeFiles), maxBytes: 300_000 };
}

// Press harvests the two-link rows. Declare each joint link once with both roles.
export function combinedTerms(files) {
  const terms = [];
  for (const file of files) {
    const path = join(root, file);
    if (!readFileSync(path, 'utf8').includes('توضیح و مثال')) continue;
    visit(readPage(path).tree, 'tableRow', row => {
      const [head, body] = row.children;
      if (!body) return;
      const link = body.children.find(node => node.type === 'link' && toString(node).trim() === 'توضیح و مثال');
      if (!link) return;
      const labels = [[]];
      for (const node of head.children) {
        if (node.type === 'html' && /^<br\s*\/?\s*>$/iu.test(node.value)) labels.push([]);
        else labels.at(-1).push(node);
      }
      const [term, ...aliases] = labels.map(nodes => toString(nodes, { includeHtml: false }).trim()).filter(Boolean);
      const definition = toString(body.children.slice(0, body.children.indexOf(link)), { includeHtml: false }).trim();
      const target = link.url.startsWith('#') ? file + link.url : posix.join(posix.dirname(file), link.url);
      terms.push({ term, aliases, definition, explanation: target, example: target });
    });
  }
  return terms;
}

function studyMarkdown(markdown) {
  return markdown
    // Press escapes the direction tags around names in rows with two links.
    .replace(/^\| &lt;span dir="ltr"&gt;([^|\n]+?)&lt;\/span&gt;<br>/gmu, '| $1<br>')
    // The book numbers exercises by chapter. A chapter can omit its exercise.
    .replace(/\[تمرین [۰-۹]+\]\((basics\/part-\d+\.md#b(\d+)-try)\)/gu,
      (_, href, n) => `[تمرین ${Number(n).toLocaleString('fa')}](${href})`);
}

function verify(report, context) {
  for (const item of report.diagnostics) console.error(`${item.file}:${item.line} ${item.code} ${item.message}`);
  if (!report.ok) throw new Error(`Check the ${context}.`);
}

async function check(args) {
  const [action, split, out] = args;
  if (args.length && !(action === 'study' && args.length === 1 || action === 'split' && args.length === 3 && split && out)) {
    throw new Error('Usage: node content.mjs [study | split <file> <new-folder>]');
  }
  const settings = githubSettings();
  const folder = mkdtempSync(join(tmpdir(), 'books-'));
  const configFile = join(folder, 'config.json');
  try {
    if (action !== 'study') {
      writeFileSync(configFile, JSON.stringify({ projectRoot: root, ...settings }));
      const github = await runGithub({ configFile, split, out });
      verify(github, 'GitHub pages');
      if (github.staged) return console.log(`Review the split in ${github.staged.directory}`);
    }
    writeFileSync(configFile, JSON.stringify({ projectRoot: root, files: settings.files, language: 'fa', harvest: true, terms: combinedTerms(settings.files) }));
    const study = await runStudy({ configFile });
    verify(study, 'exercises and index');
    if (action === 'study') process.stdout.write(studyMarkdown(study.markdown));
    else console.log(`${settings.files.length} files, ${study.terms.length} terms, ${study.exercises.length} exercises.`);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await check(process.argv.slice(2));
