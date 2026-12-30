import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runGithub, runStudy } from 'readme-press';
import { books, sourceFiles } from './parts.mjs';

const root = resolve(import.meta.dirname, '..');

export function volumeFiles(book) {
  if (!books.has(book)) throw new Error(`Unknown volume: ${book}`);
  return sourceFiles(join(root, book, 'README.md')).map((path) => relative(root, path).split(sep).join('/'));
}

export function githubSettings() {
  return { files: [...books.keys()].flatMap(volumeFiles), maxBytes: 300_000 };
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
    writeFileSync(configFile, JSON.stringify({ projectRoot: root, files: settings.files, language: 'fa', harvest: true }));
    const study = await runStudy({ configFile });
    verify(study, 'exercises and index');
    if (action === 'study') process.stdout.write(study.markdown);
    else console.log(`${settings.files.length} files, ${study.terms.length} terms, ${study.exercises.length} exercises.`);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await check(process.argv.slice(2));
