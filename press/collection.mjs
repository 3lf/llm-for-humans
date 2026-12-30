// Publishable files only. Keep manifests, page maps and source paths in the checkout.
import { execFileSync } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { runCollection } from 'readme-press';
import { repository } from './book.mjs';
import { githubSettings, volumeFiles } from './content.mjs';
import { books } from './parts.mjs';
import { epubVariants, volumes } from './volumes.mjs';

const root = resolve(import.meta.dirname, '..');
const read = path => readFileSync(join(root, path), 'utf8');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const git = (...args) => execFileSync('git', args, { cwd: root, encoding: 'utf8' });

// Compare each file with the committed copy, not a second read of the working copy.
function examples(commit, folder) {
  const paths = git('ls-tree', '-rz', '--name-only', commit, '--', folder).split('\0').filter(p => p.endsWith('.py'));
  if (!paths.length) throw new Error('No examples at this revision in ' + folder);
  return paths.map(file => ({ file, sha256: hash(git('cat-file', 'blob', commit + ':' + file)) }));
}

export function checkPages(receipt, sections) {
  if (receipt.chapters !== sections || receipt.pages !== sections) {
    throw new Error('Build every chapter reference with node epub.mjs --pages.');
  }
}

function volume(id, commit) {
  const first = id === 'basics';
  const { title, edition, stem } = volumes[id];
  const { chapters, appendices } = books.get(id);
  const files = volumeFiles(id);
  const stated = read(files[0]).match(/([۰-۹]+) صفحه/u);
  if (!stated) throw new Error('Missing page count in ' + files[0]);
  const expectedPages = Number(stated[1].replace(/[۰-۹]/gu, d => d.charCodeAt(0) & 15));
  const sourceSha256 = hash(files.map(read).join('\n\n'));
  const epub = epubVariants(volumes[id]).map(({ name, displayTitle }) => {
    const base = 'press/dist/epub/' + name;
    const receipt = base + '.json';
    checkPages(JSON.parse(read(receipt)), chapters + appendices + 1);
    const file = base + '.epub';
    execFileSync('python3', ['-I', join(import.meta.dirname, 'page-list.py'), '--check', join(root, file), displayTitle ?? '']);
    return { file, receipt, sourceSha256 };
  });
  return {
    id, title, edition, sourceSha256: hash(read('press/.build/' + id + '/book.md')),
    pdfs: [
      { manifest: 'press/dist/' + id + '/manifest.json', quality: 'high', expectedPages,
        aliases: first ? [stem + '-high-quality.pdf'] : [] },
      { manifest: 'press/dist/' + id + '-print/manifest.json', quality: 'print', expectedPages },
    ],
    epub, code: examples(commit, first ? 'basics/examples' : 'engineering/code'),
  };
}

async function collect() {
  const { values: { out, extras } } = parseArgs({ options: { out: { type: 'string' }, extras: { type: 'string' } } });
  const sourceCommit = git('rev-parse', 'HEAD').trim();
  if (process.env.GITHUB_SHA && process.env.GITHUB_SHA !== sourceCommit) throw new Error('GITHUB_SHA must match HEAD.');
  const version = process.env.RELEASE_VERSION || undefined;
  const settings = githubSettings();
  const changed = git('diff', '--name-only', sourceCommit, '--', ...settings.files, 'engineering/code/outputs');
  if (changed) throw new Error('Commit the changed pages and recordings before packaging:\n' + changed);
  // README Press resolves all inputs below the config directory.
  const github = '.links-' + randomUUID() + '.json';
  const configFile = join(root, '.books-' + randomUUID() + '.json');
  const config = {
    repository, sourceCommit, version, preview: !version, github,
    books: [...books.keys()].map(id => volume(id, sourceCommit)),
    extras: extras === undefined ? [] : JSON.parse(readFileSync(extras, 'utf8')),
  };
  try {
    writeFileSync(join(root, github), JSON.stringify(settings), { flag: 'wx' });
    writeFileSync(configFile, JSON.stringify(config), { flag: 'wx' });
    const receipt = await runCollection({ configFile, out: out ?? join(import.meta.dirname, 'dist/collection') });
    for (const book of receipt.books) console.log(book.id, book.pages, 'pages,', book.codeFiles, 'code files.');
    console.log(receipt.files.length, 'files plus the report, receipt and checksums.');
  } finally {
    rmSync(configFile, { force: true });
    rmSync(join(root, github), { force: true });
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) collect().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
