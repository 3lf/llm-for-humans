import { lstatSync, mkdirSync, mkdtempSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { runEpub } from 'readme-press';
import { AUTHOR, LICENSE, repository } from './book.mjs';
import { codeNotes } from './code-notes.mjs';
import { volumeFiles } from './content.mjs';
import { books } from './parts.mjs';
import { volumes } from './volumes.mjs';

export function epubConfig(book) {
  const { page, starts, title, subtitle, edition, subject } = volumes[book];
  return {
    projectRoot: '..',
    source: volumeFiles(book).map((file) => '../' + file),
    metadata: { title, subtitle, edition, subject, author: AUTHOR, license: LICENSE, language: 'fa' },
    repository: { url: repository },
    structure: { introHeading: page.first, githubTocHeading: page.contents, parts: starts },
    security: { rawHtml: 'trusted', network: 'deny', diagnostics: 'strict', strictConfig: true },
    math: true,
    examples: book === 'engineering' ? {
      root: '../engineering/code',
      ref: process.env.RELEASE_VERSION || undefined, // The preview uses the source commit.
      recordings: Array.from({ length: books.get(book).chapters }, (_, i) => `outputs/ch${String(i + 1).padStart(2, '0')}.json`),
      selectedRows: ['ch13_failures', 'ch13_qknorm', 'ch16_dpo', 'ch19_formats', 'ch21_speculative_decoding', 'ch21_verify_cost'],
      notes: codeNotes,
    } : undefined,
  };
}

async function build() {
  const { values: { out, pages } } = parseArgs({ options: { out: { type: 'string' }, pages: { type: 'boolean' } } });
  const target = resolve(out ?? join(import.meta.dirname, 'dist/epub'));
  if (lstatSync(target, { throwIfNoEntry: false })) throw new Error(`Choose a new EPUB folder: ${target}`);
  const map = pages && await import('./locations.mjs');
  const releaseVersion = process.env.RELEASE_VERSION || undefined;
  mkdirSync(dirname(target), { recursive: true });
  const staging = mkdtempSync(join(dirname(target), '.epub-'));
  try {
    for (const [book, stem, cover] of [['basics', 'llm-for-humans-book', 1], ['engineering', 'llm-engineering-for-humans-book', 2]]) {
      const index = pages && await map.bookLocations(book);
      for (const math of book === 'basics' ? ['mathml'] : ['mathml', 'image']) {
        const name = math === 'image' ? stem + '-images' : stem;
        const file = join(staging, name + '.epub');
        const raw = pages ? join(staging, name + '-raw.epub') : file;
        const receipt = await runEpub({
          configFile: join(import.meta.dirname, book + '.epub.mjs'), cover: `../images/art/cover-${cover}.webp`,
          out: raw, math, fonts: true, releaseVersion,
        });
        const final = pages ? map.addPageList(index, receipt, raw, file) : receipt;
        if (pages) rmSync(raw);
        writeFileSync(join(staging, name + '.json'), JSON.stringify(final, null, 2) + '\n');
        console.log(`${final.file}: ${final.chapters} sections, ${final.pages} PDF references.`);
      }
    }
    renameSync(staging, target);
  } finally {
    rmSync(staging, { recursive: true, force: true });
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) build().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
