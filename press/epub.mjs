import { lstatSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { runEpub } from 'readme-press';
import { AUTHOR, LICENSE, repository } from './book.mjs';
import { codeNotes } from './code-notes.mjs';
import { volumeFiles } from './content.mjs';
import { bookLocations, finishEpub } from './locations.mjs';
import { books, readBook } from './parts.mjs';
import { epubVariants, volumes } from './volumes.mjs';

/** The finished cover has the title and the author. The exporter embeds only this picture. */
export const epubCover = (book) => `../images/art/epub-cover-${volumes[book].number}.webp`;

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
      selectedRows: JSON.parse(readFileSync(join(import.meta.dirname, '../engineering/tools/selected-rows.json'), 'utf8')),
      notes: codeNotes,
    } : undefined,
  };
}

// Press can infer RTL from the Persian cells in an LTR output table.
// Keep explicit LTR wrappers for examples, with or without a recording ID.
export function ltrOutputs(book) {
  const outputs = [];
  for (const { tree } of readBook(join(import.meta.dirname, '..', book, 'README.md'))) {
    const nodes = tree.children;
    nodes.forEach((node, i) => {
      if (node.type !== 'code' || nodes[i + 1]?.value !== '</div>' || !/\p{Script=Arabic}/u.test(node.value)) return;
      const recorded = nodes[i - 1]?.type === 'html' && nodes[i - 1].value.startsWith('<!-- out:');
      const start = nodes[i - (recorded ? 2 : 1)];
      if (start?.type === 'html' && start.value === '<div dir="ltr">') outputs.push(node.value);
    });
  }
  return outputs;
}

async function build() {
  const { values: { out, pages } } = parseArgs({ options: { out: { type: 'string' }, pages: { type: 'boolean' } } });
  const target = resolve(out ?? join(import.meta.dirname, 'dist/epub'));
  if (lstatSync(target, { throwIfNoEntry: false })) throw new Error(`Choose a new EPUB folder: ${target}`);
  const releaseVersion = process.env.RELEASE_VERSION || undefined;
  mkdirSync(dirname(target), { recursive: true });
  const staging = mkdtempSync(join(dirname(target), '.epub-'));
  try {
    for (const volume of Object.values(volumes)) {
      const { book } = volume;
      const index = pages ? await bookLocations(book) : null;
      const outputs = ltrOutputs(book);
      for (const { math, name, displayTitle } of epubVariants(volume)) {
        const file = join(staging, name + '.epub');
        const raw = join(staging, name + '-raw.epub');
        const receipt = await runEpub({
          configFile: join(import.meta.dirname, book + '.epub.mjs'), cover: epubCover(book),
          out: raw, math, fonts: true, releaseVersion,
        });
        const final = finishEpub(index, receipt, raw, file, outputs, displayTitle);
        rmSync(raw);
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
