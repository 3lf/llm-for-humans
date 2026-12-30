// Usage: node build.mjs basics|engineering [print]
import { runBuild } from 'readme-press';
import { resolve } from 'node:path';

const [book, edition] = process.argv.slice(2);
if (!['basics', 'engineering'].includes(book) || ![undefined, 'print'].includes(edition) || process.argv.length > 4) throw new Error('Usage: node build.mjs basics|engineering [print]');

process.env.EDITION = edition ?? 'screen';
await runBuild({
  configFile: resolve(import.meta.dirname, `${book}.config.mjs`),
  quality: edition === 'print' ? 'print' : 'high',
  releaseVersion: process.env.RELEASE_VERSION,
});
