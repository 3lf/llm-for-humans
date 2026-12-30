// Follows the layout advice of the PDF build until the build has nothing more to say.
// Usage: node settle.mjs basics|engineering
// The build gives one advice for each chapter, because a change moves the pages after it. This program writes the
// advice into "floats" and "tight" of the settings file and builds again. Run it after the last change of the text.
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { bookText } from './parts.mjs';

const LIST = /const (floats|tight) = \[([^\]]*)\];/gu;

/** The text of a settings file with the advice in its two lists. The pictures stand in the order of the page.
    out: the pictures that left the list in this run. They stay out, or the program would never end. */
export function follow(settings, advice, page, out) {
  const lists = Object.fromEntries([...settings.matchAll(LIST)].map(([, list, names]) => [list, new Set(names.match(/[\w-]+/gu))]));
  for (const line of advice) {
    const [, code, name] = line.match(/^page \d+: (?:\[PAGE_OVERFLOW\] )?\[(\w+)\] ([\w-]+)/u) ?? [];
    if (code === 'REMOVE_FLOAT' || code === 'TITLE_SPLIT') { out.add(name); lists.floats.delete(name); }
    if (code === 'TIGHTEN') lists.tight.add(name);
    if (code === 'ADD_FLOAT' && !out.has(name)) lists.floats.add(name);
  }
  const floats = [...lists.floats].sort((a, b) => page.indexOf(`${a}.webp`) - page.indexOf(`${b}.webp`)).map((name) => `  '${name}',\n`);
  const tight = [...lists.tight].sort(new Intl.Collator('en', { numeric: true }).compare).map((name) => (/^\d+$/u.test(name) ? name : `'${name}'`));
  return settings.replace(LIST, (_all, list) => `const ${list} = [${list === 'floats' ? `\n${floats.join('')}` : tight.join(', ')}];`);
}

if (process.argv[1]?.endsWith('settle.mjs')) {
  const here = dirname(fileURLToPath(import.meta.url)), book = process.argv[2], file = join(here, `${book}.config.mjs`), out = new Set();
  for (let turn = 1; turn <= 8; turn += 1) {
    const { stdout, stderr, status } = spawnSync(process.execPath, ['build.mjs', book], { cwd: here, encoding: 'utf8', env: { ...process.env, SAMPLE: '' } });
    const advice = stdout.match(/^(?:page )?\d+(?::| pages$).*$/gmu) ?? [];
    console.log([`build ${turn}`, ...advice].join('\n  '));
    if (status) { console.error(stderr); process.exit(1); }
    const page = bookText(join(here, '..', book, 'README.md'));
    const before = readFileSync(file, 'utf8'), after = follow(before, advice, page, out);
    if (after === follow(before, [], page, out)) process.exit(0);
    writeFileSync(file, after);
  }
  console.error('The advice did not end after 8 builds. Look at the settings with git diff.');
  process.exit(1);
}
