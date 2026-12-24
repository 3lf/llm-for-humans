// Changes $...$ to $`...`$ and $$ blocks to ```math blocks. Code is not touched.
// Usage: node convert-math.mjs FILE.md ...          (shows how many would change)
//        node convert-math.mjs --write FILE.md ...  (changes the files)
import { readFileSync, writeFileSync } from 'node:fs';

export function toSafeMath(source) {
  const count = { inline: 0, block: 0 };
  // Take code first, so a dollar sign in code can never start a formula.
  const token = /^(`{3,}|~{3,})[^\n]*\n[\s\S]*?^\1[ \t]*$|\$`[^`\n]+`\$|(`+)(?!`)[\s\S]*?[^`]\2(?!`)|^\$\$\n([\s\S]*?)\n\$\$[ \t]*$|(?<![\\$])\$(?![\s$])([^$\n]*?[^\s$\\])\$(?![\d$])/gmu;
  const text = source.replace(token, (whole, _fence, _ticks, block, inline) => {
    if (block !== undefined) { count.block += 1; return `\`\`\`math\n${block}\n\`\`\``; }
    if (inline !== undefined) { count.inline += 1; return `$\`${inline}\`$`; }
    return whole;
  });
  return { text, count };
}

if (process.argv[1]?.endsWith('convert-math.mjs')) {
  const write = process.argv.includes('--write');
  for (const file of process.argv.slice(2).filter((a) => a !== '--write')) {
    const { text, count } = toSafeMath(readFileSync(file, 'utf8'));
    if (write) writeFileSync(file, text);
    console.log(`${file}: ${count.inline} inline, ${count.block} block${write ? ' (written)' : ''}`);
  }
}
