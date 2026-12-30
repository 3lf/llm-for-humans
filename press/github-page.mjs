// The books are written for GitHub, where a page has no style sheet: notes, conversations and data bars are small HTML
// tables with pictures from images/ui. This file turns them into elements that theme.css can style. The words stay.
export const WEB_ONLY = /<!-- web-only:start -->((?:(?!<!-- web-only:start -->)[\s\S])*?)<!-- web-only:end -->\n*/gu;
const BAND = /(?:<br>\n+)?<p align="center"><a href="[^"]*">(?:<picture><source [^>]*>)?<img src="[^"]*images\/ui\/(?:[a-z]+|number)-b?\d+\.svg"[^>]*>(?:<\/picture>)?<\/a><\/p>\n*/gu;
const NAVIGATION = /<p align="center"><sub>(?:فصل|پیوست) [۰-۹]+ از [۰-۹]+ \|.*<\/sub><\/p>\n*/gu;
// Use the same removal rules for the PDF and the original source map.
export function webRanges(source) {
  const ranges = [];
  for (const pattern of [WEB_ONLY, BAND, NAVIGATION]) {
    for (const match of source.matchAll(pattern)) {
      const line = source.slice(0, match.index).split('\n').length;
      ranges.push({ line, endLine: line + match[0].trimEnd().split('\n').length - 1 });
    }
  }
  return ranges;
}

const HEADING_BADGE = /^(#{1,6} )<img [^>]*images\/ui\/[^>]*>/gmu;
const SUMMARY = /<summary><img [^>]*images\/ui\/[^>]*> <b>(.*?)<\/b><\/summary>/gu;
const BOX = /<table>(<tr><td width="\d+">[\s\S]*?<\/td><\/tr>)\s*<\/table>/gu;
const BOX_ROW = /<tr><td width="\d+">(?:<img [^>]*images\/ui\/([\w-]+)\.svg"[^>]*>)?([\s\S]*?)<\/td><\/tr>/gu;
const TALK = /<table>\n((?:<tr><td (?:align="center"|colspan="2").*<\/td><\/tr>\n)+)<\/table>/gu;
const TURN = /^<tr><td align="center"[^>]*><img [^>]*images\/ui\/([\w-]+)\.svg"[^>]*>(?:<br><sub><b>(.*?)<\/b><\/sub>)?<\/td><td[^>]*>(?:<sub>(\(.*?\))<\/sub><br>)?(.*)<\/td><\/tr>$/u;
const TITLE = /^<tr><td colspan="2"><b>(.*)<\/b><\/td><\/tr>$/u;
const PICTURE = /<p align=(?:"center"|'center')>\s*(<img\s[^>]*>)\s*<\/p>(?:\n\n<p align=(?:"center"|'center')><sub>([\s\S]*?)<\/sub><\/p>)?/gu;
const TABLE = /(?:^\|.*\|[ ]*\n)+/gmu;
const BAR = /<br><img src="[^"]*images\/ui\/(bar(?:-2)?)\.svg" width="(\d+)"[^>]*>/gu;
const DOT = /(<br>)?<img src="[^"]*images\/ui\/(dot(?:-off)?)\.svg"[^>]*>/gu;
const TERM = /^\| \*\*(.*?)\*\*<br>(.*) \|$/gmu;
const HEAD_BADGE = /<img src="[^"]*images\/ui\/([\w-]+)\.svg"[^>]*>/gu;

// GitHub does not add a link to an icon inside an anchor with an ID.
export const UI_ICON = /<a id="ico[1-9]\d*">(<img\b[^>]*\ssrc="(?:\.\.\/)*images\/ui\/[\w-]+\.svg"[^>]*>)<\/a>/gu;

// A quoted description can contain a greater-than sign.
export const IMAGE_TAG = /<(?:img|source)\s(?:[^'"<>]|"[^"]*"|'[^']*')*>/gu;

/** The page checks and the PDF read the same quoted attributes. */
export function imageAttributes(tag) {
  const attrs = tag.matchAll(/\s([\w-]+)\s*=\s*(?:(["'])(.*?)\2|[^\s"'>]+)/gsu);
  return Object.fromEntries([...attrs].map(([, key, , value]) => [key, value ?? '']));
}

export function imageTag(attrs) {
  const values = Object.entries(attrs).map(([key, value]) => `${key}="${value.replaceAll('"', '&quot;').replaceAll('>', '&gt;')}"`);
  return `<img ${values.join(' ')}>`;
}

const turn = (icon, name = '', remark, text) => `<div class="turn turn-${icon}"><b class="who">${name.replaceAll('&nbsp;', '').replaceAll('<br>', ' ')}</b><p>${remark ? `<small>${remark}</small><br>` : ''}${text}</p></div>`;

/** A box holds a note in Markdown, or one prompt on one line. A box without a badge continues a note, or it is a summary. */
const box = (_all, rows) => [...rows.matchAll(BOX_ROW)].map(([, icon, inside]) => (inside.startsWith('\n\n')
  ? `<section class="note note-${icon ?? 'plain'}">\n\n${inside.trim().replace(/^<sub>(.*)<\/sub>$/u, '$1')}\n\n</section>`
  : `<section class="talk">\n${turn(icon, '', '', inside)}\n</section>`)).join('\n\n');

function talk(_all, rows) {
  const turns = rows.trim().split('\n').map((row) => {
    const title = row.match(TITLE);
    if (title) return `<h6>${title[1]}</h6>`;
    const parts = row.match(TURN);
    if (!parts) throw new Error(`This row of a conversation has a new form: ${row.slice(0, 160)}`);
    return turn(...parts.slice(1));
  });
  return `<section class="talk">\n${turns.join('\n')}\n</section>`;
}

/** All bars of a table keep the same scale. In a table with one column of bars, the longest one fills its cell.
    More columns have different widths, so there the bars have a size in mm. */
function table(source) {
  if (source.search(TERM) === 0) { // a glossary: on GitHub, two columns share a cell, so that a phone has space for it
    const rows = source.replace(TERM, (_all, name, rest) => `| ${name} | ${rest.replace(/^([^\u0600-\u06ff|<]*?)( \| |<br>)/u, '<bdi dir="ltr">$1</bdi>$2').replace(/<br>(?:<sub>(.*)<\/sub>)?/u, ' | $1')} |`).split('\n');
    if (source.match(TERM).length !== rows.filter(Boolean).length - 1) throw new Error(`A row of the glossary has a new form: ${rows.find((row, i) => i !== 1 && row.startsWith('| **'))}`);
    rows[1] = '|---'.repeat(rows[0].split(' | ').length) + '|';
    return rows.join('\n');
  }
  const longest = Math.max(...[...source.matchAll(BAR)].map((bar) => Number(bar[2])));
  const columns = Math.max(...source.split('\n').map((row) => [...row.matchAll(BAR)].length));
  const [full, unit] = columns > 1 ? [columns > 2 ? 15 : 20, 'mm'] : [100, '%'];
  return source.replace(BAR, (_all, name, width) => `<i class="${name}" style="width:${((full * width) / longest).toFixed(1)}${unit}"></i>`)
    .replace(DOT, (_all, first, name) => `${first ? '<br>' : ''}<i class="${name === 'dot' ? 'dot' : 'dot off'}"></i>`)
    .replace(HEAD_BADGE, (_all, name) => `<i class="mark note-${name}"></i>`);
}

/** GitHub needs a direction for `run()` in Persian text. README Press gives it to every code itself. */
const code = (line) => line.replace(/<code dir="ltr">(.*?)<\/code>/gu, (_all, text) => `\`${text.replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&')}\``);

/** GitHub counts the formulas of a page, so a sign of one letter stands in the text as a letter: 𝑘. Here it is a formula again. */
const SIGN = /`[^`]*`|<[^>]*>|[\u210e\u{1d434}-\u{1d467}\u{1d6fc}-\u{1d71b}]/gu; // code and tags stay as they are
const TEX = { '𝜀': '\\varepsilon', '𝜑': '\\varphi', '𝜖': '\\epsilon', '𝜙': '\\phi' };
const letters = (line) => line.replace(SIGN, (sign) => (/^[`<]/u.test(sign) ? sign : `$\`${TEX[sign] ?? sign.normalize('NFKC')}\`$`));

/** Changes the lines of the text. A code fence stays as it is, and a heading keeps its letters: README Press prints only its text. */
function lines(page) {
  let fence = null;
  return page.split('\n').map((line) => {
    const mark = line.match(/^\s*(`{3,}|~{3,})/u)?.[1];
    if (mark && !fence) { fence = mark; return line; }
    if (fence) { if (line.trim().startsWith(fence)) fence = null; return line; }
    const text = (/^<(?!sub>)/u.test(line) ? line : code(line))
      .replace(IMAGE_TAG, (tag) => tag.startsWith('<img') ? imageTag(imageAttributes(tag)) : tag);
    return /^#{1,6} /u.test(line) ? text : letters(text);
  }).join('\n');
}

function toPress(page) {
  const lost = page.match(/<\/table>\n(?=\S)(?!<).*/u);
  if (lost) throw new Error(`Markdown needs an empty line after a table: ${lost[0].slice(9, 160)}`);
  const text = lines(page).replace(BAND, '').replace(NAVIGATION, '').replace(HEADING_BADGE, '$1').replace(SUMMARY, '<summary>$1</summary>')
    .replace(BOX, box)
    .replace(TALK, talk)
    .replace(PICTURE, (_all, img, caption) => `<p align="center">${img}${caption ? `<br><em>${caption}</em>` : ''}</p>`)
    .replace(TABLE, table);
  const left = text.match(/^.*images\/ui\/.*$/mu);
  if (left) throw new Error(`A block of the GitHub page has a new form: ${left[0].slice(0, 200)}`);
  return text;
}

export const contentsRows = /<td\b[^>]*>\s*<b><a href="((?:part-\d+\.md)?#[^"]+)">([^<]+)<\/a><\/b>(?:<br><sub>([^<]+)<\/sub>)?/gu;

// The first chapter follows the contents only after the build joins the pages.
export function contentsEnd(book, list) {
  const next = book.indexOf('\n# ', list + 3);
  const close = '\n</table>';
  const last = book.lastIndexOf(close, next < 0 ? book.length : next);
  if (last < list) throw new Error('The contents table is missing.');
  return last + close.length;
}

/** The PDF uses the chapter questions from the web, but it makes its own list of page numbers. */
export function onePage(page, { first, contents }, questions = []) {
  const book = page.replace(/\n<\/div>\s*$/u, '\n');
  const start = book.indexOf(`\n# ${first}`), list = book.indexOf(`\n# ${contents}`);
  if (start < 0 || list < start) throw new Error('The introduction or the contents heading is missing.');
  const end = contentsEnd(book, list);
  for (const [, , title, words] of book.slice(list, end).matchAll(contentsRows)) {
    if (!words?.trim()) throw new Error(`Missing question in the contents for ${title}`);
    questions.push(words);
  }
  return toPress(`${book.slice(start, list)}\n# ${contents}\n${book.slice(end)}`);
}
