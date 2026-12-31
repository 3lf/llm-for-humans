// Gives the HTML of README Press the form of the design. Both functions run in the browser, so they cannot use
// anything from outside. dress: before the layout. furnish: after it, when every page is known.
// The words of the book stay. Only signs go, where the form says the same: most emoji, the full stop after a number that
// is now on a key, the brackets around a Latin name in a heading, and a colon when the rest goes to its own line.

/** o is dress.json, see look.mjs. */
export function dress(o) {
  const all = (selector, from = document) => [...from.querySelectorAll(selector)];
  const fa = (n) => String(n).replace(/\d/gu, (d) => '۰۱۲۳۴۵۶۷۸۹'[d]);
  const make = (tag, name = '', inside = '') => { const e = document.createElement(tag); if (name) e.className = name; e.innerHTML = inside; return e; };
  const NAMES = Object.fromEntries(o.legend.flatMap(([, keys]) => keys)); // the words of the page with the keys
  /** alt: a sign that stands alone needs its word, for a screen reader and for a copy of the text. */
  const icon = (name, more = '', alt = '') => { if (!o.icons.includes(name)) throw new Error(`There is no picture for "${name}" in images/ui.`); return `<img class="icon ${more}" src="fonts/ui/${name}.svg" alt="${alt}">`; };
  const text = (e) => e.textContent.replace(/\s+/gu, ' ').trim();
  const volume = `<b class="key vol">${o.volume.n}</b><b>${o.volume.name}</b><i></i>`;
  // A background, because Chrome does not print a picture with a position of its own on later pages.
  const art = (e, name) => { e.style.backgroundImage = `url(fonts/art/${name}.jpg)`; };

  // README Press puts numbers and Latin words into a <bdi>. In a title that we cut into pieces, we do it again ourselves.
  // Two names with a slash or an ampersand between them are one run (bidi() writes \u0001 for the ampersand).
  const LATIN = /(?:\d+(?:\.\d+)?)?[A-Za-z][A-Za-z0-9+#.&%/'’–-]*(?: (?:[/\u0001] )?(?:[A-Za-z][A-Za-z0-9+#.&%/'’–-]*|\d+(?:\.\d+)?))*/gu;
  const escape = (value) => value.replace(/&/gu, '&amp;').replace(/</gu, '&lt;').replace(/>/gu, '&gt;');
  const bidi = (value) => escape(value).replace(/&amp;/gu, '\u0001').replace(LATIN, (run) => `<bdi dir="ltr">${run}</bdi>`).replaceAll('\u0001', '&amp;');

  /** A long tail of a title goes to a smaller line. */
  function cutTitle(title) {
    const tail = title.match(/^(.*?)(?:؛|:)\s+(.*)$/u);
    if (tail) return [tail[1], tail[2]];
    const bracket = title.length > 24 && title.match(/^(.*\S)\s*\(([^()]*)\)$/u);
    return bracket ? [bracket[1], bracket[2]] : [title, ''];
  }
  /** Latin capitals are wide, so they count twice. */
  const size = (title) => { const n = title.replace(/[A-Z]/gu, 'xx').length; return n > 40 ? 'long' : n > 24 ? 'mid' : 'short'; };

  document.querySelector('head > style').remove(); // the page numbers of README Press

  /* ---- the emoji ---- */
  // The design has its own signs. Right and wrong become small keys, and a face in a sentence stays. The other pictures
  // go: a key or the title says the same.
  const VERDICT = { '✅': 'good', '❌': 'bad' }, FACE = /^[\u{1f600}-\u{1f64f}\u{1f910}-\u{1f92f}]/u;
  for (const emoji of all('img.emoji')) {
    const verdict = !emoji.closest('.who') && VERDICT[emoji.alt];
    if (verdict) { emoji.outerHTML = icon(verdict, 'small', NAMES[verdict]); continue; }
    if (FACE.test(emoji.alt) && !emoji.closest('.label, th, td')) continue;
    const { previousSibling: before, nextSibling: after } = emoji;
    if (before?.nodeType === 3 && after?.nodeType === 3 && /^[:؛،.!؟)]/u.test(after.data)) before.data = before.data.trimEnd();
    emoji.remove();
  }
  for (const line of all('pre .bidi-line')) if (/[✅❌]/u.test(line.textContent)) line.innerHTML = line.innerHTML.replace(/[✅❌]/gu, (sign) => icon(VERDICT[sign], 'small', NAMES[VERDICT[sign]]));

  /* ---- line drawings in the place of the pictures, for the edition on paper; the unit is a third of a millimetre ---- */
  const mm = (n) => `${(n / 3).toFixed(3)}mm`;
  const drawing = (e, w, h, lines) => { e.style.backgroundImage = `url("data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${mm(w)}" height="${mm(h)}" viewBox="0 0 ${w} ${h}"><g fill="#fff" stroke="#1b1c20" stroke-width="1.4" stroke-linejoin="round">${lines}</g></svg>`)}")`; };
  /** Volume 1: the sentence on its keys. Volume 2: the open machine, one plate for each layer. */
  function drawCover(cover) {
    if (!o.layers.length) { cover.append(make('p', 'sentence', ['یه', 'روز', 'خوب', 'میاد', 'که', 'ما', 'آزاد'].map((word) => `<b>${word}</b>`).join(''))); return; }
    const plate = (y, high) => `<path d="M328 ${y - 44}l106 38v${high}l-106 38l-106-38v-${high}z"/><path fill="none" d="M222 ${y - 6}l106 38l106-38M328 ${y + 32}v${high}"/>`;
    const heights = o.layers.map(([, , y]) => y).reverse();
    drawing(cover, 510, 720, plate(heights[0] + 46, 22) + heights.map((y) => plate(y, 5)).join('') + plate(heights.at(-1) - 62, 26) + `<path d="M262 ${heights.at(-1) - 74}l50-18l46 16l-50 18z"/>`);
  }
  /** The knob with a number for each part. */
  function drawDial(page, at) {
    const middle = [255, 232], ring = o.parts.map((_, i) => ((-120 + (240 / (o.parts.length - 1 || 1)) * i) * Math.PI) / 180);
    const point = (angle, radius) => [middle[0] + radius * Math.sin(angle), middle[1] - radius * Math.cos(angle)].map((n) => n.toFixed(1));
    const tick = (angle, from, to, wide) => `<path stroke-width="${wide}" stroke-linecap="round" d="M${point(angle, from)}L${point(angle, to)}"/>`;
    drawing(page, 510, 720, `<circle cx="${middle[0]}" cy="${middle[1] + 9}" r="96"/><circle cx="${middle[0]}" cy="${middle[1]}" r="96"/><circle cx="${middle[0]}" cy="${middle[1]}" r="74" stroke-opacity=".45"/>${ring.map((a, i) => tick(a, 112, 126, i === at ? 4 : 1.6)).join('')}${tick(ring[at], 40, 68, 6)}`);
    page.append(make('div', 'dial', ring.map((a, i) => { const [x, y] = point(a, 154); return `<b class="${i === at ? 'on' : ''}" style="left: ${mm(x)}; top: ${mm(y)}">${fa(i + 1)}</b>`; }).join('')));
  }

  /* ---- the cover ---- */
  const { first, rest, deck, author, date } = o.cover;
  const layers = o.layers.map(([name, x, y]) => `<i class="pin" style="top: ${mm(y)}; width: ${mm(x - 128)}"></i><span class="layer" style="top: ${mm(y - 11)}">${bidi(name)}</span>`);
  const cover = make('section', 'cover', `<p class="volume"><b class="key">${o.volume.n}</b><b>${o.volume.name}</b><i></i>${o.volume.kind}</p><p class="book-title">${bidi(first)}<span>${rest}</span></p><p class="deck">${bidi(deck)}</p><p class="by"><b>${author}</b>${date}</p>${layers.join('')}`);
  if (o.print) drawCover(cover); else art(cover, 'cover');
  document.body.prepend(cover);

  // The QR code always opens the project. These links open this edition.
  const source = document.querySelector('.colophon-grid .mono-link');
  if (source) {
    const files = make('a', '', 'کد و فایل‌های همین نسخه');
    files.href = o.repositoryBlob.replace(/\/blob\/([^/]+)$/u, '/tree/$1');
    const mobile = make('a', '', 'خوندن این جلد روی گوشی');
    mobile.href = `${o.repositoryBlob}/${o.book}/README.md`;
    source.replaceWith(files, '  ·  ', mobile);
  }

  /* ---- the first page of a chapter and of a part ---- */
  // Chrome gives a wrong place to a link target inside a box with a position. So the target stands before the box.
  const target = (box, from) => { const e = make('div', 'target'); e.id = from.id; from.removeAttribute('id'); box.before(e); };
  let number = o.first - 1, appendix = 0;
  for (const chapter of all('.chapter')) {
    const opener = chapter.querySelector('.chapter-opener'), h1 = opener.querySelector('h1');
    const intro = chapter.classList.contains('chapter-introduction');
    const part = Number([...chapter.classList].find((c) => c.startsWith('in-part-'))?.slice(8) ?? 0);
    // The titles of the specialised book say «فصل N» themselves. Its appendices have no such number.
    const named = text(h1).match(/^فصل ([۰-۹]+): (.*)$/u), extra = o.book === 'engineering' && !intro && !named;
    number = named ? [...named[1]].reduce((n, c) => n * 10 + '۰۱۲۳۴۵۶۷۸۹'.indexOf(c), 0) : number + (intro || extra ? 0 : 1);
    const [main, tail] = cutTitle(named ? named[2] : text(h1));
    const place = intro ? o.volume.kind : extra ? `پیوست ${fa(++appendix)}` : `بخش ${fa(part)}، فصل ${fa(number)}`;
    const name = intro ? 'intro' : extra ? `appendix-${appendix}` : number;
    if (!o.print) art(opener, `key-${name}`);
    const face = o.print ? `<b class="face">${intro ? icon('book') : fa(extra ? appendix : number)}</b>` : '';
    opener.innerHTML = `${face}<div class="words"><p class="where">${volume}${place}</p>${h1.outerHTML}${tail ? `<p class="tail">${bidi(tail)}</p>` : ''}</div>`;
    const title = opener.querySelector('h1');
    title.className = size(main);
    title.innerHTML = bidi(main);
    target(opener, title);
    chapter.dataset.part = intro ? '' : part;
    chapter.dataset.run = intro ? main : `${extra ? 'پیوست' : 'فصل'} ${fa(extra ? appendix : number)}: ${main}`;
    chapter.dataset.chapter = name;
    if (o.tight.includes(name)) chapter.classList.add('tight');
  }
  const strange = o.tight.filter((name) => !document.querySelector(`.chapter[data-chapter="${name}"]`));
  if (strange.length && !o.sample) throw new Error(`These chapters in "tight" are not in the book: ${strange.join(', ')}`);
  all('.part-transition').forEach((page, i) => {
    const chapters = all(`.chapter[data-part="${i + 1}"]`);
    const rows = chapters.map((c) => `<li><b>${fa(c.dataset.chapter.replace('appendix-', ''))}</b><span>${bidi(c.dataset.run.replace(/^[^:]*: /u, ''))}</span></li>`);
    page.innerHTML = `<div class="words"><p class="where">${volume}بخش ${fa(i + 1)} از ${fa(o.parts.length)}</p><strong>${bidi(o.parts[i].title)}</strong><ol>${rows.join('')}</ol></div>`;
    if (o.print) drawDial(page, i); else art(page, `part-${i + 1}`);
    target(page, page);
  });

  // The counter of our style starts at one. A list that goes on after a table or an output keeps its number.
  for (const list of all('.chapter-body ol[start]')) list.style.counterReset = `item ${list.start - 1}`;

  /* ---- headings ---- */
  // The sections that every chapter of the specialised book has.
  const FIXED = { 'کجا می‌شکنه؟': 'warn', تمرین: 'exercise', 'خلاصه فصل': 'star', 'برای عمیق‌تر شدن': 'book' };
  function heading(h, small) {
    const whole = text(h), numbered = whole.match(/^([۰-۹]+)\. (.*)$/u), title = numbered ? numbered[2] : whole;
    const latin = !/^فصل [۰-۹]+: /u.test(title) && title.match(/^(.*?\S)\s*\(([A-Za-z][^()]*)\)\s*(?:[:؛]\s*(.*))?$/u);
    const cut = !latin && title.length > 34 && title.match(/^(.*?\S)[:؛]\s+(.*)$/u);
    const main = (latin || cut)?.[1] ?? title, name = latin ? latin[2] : '', tail = latin ? latin[3] : cut?.[2];
    const words = `<span class="name">${bidi(main)}</span>${name ? ` <span class="latin">${/[\u0600-\u06ff]/u.test(name) ? bidi(name) : `<bdi dir="ltr">${escape(name)}</bdi>`}</span>` : ''}`;
    if (small) { h.innerHTML = `${numbered ? `<b class="nth">${numbered[1]}</b>` : ''}${words}${tail ? ` <small>${bidi(tail)}</small>` : ''}`; return; }
    const fixed = o.book === 'engineering' && FIXED[whole];
    const sign = fixed ? icon(fixed) : numbered ? `<b class="key">${numbered[1]}</b>` : '<i class="sign"></i>';
    if (fixed) h.classList.add('fixed');
    h.innerHTML = `${sign}<span class="title">${words}${tail ? `<small>${bidi(tail)}</small>` : ''}</span>`;
  }
  all('.chapter-body h2').forEach((h) => heading(h, false));
  all('.chapter-body h3').forEach((h) => heading(h, true));

  // A picture that goes to the next page takes its title with it, if nothing else stands below that title.
  for (const figure of all('figure.diagram--top')) {
    const title = figure.previousElementSibling;
    if (title?.matches('.label, h3') && figure.nextElementSibling?.matches('h2, h3, .label, .heading-table-group')) figure.prepend(title);
  }

  /* ---- contents ---- */
  const toc = document.querySelector('.book-toc');
  toc.querySelector('.toc-intro').innerHTML = `<h2><i class="sign"></i><span class="title">${text(toc.querySelector('.toc-head'))}</span></h2>`;
  all('.pno', toc).forEach((e, i) => { e.className = 'key'; e.textContent = fa(i + 1); });
  all('.toc-chapter', toc).forEach((row, i) => {
    const chapter = all('.chapter:not(.chapter-introduction)')[i], t = row.querySelector('.t');
    row.querySelector('.no').textContent = fa(chapter.dataset.chapter.replace('appendix-', ''));
    if (o.book === 'engineering') {
      t.innerHTML = bidi(text(t).replace(/^فصل [۰-۹]+: /u, ''));
    }
    const question = o.questions?.[o.first - 1 + i];
    if (question) t.append(make('span', 'ask', bidi(question)));
  });
  toc.querySelector('.toc-frontmatter .kicker')?.remove();
  if (o.book === 'engineering') for (const row of all('.toc-section', toc)) if (text(row) in FIXED) row.remove(); // each chapter has them
  // The sections of the formula sheet have the titles of the chapters. In its short list, the name is enough.
  all('.mini-toc span').forEach((e) => { e.innerHTML = bidi(text(e).replace(/^(فصل [۰-۹]+: [^؛]+)؛.*$/u, '$1')); });

  /* ---- conversations and notes ---- */
  const kind = (e, start) => [...e.classList].find((c) => c.startsWith(start))?.slice(start.length);
  for (const turn of all('.turn')) {
    const who = turn.querySelector('.who');
    const speaker = kind(turn, 'turn-');
    who.innerHTML = `${icon(speaker, '', text(who) ? '' : NAMES[speaker])}${who.innerHTML.trim() ? `<span>${who.innerHTML}</span>` : ''}`;
    if (!who.textContent.trim()) who.classList.add('alone');
  }
  for (const note of all('.note')) {
    const name = kind(note, 'note-');
    if (name !== 'plain') note.insertAdjacentHTML('afterbegin', icon(name)); // «خلاصه فصل» is plain: its heading has the icon
    if (text(note).length <= 480) continue;
    note.classList.add('long'); // a page break may go through it, but never between the picture and the first words
    if (name !== 'plain') note.children[1].prepend(note.children[0]);
  }
  for (const mark of all('.mark')) mark.outerHTML = icon(kind(mark, 'note-'));
  for (const box of all('.answer-details')) {
    box.querySelector('.answer-summary')?.insertAdjacentHTML('afterbegin', icon('answers'));
  }
  // An exercise and its answer begin with their number. It goes on a small key.
  for (const strong of all('.chapter-body p > strong:first-child')) {
    if (strong.previousSibling?.textContent.trim()) continue;
    const first = text(strong).match(/^([۰-۹]+)\.(?: |$)/u);
    if (!first || o.book !== 'engineering') continue;
    const p = strong.parentElement, row = make('div', 'question');
    const cut = (node) => { // removes «۱. » from the first text, also when the number has its own <bdi>
      let left = first[0].trimEnd().length;
      const walk = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
      while (left > 0 && walk.nextNode()) { const t = walk.currentNode, n = Math.min(left, t.data.length); t.data = t.data.slice(n); left -= n; }
      const next = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
      while (next.nextNode()) if (next.currentNode.data) { next.currentNode.data = next.currentNode.data.trimStart(); break; }
    };
    cut(p);
    p.before(row);
    const answer = p.closest('.answer-details'), id = `${p.closest('.chapter').dataset.chapter}-${first[1]}`;
    const key = make('a', 'key plain', first[1]);
    row.id = (answer ? 'answer-' : 'exercise-') + id;
    key.setAttribute('href', (answer ? '#exercise-' : '#answer-') + id);
    key.setAttribute('aria-label', (answer ? 'برگشت به تمرین ' : 'جواب تمرین ') + first[1]);
    row.append(key, p);
  }
  for (const key of all('.question a.key')) {
    const other = document.getElementById(key.getAttribute('href').slice(1));
    if (other?.querySelector('a.key')?.getAttribute('href') !== `#${key.parentElement.id}`) throw new Error(`Check the exercise and answer: ${key.parentElement.id}`);
  }

  /* ---- code ---- */
  // Persian words in a line of code keep their own direction, so that the full stop stands at the end of the sentence.
  // Brackets at the end belong to it, and a Latin word or a date inside runs from left to right.
  // A Latin word at the start or the end of the whole text belongs to it, too, and so does a number or a colon at the end.
  const PERSIAN = /(?:(?<=^["'#\s]*)[A-Za-z][\w-]* )?«?[\u0600-\u06ff](?:(?:[^"'#`()]|\([^()"'#`]*\)|\((?![^()"'#`]*\)))*(?:[\u0600-\u06ff\u200c.!؟]|:(?=["']?$)|\([^()"'#`]*\)))?(?::? (?:[A-Za-z][\w-]*|\d+(?:[.,:]\d+)*%?)(?=["'\s]*$))?/gu;
  const runs = (part) => part.replace(/&\w+;|[A-Za-z0-9](?:[\w.:/=-]*\w)?(?: [A-Za-z][\w-]*)*/gu, (run) => (run.startsWith('&') ? run : `<bdi dir="ltr">${run}</bdi>`));
  /** The width of a line in Latin letters. A Persian letter is never wider than a Latin one, but its width changes a lot, so the browser measures a long line. */
  function inLetters(line) {
    const { length } = line.textContent;
    if (length <= 70 || !/[\u0600-\u06ff]/u.test(line.textContent)) return length;
    const ruler = make('span', '', 'x'.repeat(100));
    line.style.cssText = 'display: inline-block; white-space: pre; padding: 0;';
    const { width } = line.getBoundingClientRect();
    line.append(ruler);
    const letter = (line.getBoundingClientRect().width - width) / 100;
    ruler.remove();
    line.removeAttribute('style');
    return width / letter;
  }
  /** A page break leaves two lines or more of each piece between two empty lines. */
  const holdPairs = (lines) => lines.forEach((line, i) => {
    const full = (at) => Boolean(lines[at]?.textContent.trim());
    if (full(i) && full(i + 1) && (!full(i - 1) || !full(i + 2))) line.classList.add('hold');
  });
  for (const block of all('.codeblock')) {
    let before = block.previousSibling;
    while (before && before.nodeType === 3 && !before.data.trim()) before = before.previousSibling;
    const source = before?.nodeType === 8 && before.data.match(/^\s*src: (\S+?)(?:#([\w-]+))? (https:\/\/\S+)\s*$/u);
    const file = source ? source[1] : block.dataset.lang;
    const walk = document.createTreeWalker(block, NodeFilter.SHOW_TEXT), found = [];
    while (walk.nextNode()) if (/[\u0600-\u06ff]/u.test(walk.currentNode.data)) found.push(walk.currentNode);
    for (const node of found) { const e = make('span', '', escape(node.data).replace(PERSIAN, (part) => `<bdi dir="rtl">${runs(part)}</bdi>`)); node.replaceWith(...e.childNodes); }
    for (const node of [...block.querySelector('code').childNodes]) if (node.nodeType === 3) node.remove(); // each line is a block
    const lines = all('.line', block), longest = Math.max(...lines.map(inLetters));
    // Use the spare width of a short line. Two boxes one below the other have letters of one size.
    const near = block.previousElementSibling?.matches('.codeblock') ? block.previousElementSibling : null;
    const chars = Math.max(70, Math.min(Math.ceil(longest), 88), near?.style.getPropertyValue('--chars') ?? 0);
    for (const box of [near, block]) box?.style.setProperty('--chars', chars);
    if (file) {
      const bar = make(source ? 'a' : 'div', 'file plain', escape(file));
      if (source) {
        bar.href = source[3];
        bar.append(make('span', 'code-link', file.endsWith('.py') ? 'فایل کامل' : 'دیدن کد'));
      }
      block.prepend(bar);
    }
    // The notes on the code: a line of the book, and what it does. A long excerpt has two boxes with the same name.
    for (const note of o.notes[`${source?.[1]}#${source?.[2]}`] ?? []) {
      const [start, title, words] = note;
      for (const line of lines.filter((l) => l.textContent.trim() === start)) {
        line.classList.add('noted');
        line.insertAdjacentHTML('afterend', `<span class="say" dir="rtl"><b>${title}:</b> ${words}</span>`);
        note.used = (note.used ?? 0) + 1;
      }
    }
    // A page break needs eight lines on each side, and a note takes the place of two lines.
    // Between two functions, with two empty lines, a function of three lines is enough.
    const space = lines.map((line) => (line.matches('.noted') ? 3 : 1)), total = space.reduce((a, b) => a + b);
    let above = 0;
    lines.forEach((line, i) => {
      above += space[i];
      const [up, down] = i && !text(lines[i - 1]) && !text(line) ? [5, 3] : [8, 8];
      if (above < up || total - above < down) line.classList.add('hold');
    });
    if (lines.slice(0, -1).every((line) => line.matches('.hold'))) block.classList.add('whole');
    // The first line of a function does not stand at the end of a page without its body.
    lines.forEach((line, i) => { if (/^(?:@|(?:async )?def |class )/u.test(line.textContent)) for (const l of lines.slice(i, i + 2)) l.classList.add('hold'); });
    // The same for a comment, and for a line that opens a block or a bracket.
    for (const line of lines) if (/^\s*#|[:([{]\s*$/u.test(line.textContent)) line.classList.add('hold');
    holdPairs(lines);
    // The end of the box holds nothing. With the block after it, the box would go to the next page although it fits.
    lines.at(-1).classList.remove('hold');
    for (const line of lines) if (line.matches('.noted.hold')) line.nextSibling.classList.add('hold');
  }
  // A long prompt that goes to the next page takes at least three lines with it.
  for (const box of all('pre.example--long')) {
    const lines = all('.bidi-line', box);
    for (const line of [...lines.slice(0, 2), ...lines.slice(-4, -1)]) line.classList.add('hold');
    holdPairs(lines);
  }
  // An English sentence between two quote marks runs from left to right with its own full stop or question mark.
  for (const line of all('pre.example .bidi-line[dir="rtl"]')) line.innerHTML = line.innerHTML.replace(/(?<=«)[A-Za-z][^«»<>\u0600-\u06ff]*[.?!](?=»)/gu, '<bdi dir="ltr">$&</bdi>');
  // A Persian prompt between two backticks is a sentence: it runs from right to left, in the letters of the text.
  for (const code of all('.chapter-body :not(pre) > code')) {
    if (/^[\u0600-\u06ff].* /u.test(text(code))) { code.dir = 'rtl'; code.classList.add('persian'); }
  }
  const lost = Object.entries(o.notes).flatMap(([name, list]) => list.filter((note) => note.used !== 1).map(([start]) => `${name}: ${start}`));
  if (lost.length && !o.sample) throw new Error(`These notes need exactly one line of code:\n${lost.join('\n')}`);

  // The sign before and after a code word or a formula stays on its line.
  for (const box of all('.chapter-body .keep, .chapter-body .math-inline:not(.math-long)')) {
    const before = box.previousSibling, after = box.nextSibling;
    const open = before?.nodeType === 3 ? before.data.match(/[(«]+$/u)?.[0] : '', close = after?.nodeType === 3 ? after.data.match(/^[)».،؛:؟!]+/u)?.[0] : '';
    if (!open && !close) continue;
    const row = make('span', 'keep');
    box.before(row);
    if (open) { before.data = before.data.slice(0, -open.length); row.append(open); }
    row.append(box);
    if (close) { after.data = after.data.slice(close.length); row.append(close); }
  }

  // « پر» shows a token that starts with a space. The line does not break at that space.
  for (const box of all('.chapter-body')) {
    const walk = document.createTreeWalker(box, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) if (/« | »/u.test(walk.currentNode.data) && !walk.currentNode.parentElement.closest('pre')) walk.currentNode.data = walk.currentNode.data.replace(/(?<=«) | (?=»)/gu, '\u00a0');
  }

  /* ---- the ends of paragraphs and pages ---- */
  // A short last word does not stand alone on its line: the space before it does not break.
  for (const p of all('.chapter-body :is(p, li, figcaption)')) {
    if (p.querySelector('p, ul, ol') || text(p).length < 60) continue;
    const walk = document.createTreeWalker(p, NodeFilter.SHOW_TEXT), nodes = [];
    while (walk.nextNode()) if (!walk.currentNode.parentElement.closest('code, .katex')) nodes.push(walk.currentNode);
    let tail = '';
    for (const [i, node] of nodes.reverse().entries()) { // a number, a Latin word and a link have a node of their own
      const at = (tail ? node.data : node.data.trimEnd()).lastIndexOf(' ');
      if (at < 0) { tail = node.data + tail; if (tail.length > 9) break; continue; }
      if ((node.data.slice(at + 1) + tail).trim().length <= 9 && (node.data.slice(0, at).trim() || nodes[i + 1])) node.data = `${node.data.slice(0, at)}\u00a0${node.data.slice(at + 1)}`;
      break;
    }
  }
  // Only a short paragraph goes to the next page together with the block after it. A longer one stays complete at the end of
  // its page: without this, its last two lines go with the block, and a sentence stops above an empty space.
  for (const p of all('.chapter-body > p')) if (text(p).length > 140) p.classList.add('free');
  // A long point of a list may go over the end of a page, two lines on each side.
  for (const li of all('.chapter-body li')) if (text(li).length > 260) li.classList.add('long');
  // A point of one line does not stand alone at the end or the start of a page.
  for (const li of all('.chapter-body li')) if (text(li).length < 75) li.classList.add('short');

  /* ---- tables ---- */
  // A plus after a code box stands on the wrong side in a line from right to left.
  for (const code of all('td code')) {
    const box = code.closest('.keep') ?? code, next = box.nextSibling;
    if (next?.nodeType === 3 && /^\+/u.test(next.data)) { next.data = next.data.slice(1); code.append('+'); }
  }
  /** About the width of a word in a table, in thirds of a millimetre. A Persian letter is narrow, and a half space has no width. */
  const wide = (word) => [...word].reduce((sum, c) => sum + (c === '\u200c' ? 0 : /[\u0600-\u06ff]/u.test(c) ? 4.7 : /[A-Z\d]/u.test(c) ? 6.8 : 5.7), 0);
  /** A column gets a width that fits its text, but its longest word must have a place. */
  function columnWidths(rows, heads, dense) {
    const columns = heads.map((_, i) => rows.map((row) => (row.children[i] ? text(row.children[i]) : '')));
    const pieces = (t) => (t.length < 9 ? [t] : t.split(/ |(?<=-)/u)); // «فصل ۱۲» stays on one line, and so does code
    const code = (i) => rows.flatMap((row) => (row.children[i] ? all('.keep', row.children[i]) : [])).map((e) => text(e).length * 5 + 10);
    const names = (i) => rows.flatMap((row) => (row.children[i] ? all('.latin-token', row.children[i]) : [])).map((e) => wide(text(e))); // theme.css does not break a Latin name
    const squares = (i) => rows.map((row) => (row.children[i] ? all('.dot', row.children[i]).length * 14 : 0)); // a score stays on one line
    const least = columns.map((cells, i) => Math.max(...cells.flatMap((t, row) => pieces(t).map((word) => wide(word) * (row ? 1 : 1.12))), ...names(i), ...code(i), ...squares(i)) * (dense ? 0.92 : 1) + (dense ? 12 : 24));
    const need = columns.map((cells) => Math.sqrt(cells.reduce((n, t) => n + t.length, 0) / cells.length + 2));
    const width = heads.map(() => 0), open = new Set(heads.keys());
    let left = 402;
    if (least.reduce((a, b) => a + b) > left) return null;
    for (let small = true; small;) {
      const sum = [...open].reduce((n, i) => n + need[i], 0);
      small = [...open].find((i) => (need[i] / sum) * left < least[i]);
      if (small === undefined) for (const i of open) width[i] = (need[i] / sum) * left;
      else { width[small] = least[small]; left -= least[small]; open.delete(small); small = true; }
    }
    return width;
  }
  for (const table of all('.table-wrap table')) {
    const heads = all('thead th', table), rows = all('tbody tr', table);
    // No page break in a small table, so no picture can come between its lines. Four rows of long texts fill half a page, so they may break in the middle.
    const small = rows.length < 6 && (rows.length < 4 || text(table).length < 450);
    if (small) table.closest('.table-wrap').classList.add('whole');
    const dense = heads.length > 4 || (heads.length > 3 && rows.length > 40); // smaller letters: many columns, or a glossary
    if (dense) table.classList.add('dense');
    // Vivliostyle rounds each column up when a table goes over the end of a page. Whole pixels keep the table inside the text: 506 of its 506.46 px.
    table.style.width = '506px';
    const bars = table.querySelector('.bar, .bar-2'), measured = () => heads.map((th) => (th.getBoundingClientRect().width * 402) / 506);
    const widths = (!bars && heads.length > 1 && columnWidths([table.querySelector('thead tr'), ...rows], heads, dense)) || measured();
    const edge = (n) => Math.round((widths.slice(0, n).reduce((a, b) => a + b, 0) / 402) * 506);
    table.style.tableLayout = 'fixed';
    heads.forEach((th, i) => { th.style.width = `${edge(i + 1) - edge(i)}px`; });
    if (rows.length > 4 || !small) table.closest('.heading-table-group')?.classList.add('long');
    // The first row stays with the second one, but a row of three lines or more can stand alone below its head.
    if ([...rows[0].children].some((cell, i) => wide(text(cell)) > 2 * (widths[i] - 22))) table.classList.add('tall');
  }

  /* ---- the page that explains the keys ---- */
  const bars = '<p class="inline"><span class="dots"><i class="dot"></i><i class="dot"></i><i class="dot"></i><i class="dot"></i><i class="dot off"></i></span>نمره، ۴ از ۵</p>';
  const groups = o.legend.map(([title, keys]) => `<h3>${title}</h3><div class="keys">${keys.map(([name, words]) => `<div>${icon(name)}<span>${words}</span></div>`).join('')}</div>`);
  const legend = make('section', 'legend', `<h2><i class="sign"></i><span class="title">نشانه‌های این کتاب</span></h2>${groups.join('')}<h3>توی جدول‌ها</h3><div class="signs">${o.book === 'basics' ? `${bars}<p class="inline"><i class="bar"></i>مقدار</p><p class="inline"><i class="bar-2"></i>مقدار دوم</p>` : '<p class="inline"><i class="bar-2"></i><i class="bar"></i>نوار بلندتر یعنی عدد بزرگ‌تر؛ رنگ فقط ستون‌ها رو جدا می‌کنه</p>'}</div>`);
  document.querySelector('.colophon').after(legend);
  const explained = new Set(o.legend.flatMap(([, keys]) => keys.map(([name]) => name)));
  for (const { src } of all('.chapter-body .icon')) {
    const name = src.match(/([a-z]+)\.svg$/u)[1];
    if (!explained.has(name)) throw new Error(`The page with the keys does not explain "${name}", see look.mjs.`);
  }
}

/** Add the running head and page number after pagination. */
export function furnish(o) {
  const fa = (n) => String(n).replace(/\d/gu, (d) => '۰۱۲۳۴۵۶۷۸۹'[d]);
  document.documentElement.lang = 'fa'; // the page belongs to the viewer, and without this the PDF says en-US to a screen reader
  document.querySelectorAll('img:not([alt])').forEach((e) => e.setAttribute('alt', '')); // Vivliostyle drops an empty alt
  document.head.insertAdjacentHTML('beforeend', `<style>${o.css}</style>`);
  // A code box or a long prompt can go to the next page between two parts. The empty lines there would leave an empty strip in the box.
  for (const code of document.querySelectorAll('.codeblock code, pre.example--long')) {
    for (const end of ['firstElementChild', 'lastElementChild']) while (code[end] && !code[end].textContent.trim()) code[end].remove();
  }
  // After the page breaks, so the pages do not change. A PDF gets the text of a formula only from a picture with an alt text.
  for (const formula of document.querySelectorAll('.katex[data-tex]')) {
    const parts = formula.querySelector('.katex-html'), first = parts.querySelector('.katex-base');
    parts.removeAttribute('aria-hidden');
    for (const part of parts.querySelectorAll('.katex-base > *')) part.setAttribute('aria-hidden', 'true');
    first.insertAdjacentHTML('beforeend', '<img style="position:absolute;width:1px;height:1px;opacity:.01" src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7">');
    first.lastChild.alt = formula.dataset.tex;
  }
  const pages = [...document.querySelectorAll('[data-vivliostyle-page-container]')];
  pages.forEach((page, i) => {
    const side = page.dataset.vivliostylePageSide; // the outer side: "right" or "left"
    const box = page.querySelector('[data-vivliostyle-bleed-box]') ?? page;
    const chapter = page.querySelector('.chapter'), opens = page.querySelector('.chapter-opener');
    // A full picture ends a hair before the edge, or it needs a second page. The page itself fills the rest.
    const picture = page.querySelector('.cover, .part-transition')?.style.backgroundImage;
    if (picture?.includes('.jpg')) box.style.background = `${picture} center / 100% 100%`;
    if (page.querySelector('.part-transition')) return;
    const add = (name, html) => { const e = document.createElement('div'); e.className = `on-page ${name} ${side}`; e.ariaHidden = 'true'; e.innerHTML = html; box.append(e); return e; };
    if (!i) return; // the cover
    const foot = add('on-number', `<span aria-hidden="true">${fa(i + 1)}</span>`);
    foot.removeAttribute('aria-hidden');
    const link = document.createElement('a');
    link.href = document.querySelector('.colophon-qr').href;
    link.textContent = link.href.replace('https://', '');
    foot.append(link);
    if (!chapter || opens) return;
    add('on-head', `<b>${o.volume.name}</b><i></i><span>${chapter.dataset.run}</span>`);
  });
  return pages.length;
}
