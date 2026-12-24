import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const STRONG_CHARACTER = /[\p{Script=Arabic}\p{Script=Latin}]/u;
const LATIN_CHARACTER = /\p{Script=Latin}/u;
const SLUG_CHARACTER = /[\p{Alphabetic}\p{Mark}\p{Number}]/u;
export const GITHUB_README_RENDER_LIMIT_BYTES = 500 * 1024;
const FULL_README = 'https://github.com/3lf/llm-for-humans/blob/main/README.md';
// Both addresses show the whole text. The first one is rendered, so new links use it.
const FULL_TEXT_LINK = /\]\((https:\/\/(?:github\.com\/3lf\/llm-for-humans\/blob\/main|raw\.githubusercontent\.com\/3lf\/llm-for-humans\/(?:refs\/heads\/)?main)\/README\.md)(?:#[^\s)]*)?\)/u;

function splitBlockQuotePrefix(line) {
  let cursor = 0;
  let depth = 0;

  while (true) {
    const markerStart = cursor;
    let indentation = 0;
    while (indentation < 3 && line[cursor] === ' ') {
      cursor += 1;
      indentation += 1;
    }
    if (line[cursor] !== '>') {
      cursor = markerStart;
      break;
    }
    cursor += 1;
    if (line[cursor] === ' ') cursor += 1;
    depth += 1;
  }

  return { body: line.slice(cursor), depth };
}

function parseFenceOpener(line) {
  const quote = splitBlockQuotePrefix(line);
  const match = quote.body.match(/^ {0,3}(`{3,}|~{3,})(.*)$/u);
  if (!match) return null;

  const marker = match[1];
  if (marker[0] === '`' && match[2].includes('`')) return null;
  return { character: marker[0], depth: quote.depth, length: marker.length };
}

function isFenceCloser(line, fence) {
  const quote = splitBlockQuotePrefix(line);
  if (quote.depth !== fence.depth) return false;
  const match = quote.body.match(/^ {0,3}(`+|~+)[ \t]*$/u);
  return Boolean(
    match
    && match[1][0] === fence.character
    && match[1].length >= fence.length,
  );
}

function isIndentedCodeLine(line) {
  const { body } = splitBlockQuotePrefix(line);
  let columns = 0;
  for (const character of body) {
    if (character === ' ') {
      columns += 1;
    } else if (character === '\t') {
      columns += 4 - (columns % 4);
    } else {
      break;
    }
    if (columns >= 4) return true;
  }
  return false;
}

function stripHtmlCommentLine(line, inComment) {
  const codeMasked = maskInlineCode(line);
  const visible = [];
  let cursor = 0;
  while (cursor < line.length) {
    if (inComment) {
      const end = line.indexOf('-->', cursor);
      if (end < 0) break;
      cursor = end + 3;
      inComment = false;
    } else {
      const start = codeMasked.indexOf('<!--', cursor);
      if (start < 0) {
        visible.push(line.slice(cursor));
        break;
      }
      visible.push(line.slice(cursor, start));
      cursor = start + 4;
      inComment = true;
    }
  }
  return { line: visible.join(''), inComment };
}

function sourceLines(source) {
  const result = [];
  let fence = null;
  let indentedCode = false;
  let htmlComment = false;
  let previousLineWasBlank = true;

  for (const [index, rawLine] of source.split(/\r?\n/u).entries()) {
    let line = rawLine;
    if (fence) {
      if (isFenceCloser(line, fence)) {
        fence = null;
        previousLineWasBlank = true;
        result.push({ closingFence: true, inFence: true, line, lineNumber: index + 1 });
      } else {
        result.push({ closingFence: false, inFence: true, line, lineNumber: index + 1 });
      }
      continue;
    }

    let startsAfterCode = false;
    if (indentedCode) {
      if (!line.trim() || isIndentedCodeLine(line)) {
        result.push({ closingFence: false, inFence: true, line, lineNumber: index + 1 });
        continue;
      }
      indentedCode = false;
      startsAfterCode = true;
    }

    const opener = htmlComment ? null : parseFenceOpener(line);
    if (opener) {
      fence = opener;
      previousLineWasBlank = false;
      result.push({ closingFence: false, inFence: true, line, lineNumber: index + 1 });
      continue;
    }

    if (!htmlComment && previousLineWasBlank && line.trim() && isIndentedCodeLine(line)) {
      indentedCode = true;
      previousLineWasBlank = false;
      result.push({ closingFence: false, inFence: true, line, lineNumber: index + 1 });
      continue;
    }

    ({ line, inComment: htmlComment } = stripHtmlCommentLine(line, htmlComment));
    result.push({ closingFence: false, inFence: false, line, lineNumber: index + 1, startsAfterCode });
    previousLineWasBlank = !line.trim();
  }

  return result;
}

export function findUnsafeGitHubBlockStarts(source) {
  const ltr = [];
  let previousWasBlank = true;

  for (const entry of sourceLines(source)) {
    if (entry.inFence) {
      if (entry.closingFence) previousWasBlank = true;
      continue;
    }

    if (entry.startsAfterCode) previousWasBlank = true;

    const trimmed = entry.line.trim();
    if (!trimmed) {
      previousWasBlank = true;
      continue;
    }

    const quote = splitBlockQuotePrefix(entry.line);
    const markedBlock = quote.body.match(
      /^\s*(?:(?:[-*+]\s+)|(?:[0-9۰-۹]+\.\s+)|(?:#{1,6}\s+))(.+)$/u,
    );
    let content = markedBlock?.[1]?.trim() ?? (quote.depth > 0 ? quote.body.trim() : null);
    const blockProbe = quote.body.trim();
    if (
      !content
      && previousWasBlank
      && !/^(?:<|!\[|\||-{3,}$|\[[^\]]+\]:)/u.test(blockProbe)
    ) {
      content = trimmed;
    }

    if (content) {
      const visibleStart = content.replace(/^[*_~`]+/u, '');
      const firstStrong = [...visibleStart].find((character) => STRONG_CHARACTER.test(character));
      if (firstStrong && LATIN_CHARACTER.test(firstStrong)) ltr.push(entry.lineNumber);
    }
    previousWasBlank = false;
  }

  return { ltr };
}

function decodeHtmlEntities(value) {
  const named = new Map([
    ['amp', '&'],
    ['apos', "'"],
    ['gt', '>'],
    ['lt', '<'],
    ['nbsp', ' '],
    ['quot', '"'],
    ['zwnj', '\u200c'],
    ['zwj', '\u200d'],
  ]);
  return value.replace(/&(#(?:x[0-9a-f]+|[0-9]+)|[a-z]+);/giu, (entity, key) => {
    if (key[0] !== '#') return named.get(key.toLowerCase()) ?? entity;
    const hexadecimal = key[1]?.toLowerCase() === 'x';
    const codePoint = Number.parseInt(key.slice(hexadecimal ? 2 : 1), hexadecimal ? 16 : 10);
    try {
      return String.fromCodePoint(codePoint);
    } catch {
      return entity;
    }
  });
}

function replaceInlineCode(value) {
  return value.replace(/(`+)(.*?)\1/gu, (_match, _marker, content) => {
    const collapsed = content.replace(/[ \t]+/gu, ' ');
    if (/^ .* $/u.test(collapsed) && !/^ +$/u.test(collapsed)) return collapsed.slice(1, -1);
    return collapsed;
  });
}

export function visibleHeadingText(markdown) {
  let value = markdown;
  value = replaceInlineCode(value);
  value = value.replace(/!?\[([^\]\r\n]*)\]\([^)]*\)/gu, '$1');
  value = value.replace(/!?\[([^\]\r\n]*)\]\[[^\]\r\n]*\]/gu, '$1');
  value = value.replace(/<[^>]+>/gu, '');
  for (const delimiter of ['**', '__', '~~', '*', '_']) {
    const escaped = delimiter.replace(/[.*+?^${}()|[\]\\]/gu, '\\$&');
    value = value.replace(new RegExp(`${escaped}(.+?)${escaped}`, 'gu'), '$1');
  }
  return decodeHtmlEntities(value);
}

export function githubHeadingSlug(markdown) {
  const visible = visibleHeadingText(markdown).toLowerCase();
  const retained = [...visible].filter((character) => (
    character === ' '
    || character === '-'
    || character === '_'
    || character === '\u200c'
    || character === '\u200d'
    || SLUG_CHARACTER.test(character)
  ));
  return retained.join('').replace(/ /gu, '-');
}

function extractHeading(line) {
  const match = line.match(/^ {0,3}(#{1,6})(?:[ \t]+(.+?)|[ \t]*)$/u);
  if (!match || !match[2]) return null;
  const markdown = match[2].replace(/[ \t]+#+[ \t]*$/u, '').trimEnd();
  return { markdown, text: visibleHeadingText(markdown) };
}

function maskInlineCode(line) {
  return line.replace(/(`+)(.*?)\1/gu, (match) => ' '.repeat(match.length));
}

function decodeFragment(fragment) {
  try {
    return decodeURIComponent(fragment);
  } catch {
    return fragment;
  }
}

export function validateInternalAnchors(source) {
  const headings = [];
  const links = [];
  const explicitAnchors = [];
  const occupied = new Set();
  const nextSuffix = new Map();
  let nearestHeading = null;

  for (const entry of sourceLines(source)) {
    if (entry.inFence) continue;

    for (const match of maskInlineCode(entry.line).matchAll(/^ {0,3}<a\s+[^>]*\b(?:id|name)=["']([^"']+)["'][^>]*>/giu)) {
      explicitAnchors.push(decodeHtmlEntities(match[1]));
    }

    const heading = extractHeading(entry.line);
    if (heading) {
      const base = githubHeadingSlug(heading.markdown);
      let slug = base;
      let suffix = nextSuffix.get(base) ?? 0;
      while (occupied.has(slug)) {
        suffix += 1;
        slug = `${base}-${suffix}`;
      }
      nextSuffix.set(base, suffix);
      occupied.add(slug);
      nearestHeading = heading.text;
      headings.push({ line: entry.lineNumber, slug, text: heading.text });
    }

    const linkSource = maskInlineCode(entry.line);
    const linkPattern = /\[[^\]\r\n]*\]\(\s*(#[^\s)]+)(?:\s+[^)]*)?\)/gu;
    // A link to a heading of the full page must name a real heading too.
    for (const match of linkSource.replaceAll(`](${FULL_README}#`, '](#').matchAll(linkPattern)) {
      const fragment = match[1];
      links.push({
        fragment,
        line: entry.lineNumber,
        nearestHeading: nearestHeading ?? '(document start)',
        target: decodeFragment(fragment.slice(1)),
      });
    }
  }

  const mismatches = links
    .filter((link) => !occupied.has(link.target) && !explicitAnchors.includes(link.target))
    .map(({ fragment, line, nearestHeading }) => ({ fragment, line, nearestHeading }));

  return { headings, links, mismatches, explicitAnchors };
}

export function validateGitHubReadmeVisibility(source) {
  const byteLength = Buffer.byteLength(source, 'utf8');
  const exceedsRenderLimit = byteLength > GITHUB_README_RENDER_LIMIT_BYTES;
  const notice = source.match(/<!-- github-full-readme -->\r?\n(> [^\r\n]+)/u);
  const fullTextUrl = notice?.[1].match(FULL_TEXT_LINK)?.[1] ?? null;
  const toc = validateInternalAnchors(source).headings.find(({ text }) => text.startsWith('فهرست مطالب'));
  const noticeLine = notice ? source.slice(0, notice.index).split(/\r?\n/u).length : null;
  const noticeIsVisible = notice
    && sourceLines(source).some((entry) => !entry.inFence && entry.lineNumber === noticeLine + 1 && entry.line === notice[1])
    && Buffer.byteLength(source.slice(0, notice.index + notice[0].length), 'utf8') <= GITHUB_README_RENDER_LIMIT_BYTES
    && (!toc || noticeLine < toc.line);

  if (exceedsRenderLimit && (!fullTextUrl || !noticeIsVisible)) {
    throw new Error('README exceeds GitHub\'s render limit; add a visible full-text notice with a link to the whole README before the table of contents.');
  }
  if (exceedsRenderLimit) {
    // A heading can exist in the full file but be missing from GitHub's preview.
    const preview = Buffer.from(source).subarray(0, GITHUB_README_RENDER_LIMIT_BYTES).toString();
    const lines = sourceLines(preview);
    const hasFallback = (entry) => !entry.inFence
      && FULL_TEXT_LINK.test(maskInlineCode(entry.line));
    const tocFallback = lines.find((entry) => entry.lineNumber > toc?.line
      && entry.line.startsWith('> ') && hasFallback(entry));
    const broken = validateInternalAnchors(preview).mismatches.filter(({ line, nearestHeading }) => {
      if (hasFallback(lines[line - 1])) return false;
      return !(nearestHeading === toc?.text && tocFallback?.lineNumber < line);
    });
    if (broken.length) {
      throw new Error('Links beyond GitHub preview without a full-text fallback on lines: '
        + broken.map(({ line }) => line).join(', '));
    }
  }
  return { byteLength, exceedsRenderLimit, fullTextUrl, noticeLine };
}

function formatLines(lines) {
  return lines.length > 0 ? lines.join(', ') : 'none';
}

function runCli() {
  const sourcePath = resolve(process.argv[2] ?? 'README.md');
  const source = readFileSync(sourcePath, 'utf8');
  const unsafe = findUnsafeGitHubBlockStarts(source);
  const anchors = validateInternalAnchors(source);
  let failed = false;

  if (unsafe.ltr.length > 0) {
    console.error(`Latin-directed prose blocks: ${formatLines(unsafe.ltr)}`);
    failed = true;
  }
  if (anchors.mismatches.length > 0) {
    console.error('Internal anchor mismatches:');
    for (const mismatch of anchors.mismatches) {
      console.error(
        `line ${mismatch.line}: fragment "${mismatch.fragment}" (nearest heading: "${mismatch.nearestHeading}")`,
      );
    }
    failed = true;
  }
  try {
    const visibility = validateGitHubReadmeVisibility(source);
    if (visibility.exceedsRenderLimit) {
      console.warn(`README is ${visibility.byteLength} bytes (GitHub limit: ${GITHUB_README_RENDER_LIMIT_BYTES}); the visible notice links to the whole README.`);
    }
  } catch (error) {
    console.error(error.message);
    failed = true;
  }
  if (failed) {
    process.exitCode = 1;
    return;
  }

  console.log(
    `README source QA passed: RTL block starts, ${anchors.headings.length} headings, and ${anchors.links.length} internal links.`,
  );
}

const invokedModule = process.argv[1] ? pathToFileURL(resolve(process.argv[1])).href : null;
if (import.meta.url === invokedModule) runCli();
