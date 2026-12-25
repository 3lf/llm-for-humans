export const MODEL_TABLE_HEADER = '| مدل | ارائه‌دهنده | نوع | کانتکست | ورودی و خروجی | نکته کلیدی |';
export const additionalMixedDirectionTokens = ['Persian-Phi'];

// Snapshot tables use outer pipes and contain no literal pipes in their cells.
export function snapshotRows(source, header) {
  const lines = source.split(/\r?\n/u);
  const start = lines.findIndex((line) => line.trim() === header);
  if (start < 0) throw new Error(`Missing table: ${header}`);
  const width = header.split('|').length - 2;
  const rows = [];
  for (const line of lines.slice(start + 1)) {
    const row = line.trim();
    if (!row.startsWith('|')) break;
    const cells = row.split('|').slice(1, -1).map((cell) => cell.trim());
    if (!row.endsWith('|') || cells.length !== width) {
      throw new Error(`Expected ${width} columns: ${row}`);
    }
    rows.push(cells);
  }
  const separator = rows.shift();
  if (!separator?.every((cell) => /^:?-+:?$/u.test(cell)) || !rows.length) {
    throw new Error(`Missing separator or data rows: ${header}`);
  }
  return rows;
}

export function extractModelContextTokens(source) {
  const tokens = snapshotRows(source, MODEL_TABLE_HEADER).map((row) => {
    const context = row[3];
    if (!/^[0-9]+(?:\.[0-9]+)?[MK]$/u.test(context)) {
      throw new Error(`Model row without a valid context token: ${row}`);
    }
    return context;
  });
  return [...new Set(tokens)];
}

export function configuredSourceSelectors(config) {
  return [
    ...(config.images?.classRules ?? []).map((rule) => ({ ...rule, selector: rule.endsWith, sourceForm: 'literal' })),
    ...(config.contentRules?.calloutClassRules ?? []).map((rule) => ({ ...rule, selector: rule.contains, sourceForm: 'literal' })),
    ...(config.contentRules?.paragraphClassRules ?? []).map((rule) => ({ ...rule, selector: rule.startsWith, sourceForm: 'visible-text' })),
    ...(config.contentRules?.chapterClassRules ?? []).map((rule) => ({ ...rule, selector: rule.titleStartsWith, sourceForm: 'h1' })),
  ];
}
