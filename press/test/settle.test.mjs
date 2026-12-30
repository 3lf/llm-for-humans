import assert from 'node:assert/strict';
import { test } from 'node:test';
import { follow } from '../settle.mjs';

const settings = "const floats = [\n  'vis-02-b',\n  'vis-03-c',\n];\nconst tight = [2, 10];\nexport default { floats, tight };\n";
const page = 'images/vis-01-a.webp images/vis-02-b.webp images/vis-03-c.webp';
const advice = [
  'page 9: [REMOVE_FLOAT] vis-02-b fits on the page of its paragraph, remove it from floats',
  'page 20: [ADD_FLOAT] vis-01-a 71 mm are empty, add vis-01-a to floats',
  'page 31: [PAGE_OVERFLOW] [TIGHTEN] appendix-4 15 mm run out of the page, add appendix-4 to tight',
  'page 40: [TIGHTEN] 3 the last page of the chapter is almost empty, add 3 to tight',
  'page 52: [TIGHT] the last page of the chapter is almost empty, although it is in tight',
];

test('the advice of the build goes into the two lists of the settings', () => {
  assert.equal(follow(settings, advice, page, new Set()), "const floats = [\n  'vis-01-a',\n  'vis-03-c',\n];\nconst tight = [2, 3, 10, 'appendix-4'];\nexport default { floats, tight };\n");
});
test('a picture that left the list does not come back', () => {
  const out = new Set();
  const first = follow(settings, advice, page, out);
  assert.equal(follow(first, ['page 9: [ADD_FLOAT] vis-02-b 80 mm are empty, add vis-02-b to floats'], page, out), first);
});

test('the warning code identifies a split title even if its message changes', () => {
  for (const message of ['breaks the title', 'splits the title', 'تیتر شکسته شده']) {
    const out = new Set();
    const result = follow(settings, [`page 12: [TITLE_SPLIT] vis-03-c ${message}`], page, out);
    assert.ok(out.has('vis-03-c'));
    assert.doesNotMatch(result, /vis-03-c/u);
  }
});
