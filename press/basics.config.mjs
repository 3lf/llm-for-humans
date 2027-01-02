// The PDF of the practical book. SAMPLE="9-11" builds only these chapters, for work on the look. The first one must begin a part.
import { defineBook } from './book.mjs';
import { volumes } from './volumes.mjs';

// Pictures that do not fit on the page of their paragraph. The build tells when this list needs a change.
const floats = [
  'vis-12-function-calling-sequence',
  'vis-19-defense-in-depth-lethal-trifecta',
  'vis-24-fine-tuning-roadmap',
];
// Chapters with a little less space, so that their last page does not hold only some lines. The build tells this, too.
const tight = [2, 4, 5, 6, 7, 8, 9, 11, 12, 14, 16, 17, 18, 19, 23, 29];

export default await defineBook({
  ...volumes.basics,
  floats, tight,
  screenPictures: 'press/.build/figures-screen', // see "figures" in package.json
  figureCode: ['basics/figures', 'engineering/figures'],
  cover: { first: 'LLM', rest: 'به زبان آدمیزاد', deck: 'هر چیزی که برای فهم مدل‌های زبانی لازمه، ساده و روشن' },
  chapterOnly: [
    'چطور پرامپت‌های بهتری بنویسیم؟', 'پارامترهای مهم در کار با LLMها', 'تکنیک‌های پرامپت‌نویسی',
    'مشکلات معروف LLMها', 'چطور دقت و امنیت LLM رو بالاتر ببریم؟',
  ],
});
