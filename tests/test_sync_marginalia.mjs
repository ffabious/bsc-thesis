import test from 'node:test';
import assert from 'node:assert/strict';
import { markdownToLatex, escapeLatex, slugify } from '../scripts/sync_marginalia.mjs';

test('converts headings, citations, math, and cross-references cleanly', () => {
  const cited = new Set();
  const md = [
    '# Overview & Setup',
    '',
    'This compares NDCG@10 and Recall@100 with tolerance $10^{-5}$ [@P011_SASRec; @P031_PinnerFormer].',
    'See [Section 2.6.2](#sec:reuse-of-computation) and [Table I](#tab:maintenance-approaches).',
    'Gain is 13.9% over baseline [see @P032_TransAct, p. 4].',
  ].join('\n');

  const tex = markdownToLatex(md, { citedKeys: cited });
  assert.match(tex, /\\section\{Overview \\& Setup\}\n\\label\{sec:overview-setup\}/);
  assert.match(tex, /NDCG@10 and Recall@100 with tolerance \$10\^\{-5\}\$ \\cite\{P011_SASRec,P031_PinnerFormer\}\./);
  assert.match(tex, /Section~\\ref\{sec:reuse-of-computation\}/);
  assert.match(tex, /Table~\\ref\{tab:maintenance-approaches\}/);
  assert.match(tex, /13\.9\\% over baseline \\cite\[see\]\[p\. 4\]\{P032_TransAct\}\./);
  assert.deepEqual([...cited].sort(), ['P011_SASRec', 'P031_PinnerFormer', 'P032_TransAct']);
});

test('converts GFM markdown tables with hidden Marginalia metadata comments to booktabs tabularx', () => {
  const cited = new Set();
  const md = [
    '%% table: label=tab:demo; caption=Comparison of Methods; cols=3.0cm,X,X %%',
    '| Work | Mechanism | Limit |',
    '| --- | --- | --- |',
    '| PinnerFormer [@P031_PinnerFormer] | Daily batch | 14-day target |',
    '| Long-History UT [@P035_LongHistoryUserTransformers] | Weekly & click | Ad CTR |',
  ].join('\n');

  const tex = markdownToLatex(md, { citedKeys: cited });
  assert.match(tex, /\\caption\{Comparison of Methods\}/);
  assert.match(tex, /\\label\{tab:demo\}/);
  assert.match(tex, /\\begin\{tabularx\}\{\\textwidth\}\{>\{\\raggedright\\arraybackslash\}p\{3\.0cm\}>\{\\raggedright\\arraybackslash\}X>\{\\raggedright\\arraybackslash\}X\}/);
  assert.match(tex, /PinnerFormer \\cite\{P031_PinnerFormer\} & Daily batch & 14-day target \\\\/);
  assert.match(tex, /Weekly \\& click/);
  assert.equal(tex.includes('%%'), false);
});

test('strips standalone Obsidian comments and handles lists', () => {
  const md = [
    '%% internal todo note %%',
    '- first item',
    '- second item',
    '',
    '1. step one',
    '2. step two',
  ].join('\n');

  const tex = markdownToLatex(md);
  assert.equal(tex.includes('internal todo'), false);
  assert.match(tex, /\\begin\{itemize\}\n  \\item first item\n  \\item second item\n\\end\{itemize\}/);
  assert.match(tex, /\\begin\{enumerate\}\n  \\item step one\n  \\item step two\n\\end\{enumerate\}/);
});

test('escapeLatex and slugify edge cases', () => {
  assert.equal(escapeLatex('a_b % & #'), 'a\\_b \\% \\& \\#');
  assert.equal(slugify('Datasets, Evaluation, and Reproducibility'), 'datasets-evaluation-and-reproducibility');
});
