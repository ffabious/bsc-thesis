import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { markdownToLatex, escapeLatex, slugify, runSync } from '../scripts/sync_marginalia.mjs';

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

test('sync preserves LaTeX chapters and exports incoming notes separately', async (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'thesis-sync-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const dbPath = path.join(root, 'notes.db');
  const db = new DatabaseSync(dbPath);
  db.exec('CREATE TABLE notebooks (owner TEXT, revision INTEGER, updated TEXT, body TEXT)');
  db.prepare('INSERT INTO notebooks VALUES (?, ?, ?, ?)').run('writer', 1, '2026-12-17', JSON.stringify({
    notes: [
      { kind: 'draft', title: 'Methodology', body: 'Incoming text', id: 'm' },
      { kind: 'draft', title: 'Abstract', body: 'New abstract', id: 'a' },
    ],
  }));
  db.close();
  const thesis = path.join(root, 'thesis');
  const config = path.join(root, 'sync.json');
  fs.mkdirSync(path.join(thesis, 'chapters'), { recursive: true });
  fs.writeFileSync(config, JSON.stringify({
    db_path: dbPath, owner: 'writer', thesis_dir: thesis, bib_file: path.join(thesis, 'ref.bib'),
    chapters: [
      { match_titles: ['Methodology'], output: 'chapters/chapter3.tex', chapter_title: 'Methods', label: 'chap:met' },
      { match_titles: ['Abstract'], output: 'chapters/abstract.tex', mode: 'abstract' },
    ],
  }));
  const local = path.join(thesis, 'chapters/chapter3.tex');
  const preview = path.join(root, 'build/marginalia/chapters/chapter3.tex');
  const body = '% !TEX root = ../thesis.tex\n% Maintained in LaTeX.\nLocal text\n';
  fs.writeFileSync(local, body);
  const main = path.join(thesis, 'thesis.tex');
  fs.writeFileSync(main, '% \\include{chapters/chapter3}\n% \\include{chapters/abstract}\n');
  const args = ['--config', config];
  assert.equal(await runSync([...args, '--check']), 1);
  assert.equal(await runSync([...args, '--dry-run']), 0);
  assert.equal(fs.existsSync(preview), false);
  assert.equal(await runSync(args), 0);
  assert.equal(fs.readFileSync(local, 'utf8'), body);
  assert.match(fs.readFileSync(preview, 'utf8'), /Incoming text/);
  assert.match(fs.readFileSync(path.join(thesis, 'chapters/abstract.tex'), 'utf8'), /\\abstractheading\{Abstract\}\{Abstract\}/);
  assert.equal(fs.readFileSync(main, 'utf8'), '% \\include{chapters/chapter3}\n\\include{chapters/abstract}\n');
  assert.equal(await runSync([...args, '--check']), 0);
  fs.writeFileSync(local, 'Local text without marker');
  assert.equal(await runSync(args), 0);
  assert.match(fs.readFileSync(local, 'utf8'), /Incoming text/);
});
