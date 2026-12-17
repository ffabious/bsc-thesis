#!/usr/bin/env node
/**
 * Sync thesis drafts and references between Marginalia's SQLite database
 * and the LaTeX sources in thesis/.
 *
 * Usage:
 *   node scripts/sync_marginalia.mjs [--config configs/thesis/marginalia-sync.json]
 *                                    [--db /opt/marginalia/data/marginalia.db]
 *                                    [--owner ffabious]
 *                                    [--check]
 *                                    [--dry-run]
 *                                    [--push-refs]
 */

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { DatabaseSync } from 'node:sqlite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');

const KEY_PATTERN = '[a-zA-Z0-9_:.+/-]+';

export function slugify(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '') || 'section';
}

export function escapeLatex(text) {
  return String(text ?? '')
    .replace(/\\/g, '\\textbackslash{}')
    .replace(/([{}#$%&_^~])/g, (ch) => ({
      '{': '\\{',
      '}': '\\}',
      '#': '\\#',
      '$': '\\$',
      '%': '\\%',
      '&': '\\&',
      '_': '\\_',
      '^': '\\textasciicircum{}',
      '~': '\\textasciitilde{}',
    }[ch]))
    .replace(/—/g, '---')
    .replace(/–/g, '--');
}

function parseCitationGroup(inner) {
  const items = [];
  for (const rawPart of inner.split(';')) {
    const m = new RegExp(`^\\s*(.*?)@(${KEY_PATTERN})(?:\\s*,\\s*(.*?))?\\s*$`).exec(rawPart);
    if (!m) return null;
    const prefix = m[1].trim();
    const key = m[2];
    const locator = (m[3] || '').trim();
    items.push({ key, prefix, locator });
  }
  return items.length ? items : null;
}

function renderCitationGroup(items) {
  const simple = items.every((i) => !i.prefix && !i.locator);
  if (simple) {
    return `\\cite{${items.map((i) => i.key).join(',')}}`;
  }
  return items
    .map((i) => {
      if (i.prefix && i.locator) return `\\cite[${escapeLatex(i.prefix)}][${escapeLatex(i.locator)}]{${i.key}}`;
      if (i.locator) return `\\cite[${escapeLatex(i.locator)}]{${i.key}}`;
      if (i.prefix) return `\\cite[${escapeLatex(i.prefix)}][]{${i.key}}`;
      return `\\cite{${i.key}}`;
    })
    .join(', ');
}

function convertInline(text, citedKeys) {
  const placeholders = [];
  const hold = (latex) => {
    const token = `@@LATEXPH${placeholders.length}@@`;
    placeholders.push(latex);
    return token;
  };

  let s = String(text ?? '');

  // Strip inline Obsidian comments %% ... %%
  s = s.replace(/%%[\s\S]*?%%/g, '');

  // Protect inline code `...`
  s = s.replace(/`([^`\n]+)`/g, (_, code) => hold(`\\texttt{${escapeLatex(code)}}`));

  // Protect inline math $...$ (non-greedy, not preceded by backslash)
  s = s.replace(/(?<!\\)\$([^$\n]+?)(?<!\\)\$/g, (_, math) => hold(`$${math}$`));

  // Internal cross-references: [Section 2.6.2](#sec:foo), [Table I](#tab:bar), [Fig. 1](#fig:baz)
  s = s.replace(/\[([^\]]+)\]\(#((?:sec|tab|fig|chap|eq):[a-zA-Z0-9_:-]+)\)/g, (_, labelText, target) => {
    const trimmed = labelText.trim();
    const prefixMatch = /^(Section|Sections|Table|Tables|Fig\.|Figure|Chapter|Equation)\b/i.exec(trimmed);
    if (prefixMatch) {
      return hold(`${prefixMatch[1]}~\\ref{${target}}`);
    }
    return hold(`\\ref{${target}}`);
  });

  // Standard markdown links [text](https://...)
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, (_, labelText, url) =>
    hold(`\\href{${url}}{${escapeLatex(labelText)}}`)
  );

  // Pandoc/Marginalia citations [@key], [@a; @b], [see @a, p. 12]
  s = s.replace(/\[([^\[\]\n]*@[a-zA-Z0-9_:.+/-]+[^\[\]\n]*)\]/g, (full, inner) => {
    const items = parseCitationGroup(inner);
    if (!items) return full;
    for (const item of items) citedKeys.add(item.key);
    return hold(renderCitationGroup(items));
  });

  // Protect **bold** and *italic* recursively on already-tokenized text
  s = s.replace(/\*\*([^*]+?)\*\*/g, (_, inner) => hold(`\\textbf{${escapeLatex(inner)}}`));
  s = s.replace(/(?<!\*)\*([^*\n]+?)\*(?!\*)/g, (_, inner) => hold(`\\emph{${escapeLatex(inner)}}`));

  // Escape remaining plain text
  s = escapeLatex(s);

  // Restore placeholders (handle nested placeholders if any)
  let prev;
  do {
    prev = s;
    s = s.replace(/@@LATEXPH(\d+)@@/g, (_, idx) => placeholders[Number(idx)]);
  } while (s !== prev);

  return s;
}

function parseTableMeta(commentLine) {
  const m = /^%%\s*table\s*:\s*(.*?)\s*%%$/.exec(commentLine.trim());
  if (!m) return null;
  const meta = {};
  for (const part of m[1].split(';')) {
    const eq = part.indexOf('=');
    if (eq < 0) continue;
    const k = part.slice(0, eq).trim().toLowerCase();
    const v = part.slice(eq + 1).trim();
    if (k && v) meta[k] = v;
  }
  return meta;
}

function splitTableRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith('|')) trimmed = trimmed.slice(1);
  if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1);
  return trimmed.split('|').map((c) => c.trim());
}

function isTableSeparator(line) {
  const cells = splitTableRow(line);
  return cells.length >= 2 && cells.every((c) => /^:?-{3,}:?$/.test(c));
}

function normalizeColSpec(rawCols) {
  if (!rawCols) return null;
  // Support clean comma-separated shorthand like "3.0cm,X,X,X,X" or "l,X,X"
  if (rawCols.includes(',')) {
    return rawCols
      .split(',')
      .map((part) => {
        const c = part.trim();
        if (c === 'X') return '>{\\raggedright\\arraybackslash}X';
        if (/^\d+(?:\.\d+)?(?:cm|mm|in|pt|em)$/.test(c)) return `>{\\raggedright\\arraybackslash}p{${c}}`;
        return c;
      })
      .join('');
  }
  return rawCols;
}

function renderLatexTable(headerCells, bodyRows, meta, citedKeys, tableIndex) {
  const ncols = headerCells.length;
  let colSpec = normalizeColSpec(meta?.cols);
  if (!colSpec) {
    // Use narrow `l` for first column when rendered cells are short (count [@key] citations as ~5 chars like "[12]")
    const approxLen = (s) => String(s || '').replace(/\[@[^\]]+\]/g, '[12]').trim().length;
    const firstColShort = bodyRows.every((r) => approxLen(r[0]) <= 18);
    const xCol = '>{\\raggedright\\arraybackslash}X';
    if (ncols === 1) colSpec = xCol;
    else if (firstColShort) colSpec = 'l' + xCol.repeat(ncols - 1);
    else colSpec = xCol.repeat(ncols);
  }

  const caption = meta?.caption ? convertInline(meta.caption, citedKeys) : null;
  const label = meta?.label || (meta?.caption ? `tab:${slugify(meta.caption)}` : `tab:table-${tableIndex}`);

  const lines = ['\\begin{table}[htbp]', '\\centering'];
  if (caption) {
    lines.push(`\\caption{${caption}}`);
  }
  lines.push(`\\label{${label}}`);
  lines.push('\\footnotesize');
  lines.push('\\renewcommand{\\arraystretch}{1.2}');
  lines.push(`\\begin{tabularx}{\\textwidth}{${colSpec}}`);
  lines.push('\\toprule');
  lines.push(headerCells.map((c) => `\\textbf{${convertInline(c, citedKeys)}}`).join(' & ') + ' \\\\');
  lines.push('\\midrule');
  for (const row of bodyRows) {
    const padded = Array.from({ length: ncols }, (_, idx) => convertInline(row[idx] ?? '', citedKeys));
    lines.push(padded.join(' & ') + ' \\\\');
  }
  lines.push('\\bottomrule');
  lines.push('\\end{tabularx}');
  lines.push('\\end{table}');
  return lines.join('\n');
}

export function markdownToLatex(markdown, { citedKeys = new Set(), headingOffset = 0 } = {}) {
  const rawLines = String(markdown ?? '').replace(/\r\n/g, '\n').split('\n');
  const blocks = [];
  let i = 0;
  let pendingTableMeta = null;
  let tableCount = 0;
  const headingCmds = ['section', 'subsection', 'subsubsection', 'paragraph'];

  while (i < rawLines.length) {
    const line = rawLines[i];
    const trimmed = line.trim();

    // Blank line
    if (!trimmed) {
      i += 1;
      continue;
    }

    // Standalone Obsidian comment block %% ... %%
    if (trimmed.startsWith('%%')) {
      const tableMeta = parseTableMeta(trimmed);
      if (tableMeta) {
        pendingTableMeta = tableMeta;
        i += 1;
        continue;
      }
      if (trimmed.endsWith('%%') && trimmed.length > 2) {
        i += 1;
        continue;
      }
      // Multi-line comment block
      i += 1;
      while (i < rawLines.length && !rawLines[i].includes('%%')) i += 1;
      i += 1;
      continue;
    }

    // Display math block $$ ... $$
    if (trimmed.startsWith('$$')) {
      const mathLines = [];
      if (trimmed.length > 2 && trimmed.endsWith('$$')) {
        mathLines.push(trimmed.slice(2, -2).trim());
        i += 1;
      } else {
        const firstRest = trimmed.slice(2).trim();
        if (firstRest) mathLines.push(firstRest);
        i += 1;
        while (i < rawLines.length && !rawLines[i].trim().endsWith('$$')) {
          mathLines.push(rawLines[i]);
          i += 1;
        }
        if (i < rawLines.length) {
          const last = rawLines[i].trim().slice(0, -2).trim();
          if (last) mathLines.push(last);
          i += 1;
        }
      }
      blocks.push(`\\[\n${mathLines.join('\n')}\n\\]`);
      pendingTableMeta = null;
      continue;
    }

    // Fenced code block
    const fenceMatch = /^(`{3,}|~{3,})(.*)$/.exec(trimmed);
    if (fenceMatch) {
      const fence = fenceMatch[1];
      const codeLines = [];
      i += 1;
      while (i < rawLines.length && !rawLines[i].trim().startsWith(fence)) {
        codeLines.push(rawLines[i]);
        i += 1;
      }
      i += 1;
      blocks.push(`\\begin{verbatim}\n${codeLines.join('\n')}\n\\end{verbatim}`);
      pendingTableMeta = null;
      continue;
    }

    // Heading (#, ##, ###)
    const headingMatch = /^(#{1,4})\s+(.+?)\s*#*$/.exec(trimmed);
    if (headingMatch) {
      const level = Math.min(headingMatch[1].length - 1 + headingOffset, headingCmds.length - 1);
      const rawTitle = headingMatch[2].trim();
      const cmd = headingCmds[level];
      const label = `sec:${slugify(rawTitle)}`;
      blocks.push(`\\${cmd}{${convertInline(rawTitle, citedKeys)}}\n\\label{${label}}`);
      pendingTableMeta = null;
      i += 1;
      continue;
    }

    // GFM Markdown table
    if (trimmed.includes('|') && i + 1 < rawLines.length && isTableSeparator(rawLines[i + 1])) {
      const headerCells = splitTableRow(rawLines[i]);
      i += 2;
      const bodyRows = [];
      while (i < rawLines.length && rawLines[i].trim().includes('|') && rawLines[i].trim()) {
        bodyRows.push(splitTableRow(rawLines[i]));
        i += 1;
      }
      tableCount += 1;
      blocks.push(renderLatexTable(headerCells, bodyRows, pendingTableMeta, citedKeys, tableCount));
      pendingTableMeta = null;
      continue;
    }

    // Unordered list (- or *)
    if (/^[-*+]\s+/.test(trimmed)) {
      const items = [];
      while (i < rawLines.length) {
        const cur = rawLines[i].trim();
        const m = /^[-*+]\s+(.*)$/.exec(cur);
        if (m) {
          items.push(m[1]);
          i += 1;
        } else if (cur && /^\s+/.test(rawLines[i]) && !/^(\d+\.|[-*+])\s+/.test(cur)) {
          items[items.length - 1] += ' ' + cur;
          i += 1;
        } else {
          break;
        }
      }
      const body = items.map((item) => `  \\item ${convertInline(item, citedKeys)}`).join('\n');
      blocks.push(`\\begin{itemize}\n${body}\n\\end{itemize}`);
      pendingTableMeta = null;
      continue;
    }

    // Ordered list (1. )
    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < rawLines.length) {
        const cur = rawLines[i].trim();
        const m = /^\d+\.\s+(.*)$/.exec(cur);
        if (m) {
          items.push(m[1]);
          i += 1;
        } else if (cur && /^\s+/.test(rawLines[i]) && !/^(\d+\.|[-*+])\s+/.test(cur)) {
          items[items.length - 1] += ' ' + cur;
          i += 1;
        } else {
          break;
        }
      }
      const body = items.map((item) => `  \\item ${convertInline(item, citedKeys)}`).join('\n');
      blocks.push(`\\begin{enumerate}\n${body}\n\\end{enumerate}`);
      pendingTableMeta = null;
      continue;
    }

    // Blockquote
    if (trimmed.startsWith('>')) {
      const quoteLines = [];
      while (i < rawLines.length && rawLines[i].trim().startsWith('>')) {
        quoteLines.push(rawLines[i].trim().replace(/^>\s?/, ''));
        i += 1;
      }
      blocks.push(`\\begin{quote}\n${convertInline(quoteLines.join('\n'), citedKeys)}\n\\end{quote}`);
      pendingTableMeta = null;
      continue;
    }

    // Paragraph (collect contiguous lines until blank or block starter)
    const paraLines = [];
    while (i < rawLines.length) {
      const cur = rawLines[i].trim();
      if (
        !cur ||
        cur.startsWith('#') ||
        cur.startsWith('%%') ||
        cur.startsWith('$$') ||
        cur.startsWith('>') ||
        /^(`{3,}|~{3,})/.test(cur) ||
        /^[-*+]\s+/.test(cur) ||
        /^\d+\.\s+/.test(cur) ||
        (cur.includes('|') && i + 1 < rawLines.length && isTableSeparator(rawLines[i + 1]))
      ) {
        break;
      }
      paraLines.push(cur);
      i += 1;
    }
    if (paraLines.length) {
      blocks.push(convertInline(paraLines.join(' '), citedKeys));
      pendingTableMeta = null;
    }
  }

  return blocks.join('\n\n') + '\n';
}

function parseBibKeys(bibText) {
  const keys = new Set();
  for (const m of bibText.matchAll(/@\w+\{([^,\s]+),/g)) {
    keys.add(m[1]);
  }
  return keys;
}

function cslRefToBibtex(ref) {
  const key = ref.id || ref['citation-key'];
  const typeMap = {
    'paper-conference': 'inproceedings',
    'article-journal': 'article',
    book: 'book',
    chapter: 'incollection',
    thesis: 'phdthesis',
  };
  const etype = typeMap[ref.type] || 'misc';
  const fields = [];
  if (ref.title) fields.push(['title', `{${ref.title}}`]);
  if (Array.isArray(ref.author) && ref.author.length) {
    const authors = ref.author
      .map((a) => (a.literal ? `{${a.literal}}` : [a.given, a.family].filter(Boolean).join(' ')))
      .filter(Boolean)
      .join(' and ');
    if (authors) fields.push(['author', authors]);
  }
  if (ref['container-title']) {
    fields.push([etype === 'article' ? 'journal' : 'booktitle', ref['container-title']]);
  }
  if (ref.volume) fields.push(['volume', String(ref.volume)]);
  if (ref.issue) fields.push(['number', String(ref.issue)]);
  if (ref.page) fields.push(['pages', String(ref.page).replace(/(?<!-)-(?!-)/g, '--')]);
  const year = ref.issued?.['date-parts']?.[0]?.[0];
  if (year) fields.push(['year', String(year)]);
  if (ref.DOI && !String(ref.DOI).startsWith('10.48550/arXiv.')) fields.push(['doi', ref.DOI]);
  if (ref.URL && (!ref.DOI || String(ref.DOI).startsWith('10.48550/arXiv.'))) fields.push(['url', ref.URL]);

  const lines = [`@${etype}{${key},`];
  fields.forEach(([k, v], idx) => {
    lines.push(`  ${k} = {${v}}${idx < fields.length - 1 ? ',' : ''}`);
  });
  lines.push('}');
  return lines.join('\n');
}

function matchNotesForChapter(notes, spec) {
  const titleSet = new Set((spec.match_titles || []).map((s) => s.toLowerCase()));
  const chapSet = new Set((spec.match_chapters || []).map((s) => s.toLowerCase()));
  const activeDrafts = notes.filter((n) => !n.deleted && n.kind === 'draft' && (n.body || '').trim().length > 0);

  // Prefer exact title matches among drafts
  let matched = activeDrafts.filter((n) => titleSet.has((n.title || '').trim().toLowerCase()));
  if (!matched.length && chapSet.size) {
    matched = activeDrafts.filter((n) => chapSet.has((n.chapter || '').trim().toLowerCase()));
  }
  return matched.sort((a, b) => (a.order ?? 0) - (b.order ?? 0));
}

function renderChapterFile(spec, matchedNotes, meta, citedKeys) {
  const header = [
    '% !TEX root = ../thesis.tex',
    `% Synced from Marginalia (owner=${meta.owner}, revision=${meta.revision}, updated=${meta.updated})`,
    `% Source note(s): ${matchedNotes.map((n) => `${n.title} [${n.id}]`).join(', ')}`,
    '',
  ];

  const combinedBody = matchedNotes.map((n) => n.body.trim()).join('\n\n');
  const bodyTex = markdownToLatex(combinedBody, { citedKeys }).trim();

  if (spec.mode === 'abstract') {
    return `${header.join('\n')}\\chapter*{Abstract}\n\\markboth{Abstract}{Abstract}\n\\addcontentsline{toc}{chapter}{Abstract}\n\n${bodyTex}\n`;
  }
  if (spec.mode === 'appendix') {
    return `${header.join('\n')}\\appendix\n\n${bodyTex}\n`;
  }

  const chapterHeader = `\\chapter{${spec.chapter_title}}\n\\label{${spec.label}}\n\n`;
  return `${header.join('\n')}${chapterHeader}${bodyTex}\n`;
}

async function pushRefsToMarginalia(dbPath, owner, bibPath, { dryRun = false } = {}) {
  const marginaliaRoot = path.resolve(path.dirname(dbPath), '..');
  const featuresMod = await import(pathToFileURL(path.join(marginaliaRoot, 'src/features.js')).href);
  const notebookMod = await import(pathToFileURL(path.join(marginaliaRoot, 'src/notebook.js')).href);

  const bibText = fs.readFileSync(bibPath, 'utf8');
  const imported = featuresMod.importBibtex(bibText, []);
  const byKey = new Map(imported.references.map((r) => [r.id, r]));

  const db = new DatabaseSync(dbPath);
  try {
    const row = db.prepare('SELECT revision, updated, body FROM notebooks WHERE owner = ?').get(owner);
    if (!row) throw new Error(`Owner "${owner}" not found in ${dbPath}`);
    const data = JSON.parse(row.body);
    const existingKeys = new Set((data.references || []).map((r) => r.id));

    // Preserve the exact set of references currently in Marginalia (e.g. keep excluded entries excluded),
    // updating metadata in-place from thesis/ref.bib, and adding any cited keys if missing.
    let updatedCount = 0;
    const nextRefs = (data.references || []).map((ref) => {
      const replacement = byKey.get(ref.id);
      if (replacement) {
        updatedCount += 1;
        return replacement;
      }
      return ref;
    });

    data.references = nextRefs;
    const normalized = notebookMod.normalizeNotebook(data);
    if (dryRun) {
      console.log(`[dry-run] Would update ${updatedCount}/${existingKeys.size} references in Marginalia (rev ${row.revision} -> ${row.revision + 1})`);
      return;
    }
    const nextRev = row.revision + 1;
    const now = new Date().toISOString();
    const saveId = crypto.randomUUID();
    const bodyStr = JSON.stringify(normalized);
    db.exec('BEGIN IMMEDIATE');
    try {
      const res = db
        .prepare('UPDATE notebooks SET body = ?, revision = ?, updated = ?, save_id = ? WHERE owner = ? AND revision = ?')
        .run(bodyStr, nextRev, now, saveId, owner, row.revision);
      if (!res.changes) throw new Error('Concurrent modification while updating Marginalia');
      db.prepare('INSERT INTO notebook_versions(owner, id, body, revision, created) VALUES (?, ?, ?, ?, ?)')
        .run(owner, saveId, bodyStr, nextRev, now);
      db.prepare('DELETE FROM notebook_versions WHERE owner = ? AND id NOT IN (SELECT id FROM notebook_versions WHERE owner = ? ORDER BY revision DESC LIMIT 30)')
        .run(owner, owner);
      db.exec('COMMIT');
    } catch (err) {
      db.exec('ROLLBACK');
      throw err;
    }
    console.log(`Pushed ${updatedCount} cleaned references to Marginalia (owner=${owner}, rev=${nextRev})`);
  } finally {
    db.close();
  }
}

export async function runSync(argv = process.argv.slice(2)) {
  const args = {
    config: path.join(REPO_ROOT, 'configs/thesis/marginalia-sync.json'),
    db: null,
    owner: null,
    check: false,
    dryRun: false,
    pushRefs: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--config') args.config = path.resolve(argv[++i]);
    else if (a === '--db') args.db = path.resolve(argv[++i]);
    else if (a === '--owner') args.owner = argv[++i];
    else if (a === '--check') args.check = true;
    else if (a === '--dry-run') args.dryRun = true;
    else if (a === '--push-refs') args.pushRefs = true;
    else throw new Error(`Unknown option: ${a}`);
  }

  const config = JSON.parse(fs.readFileSync(args.config, 'utf8'));
  const dbPath = args.db || config.db_path;
  const owner = args.owner || config.owner;
  const thesisDir = path.resolve(REPO_ROOT, config.thesis_dir || 'thesis');
  const bibPath = path.resolve(REPO_ROOT, config.bib_file || 'thesis/ref.bib');

  if (!fs.existsSync(dbPath)) {
    throw new Error(`Marginalia database not found: ${dbPath}`);
  }

  if (args.pushRefs) {
    await pushRefsToMarginalia(dbPath, owner, bibPath, { dryRun: args.dryRun });
    return 0;
  }

  const db = new DatabaseSync(dbPath, { readOnly: true });
  let row;
  try {
    row = db.prepare('SELECT owner, revision, updated, body FROM notebooks WHERE owner = ?').get(owner);
  } finally {
    db.close();
  }
  if (!row) throw new Error(`Marginalia owner "${owner}" not found in ${dbPath}`);

  const notebook = JSON.parse(row.body);
  const meta = { owner: row.owner, revision: row.revision, updated: row.updated };
  const citedKeys = new Set();
  const changedFiles = [];
  const syncedChapters = [];

  for (const spec of config.chapters) {
    const matched = matchNotesForChapter(notebook.notes || [], spec);
    if (!matched.length) continue;

    const chapter = path.join(thesisDir, spec.output);
    // Keep an incoming copy for comparison when the manuscript has moved
    // ahead of the notebook. Removing the marker restores normal import.
    const local = fs.existsSync(chapter) && /^% Maintained in LaTeX\.$/m.test(fs.readFileSync(chapter, 'utf8'));
    const outPath = local ? path.resolve(thesisDir, '../build/marginalia', spec.output) : chapter;
    const rendered = renderChapterFile(spec, matched, meta, citedKeys);
    const prev = fs.existsSync(outPath) ? fs.readFileSync(outPath, 'utf8') : null;
    const changed = prev !== rendered;
    const output = local ? `${path.relative(REPO_ROOT, outPath)} (local chapter preserved)` : spec.output;
    syncedChapters.push({ output, notes: matched.map((n) => n.title), changed });

    if (changed) {
      changedFiles.push(outPath);
      if (!args.check && !args.dryRun) {
        fs.mkdirSync(path.dirname(outPath), { recursive: true });
        fs.writeFileSync(outPath, rendered, 'utf8');
      }
    }

    if (local) continue;

    // Ensure synced chapter is active in thesis.tex (uncomment `% \include{chapters/...}` if commented)
    const thesisTexPath = path.join(thesisDir, 'thesis.tex');
    const includeKey = spec.output.replace(/\.tex$/, '');
    if (fs.existsSync(thesisTexPath)) {
      const texSrc = fs.readFileSync(thesisTexPath, 'utf8');
      const commentedRe = new RegExp(`^%\\s*(\\\\include\\{${includeKey.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\})`, 'm');
      if (commentedRe.test(texSrc)) {
        const nextTex = texSrc.replace(commentedRe, '$1');
        changedFiles.push(thesisTexPath);
        if (!args.check && !args.dryRun) {
          fs.writeFileSync(thesisTexPath, nextTex, 'utf8');
        }
      }
    }
  }

  // Sync any newly added Marginalia references into thesis/ref.bib without clobbering existing entries
  let bibText = fs.existsSync(bibPath) ? fs.readFileSync(bibPath, 'utf8') : '';
  const bibKeys = parseBibKeys(bibText);
  const margRefsById = new Map((notebook.references || []).map((r) => [r.id, r]));
  const missingInBib = [...citedKeys].filter((k) => !bibKeys.has(k));
  const addedFromMarg = [];
  const stillMissing = [];

  for (const k of missingInBib) {
    const ref = margRefsById.get(k);
    if (ref) {
      addedFromMarg.push(cslRefToBibtex(ref));
      bibKeys.add(k);
    } else {
      stillMissing.push(k);
    }
  }

  if (addedFromMarg.length) {
    const nextBib = `${bibText.trimEnd()}\n\n% Added automatically from Marginalia\n${addedFromMarg.join('\n\n')}\n`;
    changedFiles.push(bibPath);
    if (!args.check && !args.dryRun) {
      fs.writeFileSync(bibPath, nextBib, 'utf8');
    }
  }

  console.log(`Marginalia sync (owner=${meta.owner}, rev=${meta.revision}, style=${notebook.preferences?.citationStyle})`);
  for (const ch of syncedChapters) {
    console.log(`  ${ch.changed ? 'UPDATED' : 'UNCHANGED'} ${ch.output} <- ${ch.notes.join(' + ')}`);
  }
  console.log(`  Citations found: ${citedKeys.size} unique keys`);
  if (addedFromMarg.length) console.log(`  Appended ${addedFromMarg.length} new BibTeX entries to ${path.relative(REPO_ROOT, bibPath)}`);
  if (stillMissing.length) {
    console.error(`  ERROR: Missing BibTeX keys: ${stillMissing.join(', ')}`);
    return 2;
  }
  if (args.check && changedFiles.length) {
    console.log(`  Drift detected in ${changedFiles.length} file(s). Run without --check to update.`);
    return 1;
  }
  return 0;
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  runSync()
    .then((code) => process.exit(code))
    .catch((err) => {
      console.error(err.message || err);
      process.exit(1);
    });
}
