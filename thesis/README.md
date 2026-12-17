# Thesis manuscript

[thesis.tex](thesis.tex) includes the abstracts in English and Russian, six chapters, an IEEE reference list and a reproduction appendix. The files in this directory are sufficient to build the manuscript with pdfLaTeX and Biber, including on Overleaf. The experiment inputs are unnecessary for typesetting.

## Build from the repository root

```sh
bash scripts/build-thesis.sh
```

The output is `build/latex/thesis.pdf`. Page numbers, cross-references, the contents and the lists of tables and figures update automatically.

The [figure script](../scripts/plot_thesis_results.py) regenerates the data plots from the committed [fixed-lag estimates](../reports/experiments/hybrid-staleness/results.json) and [final policy results](../reports/experiments/final-user-holdout/). To regenerate them after a change to the underlying aggregates, use the Python environment from `requirements-replay.txt` and run `.venv/bin/python scripts/plot_thesis_results.py` before rebuilding the manuscript.

## Title page

The default [cover](title-draft.tex) identifies the document as a review draft. Before submission, fill in the university's [official bachelor's title form](https://tfs.university.innopolis.ru/tfs/Edu/_git/doe-docs?path=%2Fthesis_title_template&version=GBmaster&_a=contents) with the approved titles, names and year. Export it to `thesis/title.pdf`. When this file exists the build uses it automatically. The original template instructions are preserved in [title-instructions.pdf](title-instructions.pdf).

## Marginalia

The current manuscript is maintained in LaTeX. The introduction and literature review started from Marginalia revision 11. They now describe the completed experiments. The local database is optional for building the PDF.

With access to the notebook, run these commands from the repository root.

```sh
node scripts/sync_marginalia.mjs --dry-run
node scripts/sync_marginalia.mjs
bash scripts/build-thesis.sh
```

The [mapping](../configs/thesis/marginalia-sync.json) selects active notes of kind `draft`. Chapters marked `% Maintained in LaTeX.` keep their local contents. The exporter writes the incoming versions to `build/marginalia/chapters/` for comparison. Removing the marker from an individual chapter restores direct import for that chapter on the next sync. Unmarked chapters and newly cited bibliography keys follow the normal import rules.

`--check` compares the notebook export with the corresponding destination without writing files. `bash scripts/build-thesis.sh --sync` combines export and typesetting. The separate `node scripts/sync_marginalia.mjs --push-refs` command updates existing references in the notebook from [ref.bib](ref.bib).
