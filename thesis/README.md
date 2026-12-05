# FAQ
This is a full *LaTeX* template for your thesis work. It can be imported to Overleaf or used offline.
First, please, replace the stub title with the real one.

## How to replace the title page with the real one
1. Open `docx` [thesis title template](https://tfs.university.innopolis.ru/tfs/Edu/_git/doe-docs?path=%2Fthesis_title_template&version=GBmaster&_a=contents) and choose appropriate track or specialty (BS - Bachelor, MS - Master).
2. Enter the **thesis title, supervisor's and your name** in appropriate places in both English and Russian languages.
3. Convert the file to `title.pdf` and replace it with the existing one in the root folder.

## Syncing from Marginalia and Building
- Pull latest `draft` chapters and any new references from Marginalia into `thesis/`:
  ```bash
  node scripts/sync_marginalia.mjs
  ```
- Sync and compile `build/latex/thesis.pdf` in one step:
  ```bash
  bash scripts/build-thesis.sh --sync
  ```
- Push cleaned entries from `thesis/ref.bib` back into Marginalia's reference library:
  ```bash
  node scripts/sync_marginalia.mjs --push-refs
  ```
- Mapping rules live in `configs/thesis/marginalia-sync.json`. Only non-deleted notes with `kind = draft` are exported; once a new chapter (e.g., `Methodology`) is drafted in Marginalia, its `\include{chapters/...}` line in `thesis/thesis.tex` is enabled automatically.