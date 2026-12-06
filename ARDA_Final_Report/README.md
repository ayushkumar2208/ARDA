# ARDA Final Major Project Report (Overleaf LaTeX Project)

This folder contains the complete, modular LaTeX source for the B.Tech Major Project Report:
**Autonomous Research & Development Agent (ARDA): A Generalized Framework for Evidence-Driven Autonomous Research Orchestration**.

## How to Compile on Overleaf

1. Zip the entire `ARDA_Final_Report/` folder (or upload all files preserving the directory structure).
2. In Overleaf, create a new project (**Upload Project**) and select the zip file.
3. Set **Compiler** to `pdfLaTeX` (Menu -> Settings -> Compiler -> `pdfLaTeX`).
4. Set **Main document** to `main.tex`.
5. Click **Recompile**. Overleaf will automatically run `pdflatex` + `bibtex` for `references.bib`.

## Replacing Placeholders

Before final submission, update the following placeholders:
- `frontmatter/title_page.tex`, `certificate.tex`, `declaration.tex`, `acknowledgement.tex`:
  - `<SAP ID>`, `<Team Member 2 (if applicable)>`, `<Faculty Mentor Name>`, `<Designation>`, `<HOD Name>`, `<University / School Name>`, `<Submission Date>`, `<City>`.
- `figures/frontend/` and `figures/results/`:
  - Optional UI and PDF screenshots are wrapped in `\IfFileExists{...}` via `\ardafigure` in `main.tex`, so the project compiles cleanly even without images.
  - To include real screenshots, place PNG/JPG files at the exact paths referenced in `chapters/07_results_testing.tex`:
    - `figures/frontend/start_screen.png`
    - `figures/frontend/deep_research_progress.png`
    - `figures/frontend/papers_tab.png`
    - `figures/frontend/report_tab.png`
    - `figures/results/tumor_pdf_preview.png`

## Diagrams

All architecture, workflow, retrieval, RAG, state, use-case, and sequence diagrams in `chapters/04_system_architecture.tex` are drawn natively in **TikZ**, requiring no external image conversion before compiling in Overleaf.
