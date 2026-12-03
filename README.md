# Constructing Robot Movement from the Body Specification

Private repository for the LaTeX source of the report and the files it references.

The manuscript here is the 3 December 2026 revision that shortens the abstract catalogue, drops the Organisation subsection, and removes the “proof of concept” closer.

This repository is private. The link in the manuscript does not make these files public.

## Layout

- `manuscript/` — LaTeX source, bibliography, and the two figures included in the manuscript. `EQUATION_SOURCES.md` and `CLAIM_LOCK.md` are the equation and claim maps that accompany the manuscript.
- `referenced/` — files named by Appendix C and by `EQUATION_SOURCES.md`. Paths under `referenced/` match the paths written in Appendix C, which are relative to the project's source tree.

## Build

From `manuscript/`:

```
latexmk -pdf main.tex
```

Nothing here is a TechRxiv submission.
