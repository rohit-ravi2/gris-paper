# Constructing Robot Movement from the Body Specification

Repository for the IEEE-format LaTeX source of the report, the files it references, and the implementation.

The manuscript is the 3 December 2026 IEEE revision. It has no draft line on the title page. The two-column IEEE journal layout made displayed equations and wide figures collide across the columns, so this version uses the one-column IEEE journal style.

## Layout

- `manuscript/` — IEEE LaTeX source, bibliography, and the two figures included in the manuscript. `EQUATION_SOURCES.md` and `CLAIM_LOCK.md` are the equation and claim maps that accompany the manuscript.
- `referenced/` — files named by the manuscript and by `EQUATION_SOURCES.md`.
- `code/` — the implementation: source, body specifications, models, tests, tools, and examples, copied from the project source tree.

## Build

From `manuscript/`:

```
latexmk -pdf main.tex
```

Nothing here is a TechRxiv submission.
