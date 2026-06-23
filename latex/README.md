# LaTeX write-up

A research-article-style summary of the *Markov Models with an Auxiliary Context
Cache* project, accessible to an upper-level undergraduate in math/CS.

## Files

- `markov_cache.tex` — the article (self-contained; standard packages only).
- `figures/` — figures copied from `../results/` (`stage1_results.png`,
  `stage2_ppm.png`, `stage2_tuning.png`).

## Building

No TeX toolchain is bundled. Build with any standard install:

```bash
pdflatex markov_cache.tex
pdflatex markov_cache.tex   # second pass resolves \ref / \label cross-references
```

or `latexmk -pdf markov_cache.tex`, or upload the `latex/` folder to Overleaf.

All numbers and figures are reproduced from the project code (`demo_*.py`); see the
repository `docs/` for the long-form write-ups this article condenses.
