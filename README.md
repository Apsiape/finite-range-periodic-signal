# A finite-range interacting particle system sustains a periodic signal under uniform resets

*A finite alphabet and autonomous Poisson updates in three dimensions*

Seth Douglas and Nidhal Mghirbi. Preprint, version 1.0.0, 23 December 2026. [Archive DOI](https://doi.org/10.5281/zenodo.25581656) (all versions); version 1.0.0: [10.5281/zenodo.25581657](https://doi.org/10.5281/zenodo.25581657). The archive holds exactly the files in `paper/`.

## Abstract

Can an interacting particle system with finitely many states per site sustain a periodic signal when nearby sites update asynchronously and each site resets independently? We construct such a system on the three-dimensional cubic lattice. A fixed rule of radius one gives a translation-invariant periodic orbit for every sufficiently small positive reset rate. A separate Poisson process at each site replaces its whole state uniformly at random. The mean of a fixed one-site observable of modulus at most one traces a circle of radius at least one quarter. The angular speed is common to all these rates. The prepared law and the signal amplitude may depend on the rate. We build the table for the uniform reset law and prove no result about other perturbations or attraction. This gives, in three dimensions, a finite-range example for the existence question of Jahnel and Köppl (arXiv:2402.12300, §5.0.3). Exact angular quadrature requires a very large alphabet in our construction. For a separate planar rule, one deterministic start works for every sufficiently small positive reset rate. The probability of a one at the origin alternates between high and low values on increasingly long intervals.

## Archive contents

- `paper/` contains the manuscript PDF (`main.pdf`), the LaTeX sources (`main.tex` and the section files it includes), the plain-text abstract (`abstract.txt`) and the arXiv build file (`00README.json`).
- `paper/anc/` contains the finite replay programs (Python standard library; NumPy for three floating-point checks). Appendix B of the paper and `paper/anc/README.md` list what each checks and the expected results.
- The root contains citation metadata, licensing information and `SHA256SUMS`, the SHA-256 digest of every distributed file except the checksum list itself. Verify it from the root with `sha256sum -c SHA256SUMS`.

## Build and checks

Run pdfLaTeX four times on `paper/main.tex` (the figures use TikZ; the bibliography is in the source):

```sh
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex   # four times
```

Replays, from `paper/anc` (one command at a time, as `paper/anc/README.md` lists):

```sh
python -I -B flux.py   # and the other commands in paper/anc/README.md
```

## Note on AI assistance

The language models Claude Opus 5.5 and GPT-6.3 Astra assisted with this work; the authors take responsibility for every claim (see "How this work was done" in the paper).

## Citation and license

Douglas, Seth, and Nidhal Mghirbi (2026). *A finite-range interacting particle system sustains a periodic signal under uniform resets*. Version 1.0.0. Zenodo. https://doi.org/10.5281/zenodo.25581657. [Citation metadata](CITATION.cff)

Paper and documentation are licensed under CC BY 4.0; the replay programs under MIT. [Licensing details](RIGHTS.md)
