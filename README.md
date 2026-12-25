# Direct comparisons between a truncated two-thirds quasinorm and an inverse interpolation functional

Zenodo: [doi:10.5281/zenodo.24722305](https://doi.org/10.5281/zenodo.24722305) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
We prove direct two-sided analytic comparisons between the largest-coordinate-deleted, tail-truncated $\ell_{2/3}$ quasinorm $\Phi_{\mathrm{VV}}(q, \delta)$ and the inverse Peetre $K$-functional $\Phi_{\mathrm{BCG}}(q, \eta) = \kappa_q^{-1}(1 - 2\eta)$ for $(\ell_1, \ell_2)$ on finite and countable probability sequences, without invoking statistical testing bounds:
- Lower bound ($0 < 2\eta < \delta < 1$): $\Phi_{\mathrm{VV}}(q, \delta) \le \Phi_{\mathrm{BCG}}(q, \eta) / (1 - 2\eta / \delta)$.
- Upper bound ($0 < \delta < 2\eta < 1$): $\Phi_{\mathrm{BCG}}(q, \eta) \le \sqrt{1 + (\Phi_{\mathrm{VV}}(q, \delta) / [4(2\eta - \tau_q(\delta))])^2}$, with sharp constant $1/4$ attained at $(3/4, (1/16)^{\times 4})$.
- Explicit obstruction families showing both parameter separation ($\delta \ne \eta$) and linear $1/\eta$ scaling are unavoidable.

## Contents
- `main.tex`, `main.pdf` — manuscript source and compiled PDF
- `figures/` — three vector PDF figures
- `explore.py` — 2,232 exact partition certificates, 90 optimizer cross-checks, 51,136 comparison checks, and infinite geometric checks
- `audit.py` — zero-tolerance exact rational squared checks on 251 normalized integer-cube vectors
- `LICENSE`, `SHA256SUMS`

## Reproducing checks
```bash
python explore.py
python audit.py
pdflatex main.tex && pdflatex main.tex
```
