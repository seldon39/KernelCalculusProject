# References used to design the program

The PDF files of this folder are kept **locally only** (`references/*.pdf` is in `.gitignore`): they are
works by other authors (arXiv preprints, books, a journal article), whose licence does not always allow
redistribution. The arXiv ones can be downloaded again from the links below; the books and Engliš's
article are not available freely.

File names: `Author[-Author]_Year_short_title.pdf` (ASCII); the three 2012 papers of Xu are `2012a`,
`2012b`, `2012c`, in the order of their arXiv numbers.

Page numbers of journals are given only when they were checked; the arXiv numbers were checked
(arXiv API, 5 October 2026).

## Method (layers 0–3 of the package)

| Reference | Local file | Used for |
|---|---|---|
| X. Ma, G. Marinescu, *Holomorphic Morse inequalities and Bergman kernels*, Progress in Mathematics 254, Birkhäuser, 2007 (the « book ») | `Ma-Marinescu_2007_Holomorphic_Morse_inequalities_Bergman_kernels.pdf` (with bookmarks) | the whole method: rescaled operator and the $`\mathcal O_r`$ (§4.1, Theorems 4.1.7, 4.1.18, 4.1.21, 4.1.24), formal kernel calculus, spectral gap (Theorem 1.5.5), Toeplitz operators (§7.1–7.2, (7.2.15)–(7.2.16)), symplectic case (Chapter 8); wiki pages *Mathematics*, *Toeplitz*, *Bundle E* |
| X. Ma, G. Marinescu, *Berezin–Toeplitz quantization on Kähler manifolds*, J. reine angew. Math. 662 (2012), arXiv:1009.4405 | `Ma-Marinescu_2012_Berezin-Toeplitz_quantization_Kahler.pdf` | formulas (0.8) $`b_2`$, (0.13)–(0.14) $`b_{1,f}`$, $`b_{2,f}`$, (0.20)–(0.21) $`C_1`$, $`C_2`$ (Theorems 0.1 and 0.3); conventions of §3 (pairing (3.5)–(3.6)); `tests_toeplitz.py` part C, `tests_dimension_n.py` part B, `evaluation.py` |
| Z. Lu, *On the lower order terms of the asymptotic expansion of Tian–Yau–Zelditch*, Amer. J. Math. 122 (2000), arXiv:math/9811126 | `Lu_2000_lower_order_terms_TYZ_expansion.pdf` | Bochner (Kähler normal) coordinates, $`b_1`$, $`b_2`$, $`b_3`$ and the normalization $`\rho`$, $`\Delta`$ of the wiki page *Universal formulas*; `tests_lu.py`; style `"Lu"` of `dimension_n` |

## General formulas in any dimension (`kernelcalculus/dimension_n.py`, experimental)

| Reference | Local file | Used for |
|---|---|---|
| H. Xu, *A closed formula for the asymptotic expansion of the Bergman kernel*, Comm. Math. Phys. 314 (2012), arXiv:1103.3060 | `Xu_2012a_closed_formula_Bergman_kernel.pdf` | $`b_k=\sum_G z(G)\,G`$ over strongly connected graphs, $`z(G)=-\det(A-I)/\lvert\mathrm{Aut}\,G\rvert`$; Appendix A (Engliš's $`b_3`$ in the basis $`\sigma_1,\dots,\sigma_{15}`$) |
| H. Xu, *An explicit formula for the Berezin star product*, Lett. Math. Phys. 101 (2012), arXiv:1103.4175 | `Xu_2012b_Berezin_star_product.pdf` | Berezin transform $`Q_jf`$ over pointed graphs, hence $`b_{k,f}=\sum_jb_{k-j}Q_jf`$ (Example 4.1: $`Q_2f`$) |
| H. Xu, *On a formula of Gammelgaard for Berezin–Toeplitz quantization*, arXiv:1204.2259 | `Xu_2012c_Gammelgaard_formula_Berezin-Toeplitz.pdf` | $`C_k(f,g)=\sum_{\Gamma\in\mathcal G_{BT}(k)}(-1)^{\lvert E\rvert}/\lvert\mathrm{Aut}\,\Gamma\rvert\,D_\Gamma(f,g)`$ (Theorem 1.1) |
| N. L. Gammelgaard, *A universal formula for deformation quantization on Kähler manifolds*, Adv. Math. (2014), arXiv:1005.2094 | `Gammelgaard_2014_universal_formula_deformation_quantization.pdf` | original form of the graph formula for the star product (used through Xu's version above) |
| M. Engliš, *The asymptotics of a Laplace integral on a Kähler manifold*, J. reine angew. Math. 528 (2000) | `Englis_2000_Laplace_integral_Kahler_manifold.pdf` (not on arXiv) | $`b_3`$ in curvature, reference of `tests_dimension_n.py` part C (through Xu, Appendix A) |

## Examples

| Reference | Local file | Used for |
|---|---|---|
| T. Barron, *Toeplitz Operators on Kähler Manifolds*, SpringerBriefs in Mathematics, Springer, 2018 | `Barron_2018_Toeplitz_operators_Kahler_manifolds.pdf` | examples of chapters 3 (sphere) and 4 (torus), Poisson bracket convention (Theorem 2.5(iii)); page [Barron examples](../docs/Barron-examples.md), `tests_barron.py`, `exemples/barron.py` |
