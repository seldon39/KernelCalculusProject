"""
Tests of the EXPERIMENTAL module dimension_n.py (general formulas in any dimension n).
Run:  python tests/tests_dimension_n.py            (~20 s)
      python tests/tests_dimension_n.py --complet  (k = 3 in H, and the timings of b_5, b_{4,f},
                                                    b_{5,f}, C_5, b_6: ~15 min)

A. Graph counts against the tables of H. Xu (CMP 2012, Appendix B; LMP 2012, Table 1;
   arXiv:1204.2259, Table 1 for the Toeplitz product).
B. Known formulas: b_1, b_2 of Ma–Marinescu (arXiv:1009.4405, (0.8)) and of Lu; b_{1,f}
   (wiki, Toeplitz, (T.5)); the Toeplitz terms of b_{2,f} ([MM12, (0.14)], E trivial); C_1, C_2.
C. b_3 against the independent formula of Engliš (in the basis σ_1 … σ_15 of Xu, Appendix A):
   both sides are expanded in graphs, which tests the covariant derivatives of the curvature.
D. Q_2 f = ½ Δ²f − ½ Ric_{ij̄} f_{;jī} (Xu, LMP 2012, Example 4.1; Lu's normalization).
E. Comparison with the Ma–Marinescu computation of the rest of the package (independent of
   Xu's formulas): the graph sums are evaluated on generic potentials in K-coordinates,
   n = 1 with symbolic coefficients (b_1 … b_4, b_{1,f} … b_{3,f}, C_1 … C_3) and n = 2 with
   random rational coefficients (b_1 … b_3, b_{1,f}, b_{2,f}, C_1, C_2).
F. The covariant derivatives R_{ij̄kl̄;m…n̄…} and f_{;m…n̄…} at the centre (the building blocks of
   the curvature invariants), against a direct computation from a random potential (n = 2).
G. ℂPⁿ (Fubini–Study) for EVERY n: the curvature formulas of b_1 … b_5 give
   P_p(x,x) = (p+1)…(p+n), i.e. b_k = e_k(1, …, n) (tests the whole chain, conversion included).
H. The DISPLAYED formulas (LaTeX, notation of Ma–Marinescu) are read back and evaluated term by term
   on a random potential in arbitrary coordinates (n = 2), with the curvature of g^{TX} computed
   directly, and compared with the package: b_k, b_{k,f}, C_k(f,g) for k ≤ 2 (k ≤ 3 with --complet).
I. Computing times, from empty caches (b_4, b_{3,f}, C_4; with --complet also b_5, b_{4,f},
   b_{5,f}, C_5, b_6).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import random, time
from itertools import product
from math import factorial
import sympy as sp
from flint import fmpq
from kernelcalculus import dimension_n as D
from kernelcalculus.dimension_n import bergman_general, toeplitz_general
from kernelcalculus.noyau import Modele
from kernelcalculus import noyau as nx
from kernelcalculus.geometrie import operateurs_kahler
from kernelcalculus.recurrence import calculer_tous_J
from kernelcalculus.toeplitz import Q_toeplitz, parties_en_t, jets_produit
from kernelcalculus.fibre import avec_t
from kernelcalculus.formel import multi_indices
from kernelcalculus.invariants_dim1 import formel_vers_sympy

COMPLET = "--complet" in sys.argv

print("A. Number of graphs (Xu's tables)")
print("  strongly connected stable graphs of weight 4: 51:",
      len(D.graphes_fortement_connexes(4)) == 51)
pointes = [len(D.graphes_fortement_connexes(j, pointe=True)) for j in range(5)]
print("  pointed, strongly connected, j = 0..4: 1, 1, 2, 9, 61:", pointes == [1, 1, 2, 9, 61])
lam = [sum(1 for G in D.graphes_fortement_connexes(j, pointe=True) if D._q_xu(G) != 0)
       for j in range(5)]
print("  of which Q_Γ ≠ 0: 1, 1, 1, 5, 36:", lam == [1, 1, 1, 5, 36])
print("  G_BT(k) (Toeplitz product), k = 0..5: 1, 1, 2, 6, 24, 112:",
      [len(D.graphes_bt(k)) for k in range(6)] == [1, 1, 2, 6, 24, 112])

print("B. Known formulas, written as in Ma–Marinescu (arXiv:1009.4405) and Lu")
I_ = D.I_TEX


def egal(F, attendu):
    return sorted(F.termes, key=str) == sorted([(fmpq(*c), m) for c, m in attendu], key=str)


print("  b_1 = r^X/8π:", egal(bergman_general(1), [((1, 8), "r^X")]))
print("  b_2 = (1/π²)(−Δr^X/48 + |R^{TX}|²/96 − |Ric_ω|²/24 + (r^X)²/128) (0.8):",
      egal(bergman_general(2), [((-1, 48), r"\Delta r^X"), ((1, 96), r"|R^{TX}|^2"),
                                ((-1, 24), r"|\mathrm{Ric}_\omega|^2"), ((1, 128), r"(r^X)^{2}")]))
print("  b_2 = Δρ/3 + |R|²/24 − |Ric|²/6 + ρ²/8 (Lu):",
      egal(bergman_general(2, style="Lu"), [((1, 3), r"\Delta \rho"), ((1, 24), r"|R|^2"),
                                            ((-1, 6), r"|\mathrm{Ric}|^2"), ((1, 8), r"\rho^{2}")]))
print("  b_{1,f} = r^X f/8π − Δf/4π (0.13):",
      egal(toeplitz_general(1), [((1, 8), r"r^X\, f"), ((-1, 4), r"\Delta f")]))
print("  b_{1,f} = ρf/2 + Δf (Lu, wiki (T.5)):",
      egal(toeplitz_general(1, style="Lu"), [((1, 1), r"\Delta f"), ((1, 2), r"\rho\, f")]))
print("  π² b_{2,f} = π² b_2 f + Δ²f/32 − r^X Δf/32 − (√−1/8)⟨Ric_ω, ∂∂̄f⟩_ω (0.14, E trivial):",
      egal(toeplitz_general(2), [((-1, 48), r"\Delta r^X\, f"), ((1, 96), r"|R^{TX}|^2\, f"),
                                 ((-1, 24), r"|\mathrm{Ric}_\omega|^2\, f"), ((1, 128), r"(r^X)^{2}\, f"),
                                 ((1, 32), r"\Delta^{2} f"), ((-1, 32), r"r^X\, \Delta f"),
                                 ((-1, 8), I_ + r"\langle \mathrm{Ric}_\omega, \partial\bar\partial f\rangle_\omega")]))
print("  C_1(f,g) = −(1/2π)⟨∂f, ∂̄g⟩_ω (0.20):",
      egal(D.toeplitz_product_general(1), [((-1, 2), r"\langle \partial f, \bar\partial g\rangle_\omega")]))
print("  C_2(f,g) = (1/8π²)⟨D^{1,0}∂f, D^{0,1}∂̄g⟩_ω + (√−1/4π²)⟨Ric_ω, ∂f∧∂̄g⟩_ω (0.21, E trivial):",
      egal(D.toeplitz_product_general(2),
           [((1, 8), r"\langle D^{1,0}\partial f, D^{0,1}\bar\partial g\rangle_\omega"),
            ((1, 4), I_ + r"\langle \mathrm{Ric}_\omega, \partial f\wedge \bar\partial g\rangle_\omega")]))
print("  C_2(f,g) = ½ f_{;ij} g_{;īj̄} + Ric_{jī} f_{;i} g_{;j̄} (Lu; wiki (T.6) for n = 1):",
      egal(D.toeplitz_product_general(2, style="Lu"),
           [((1, 2), r"f_{;i j} g_{;\bar i \bar j}"), ((1, 1), r"\mathrm{Ric}_{j \bar i} f_{;i} g_{;\bar j}")]))

# Display of long formulas: KaTeX (VS Code) refuses one formula with more than about 1000 macro
# expansions; latex_blocks cuts it into blocks of at most 300 LaTeX commands each.
import re as _re
B5 = bergman_general(5)
blocs = B5.latex_blocks()
print("  b_5 cut into", len(blocs), "blocks of at most 300 commands, with all its terms:",
      len(blocs) > 1 and all(len(_re.findall(r"\\[a-zA-Z]+", b)) <= 400 for b in blocs)
      and sum(b.count(r"\\") for b in blocs) + len(blocs) == B5.latex().count(r"\\") + 1)
# Beyond AFFICHAGE_MAX = 60 terms, the notebook display shows only the first terms (b_6, with
# about 440 000 characters of LaTeX, made the notebook crash); save() writes the whole formula.
import os as _os, tempfile as _tempfile
from kernelcalculus.dimension_n import AFFICHAGE_MAX
B5f = toeplitz_general(5)
r = B5f._repr_latex_()
print(f"  b_5,f ({len(B5f)} terms): display limited to the first {AFFICHAGE_MAX} terms, with « … more terms »:",
      f"({len(B5f) - AFFICHAGE_MAX} more terms" in r and len(r) < len("".join(B5f.latex_blocks())) / 2,
      "; b_4 (57 terms) displayed in full:",
      bergman_general(4)._repr_latex_() == "\n".join("$$" + b + "$$" for b in bergman_general(4).latex_blocks()))
with _tempfile.TemporaryDirectory() as _d:
    B5.save(_os.path.join(_d, "b5.tex"))
    texte = open(_os.path.join(_d, "b5.tex"), encoding="utf-8").read()
print("  save(): LaTeX document with all the terms:",
      texte.startswith("\\documentclass") and texte.count("&\\qquad") == len(B5._lignes(60)) - 1)

print("C. b_3 against Engliš (basis σ_1 … σ_15 of Xu, Appendix A)")
P = "P"


def inv(types, adj, aff):
    return D.developper_invariant(tuple(types), tuple(map(tuple, adj)), aff)


def prod(*Es):
    R = {D.VIDE: fmpq(1)}
    for E in Es:
        R = D._e_produit(R, E)
    return R


def en_graphes(monomes):
    """{tuple of connected graphs: coef} -> expression {graph: coef}."""
    R = {}
    for mono, c in monomes.items():
        for k, v in prod(*[{G: fmpq(1)} for G in mono]).items():
            D._ajouter(R, k, c * v)
    return R


# Each σ is a contraction of covariant derivatives of R: graph + which in-edges go to the
# slots j̄, l̄ of R (port A) or to the derivative slots (port D), see developper_invariant.
rho = inv([P], [[2]], {(0, 0): [2, 0]})
ric2 = inv([P, P], [[1, 1], [1, 1]], {(0, 0): [1, 0], (1, 1): [1, 0], (0, 1): [1, 0], (1, 0): [1, 0]})
R2 = inv([P, P], [[0, 2], [2, 0]], {(0, 1): [2, 0], (1, 0): [2, 0]})
sigma = {
    1: prod(rho, rho, rho),                                                    # ρ³
    2: prod(rho, ric2),                                                        # ρ |Ric|²
    3: prod(rho, R2),                                                          # ρ |R|²
    4: inv([P, P, P], [[1, 0, 1], [0, 1, 1], [1, 1, 0]],                       # R_{ij̄}R_{kl̄}R_{jīlk̄}
           {(0, 0): [1, 0], (2, 0): [1, 0], (1, 1): [1, 0], (2, 1): [1, 0], (0, 2): [1, 0], (1, 2): [1, 0]}),
    5: inv([P, P, P], [[1, 1, 0], [0, 0, 2], [1, 1, 0]],                       # R_{ij̄}R_{kīlm̄}R_{jk̄ml̄}
           {(0, 0): [1, 0], (0, 1): [1, 0], (2, 1): [1, 0], (1, 2): [2, 0], (2, 0): [1, 0]}),
    6: inv([P, P, P], [[1, 1, 0], [0, 1, 1], [1, 0, 1]],                       # R_{ij̄}R_{jk̄}R_{kī}
           {(0, 0): [1, 0], (1, 1): [1, 0], (2, 2): [1, 0], (0, 1): [1, 0], (1, 2): [1, 0], (2, 0): [1, 0]}),
    7: inv([P, P, P], [[0, 1, 1], [1, 0, 1], [1, 1, 0]],                       # R_{ij̄kl̄}R_{jīmn̄}R_{lk̄nm̄}
           {(0, 1): [1, 0], (1, 0): [1, 0], (0, 2): [1, 0], (2, 0): [1, 0], (1, 2): [1, 0], (2, 1): [1, 0]}),
    8: prod(rho, inv([P], [[3]], {(0, 0): [2, 1]})),                           # ρ Δρ
    9: inv([P, P], [[1, 1], [1, 2]], {(0, 0): [1, 0], (0, 1): [1, 0], (1, 1): [1, 1], (1, 0): [1, 0]}),
    10: inv([P, P], [[0, 2], [2, 1]], {(0, 1): [2, 0], (1, 1): [0, 1], (1, 0): [2, 0]}),
    11: inv([P, P], [[2, 1], [0, 2]], {(0, 0): [2, 0], (1, 1): [2, 0], (0, 1): [0, 1]}),
    12: inv([P, P], [[1, 2], [1, 1]], {(0, 0): [1, 0], (1, 0): [1, 0], (1, 1): [1, 0], (0, 1): [1, 1]}),
    13: inv([P, P], [[0, 3], [2, 0]], {(1, 0): [2, 0], (0, 1): [2, 1]}),
    14: dict(D._jet_laplacien("rho", 2, 0, 0)),                               # Δ²ρ
    15: inv([P, P, P], [[0, 0, 2], [2, 0, 0], [0, 2, 0]],                      # R_{ij̄kl̄}R_{jm̄ln̄}R_{mīnk̄}
            {(0, 2): [2, 0], (1, 0): [2, 0], (2, 1): [2, 0]}),
}
# σ9 = R_{ij̄}R_{jī;kk̄}, σ10 = R_{ij̄kl̄}R_{jīlk̄;mm̄}, σ11 = ρ_{;i}ρ_{;ī}, σ12 = R_{ij̄;k}R_{jī;k̄},
# σ13 = R_{ij̄kl̄;m}R_{jīlk̄;m̄}
c = {1: (1, 48), 2: (-1, 12), 3: (1, 48), 4: (-1, 8), 5: (0, 1), 6: (5, 24), 7: (-1, 12), 8: (1, 6),
     9: (-3, 8), 10: (0, 1), 11: (0, 1), 12: (-1, 4), 13: (1, 24), 14: (1, 8), 15: (1, 24)}
englis = D._e_somme(*[(fmpq(*c[i]), sigma[i]) for i in sigma])
print("  b_3 (Xu, in graphs) = Σ c_i σ_i (Engliš):",
      D._e_somme((1, englis), (-1, en_graphes(D.bergman_graphes(3)))) == {})

print("D. Q_2 f = ½Δ²f − ½ Ric_{ij̄} f_{;jī} (Xu, Example 4.1; Lu's normalization)")
F = "F"
q2 = {G: D._q_xu(G) for G in D.graphes_fortement_connexes(2, pointe=True) if D._q_xu(G) != 0}
lric = inv([P, F], [[1, 1], [1, 0]], {(0, 0): [1, 0], (1, 0): [1, 0], (0, 1): [0, 1]})
attendu = D._e_somme((fmpq(1, 2), dict(D._jet_laplacien("f", 2, 0, 0))), (fmpq(-1, 2), lric))
print("  in graphs:", D._e_somme((1, q2), (-1, attendu)) == {})

print("E. Comparison with the Ma–Marinescu computation of the package")


def valeur(cle, n, phi, fv, gv=None):
    """
    Value of a closed graph in dimension n: sum over the indices carried by the edges.
    phi, fv, gv: Taylor coefficients ∂^α∂̄^β at 0 of φ, f, g (vertices P, F, G).
    """
    types, adj = cle[0], cle[1]
    V = len(types)
    aretes = [(u, w) for u in range(V) for w in range(V) for _ in range(adj[u][w])]
    total = 0
    for idx in product(range(n), repeat=len(aretes)):
        hol = [[0] * n for _ in range(V)]
        ant = [[0] * n for _ in range(V)]
        for (u, w), i in zip(aretes, idx):
            hol[u][i] += 1
            ant[w][i] += 1
        val = 1
        for v in range(V):
            val *= {"P": phi, "F": fv, "G": gv}[types[v]](tuple(hol[v]), tuple(ant[v]))
            if val == 0:
                break
        total += val
    return total


def fact(alpha):
    r = 1
    for x in alpha:
        r *= factorial(x)
    return r


def somme_graphes(monomes, n, phi, fv, toeplitz=False):
    total = 0
    for mono, c in monomes.items():
        cles = ([mono[0]] + list(mono[1])) if toeplitz else list(mono)
        v = sp.Rational(int(c.p), int(c.q))
        for G in cles:
            v *= valeur(G, n, phi, fv)
        total += v
    return sp.expand(total)


def somme_produit(graphes, n, phi, fv, gv):
    """Σ c_G G for {graph with vertices F, G: c} (Toeplitz product C_k(f, g))."""
    return sp.expand(sum(sp.Rational(int(c.p), int(c.q)) * valeur(G, n, phi, fv, gv)
                         for G, c in graphes.items()))


def modele(n, degre, avec_f, valeurs=None):
    """
    Internal model (u-coordinates, a = 2: Lu's normalization) with the generic potential in
    K-coordinates up to the given degree, and the generic symbols f and g (same degree).
    valeurs: None (symbolic coefficients) or a function name -> rational value.
    """
    a_sym, f_sym, g_sym = [], [], []
    for da in range(2, degre - 1):
        for db in range(2, degre - da + 1):
            for al in multi_indices(n, da):
                for be in multi_indices(n, db):
                    a_sym.append(("a" + "".join(map(str, al)) + "_" + "".join(map(str, be)), al, be))
    if avec_f:
        for da in range(0, degre + 1):
            for db in range(0, degre - da + 1):
                for al in multi_indices(n, da):
                    for be in multi_indices(n, db):
                        f_sym.append(("f" + "".join(map(str, al)) + "_" + "".join(map(str, be)), al, be))
                        g_sym.append(("g" + "".join(map(str, al)) + "_" + "".join(map(str, be)), al, be))
    if valeurs is None:
        noms = [s[0] for s in a_sym + f_sym + g_sym]
        conj = [(s[0], s[0][0] + "".join(map(str, s[2])) + "_" + "".join(map(str, s[1])))
                for s in a_sym + f_sym + g_sym if (s[1], s[2]) < (s[2], s[1])]
        M = Modele(n=n, a=[2] * n, parametres=["t"] + noms, conjugues=conj)
        coef = lambda nom: M.par[nom]
    else:
        M = Modele(n=n, a=[2] * n, parametres=["t"])
        coef = lambda nom: M.constante(valeurs(nom))

    def poly(syms):
        p = M.zero
        for nom, al, be in syms:
            mono = M.un
            for i in range(n):
                mono = mono * M.z[i] ** al[i] * M.zb[i] ** be[i]
            p = p + coef(nom) * mono
        return p
    return M, poly(a_sym), (poly(f_sym) if avec_f else None), (poly(g_sym) if avec_f else None)


def mm_bergman(M, psi, k):
    O = operateurs_kahler(M, psi, 2 * k)
    return calculer_tous_J(M, 2 * k, O)


def mm_toeplitz(M, Js, f, k):
    R = 2 * k
    fk = parties_en_t(M, [[avec_t(M, f, R)]], R)
    return nx.valeur_en_zero(M, Q_toeplitz(M, [[[J]] for J in Js[:R + 1]], fk, R)[R][0][0])


def mm_produit(M, Js, f, g, k):
    """C_k(f, g)(0) by the package (toeplitz.jets_produit, wiki Toeplitz, Proposition 3.2)."""
    R = 2 * k
    fk = parties_en_t(M, [[avec_t(M, f, R)]], R)
    gk = parties_en_t(M, [[avec_t(M, g, R)]], R)
    return nx.valeur_en_zero(M, jets_produit(M, [[[J]] for J in Js[:R + 1]], fk, gk, R)[k][0][0][0])


# n = 1, symbolic coefficients (a2_3 = a_{2 3̄}, f1_0 = f_{1 0̄}, …)
S = sp.Symbol
phi1 = lambda al, be: fact(al) * fact(be) * S(f"a{al[0]}_{be[0]}") if al[0] >= 2 and be[0] >= 2 else 0
fv1 = lambda al, be: fact(al) * fact(be) * S(f"f{al[0]}_{be[0]}")
gv1 = lambda al, be: fact(al) * fact(be) * S(f"g{al[0]}_{be[0]}")
K1 = 4
t0 = time.perf_counter()
M, psi, f, g = modele(1, 2 * K1 + 2, avec_f=True)
Js = mm_bergman(M, psi, K1)
for k in range(1, K1 + 1):
    mm = formel_vers_sympy(M, nx.valeur_en_zero(M, Js[2 * k]))
    print(f"  n = 1, b_{k}:", sp.expand(mm - somme_graphes(D.bergman_graphes(k), 1, phi1, fv1)) == 0)
for k in range(1, 4):
    mm = formel_vers_sympy(M, mm_toeplitz(M, Js, f, k))
    print(f"  n = 1, b_{{{k},f}}:",
          sp.expand(mm - somme_graphes(D.toeplitz_graphes(k), 1, phi1, fv1, toeplitz=True)) == 0)
for k in range(1, 4):
    mm = formel_vers_sympy(M, mm_produit(M, Js, f, g, k))
    print(f"  n = 1, C_{k}(f,g):", sp.expand(mm - somme_produit(D.produit_graphes(k), 1, phi1, fv1, gv1)) == 0)
print(f"  [{time.perf_counter() - t0:.1f} s]")

# n = 2, random rational coefficients (a real potential: a_{βᾱ} = a_{αβ̄}; f real likewise)
random.seed(1)
vals = {}


def valeur_aleatoire(nom):
    """Same value for a_{αβ̄} and a_{βᾱ} (real potential), stored by unordered pair."""
    lettre, reste = nom[0], nom[1:]
    al, be = reste.split("_")
    cle = (lettre,) + tuple(sorted((al, be)))
    if cle not in vals:
        vals[cle] = fmpq(random.randint(-9, 9), random.randint(1, 5))
    return vals[cle]


def tenseur(lettre, mini):
    def t(al, be):
        if sum(al) < mini or sum(be) < mini:
            return 0
        x = valeur_aleatoire(f"{lettre}{''.join(map(str, al))}_{''.join(map(str, be))}")
        return fact(al) * fact(be) * sp.Rational(int(x.p), int(x.q))
    return t


K2 = 3
t0 = time.perf_counter()
M, psi, f, g = modele(2, 2 * K2 + 2, avec_f=True, valeurs=valeur_aleatoire)
Js = mm_bergman(M, psi, K2)
phi2, fv2, gv2 = tenseur("a", 2), tenseur("f", 0), tenseur("g", 0)
for k in range(1, K2 + 1):
    mm = nx.valeur_en_zero(M, Js[2 * k]).to_dict()
    mm = sum(sp.Rational(int(c.p), int(c.q)) for c in mm.values())
    print(f"  n = 2, b_{k}:", mm == somme_graphes(D.bergman_graphes(k), 2, phi2, fv2))
for k in range(1, 3):
    mm = mm_toeplitz(M, Js, f, k).to_dict()
    mm = sum(sp.Rational(int(c.p), int(c.q)) for c in mm.values())
    print(f"  n = 2, b_{{{k},f}}:", mm == somme_graphes(D.toeplitz_graphes(k), 2, phi2, fv2, toeplitz=True))
for k in range(1, 3):
    mm = mm_produit(M, Js, f, g, k).to_dict()
    mm = sum(sp.Rational(int(c.p), int(c.q)) for c in mm.values())
    print(f"  n = 2, C_{k}(f,g):", mm == somme_produit(D.produit_graphes(k), 2, phi2, fv2, gv2))
print(f"  [{time.perf_counter() - t0:.1f} s]")

print("F. Covariant derivatives at the centre, against a direct computation (n = 2)")
# The tensors R_{ij̄kl̄;m…n̄…} and f_{;m…n̄…} are computed directly from a random potential in
# K-coordinates (z and w = z̄ as independent variables, fields truncated at degree DEG), then
# compared with the open graphs of _jet_T, _jet_F evaluated on the same Taylor coefficients.
import flint
DEG = 8
ctx = flint.fmpq_mpoly_ctx.get(["z1", "z2", "w1", "w2"], "lex")
Zs, Ws = ctx.gens()[:2], ctx.gens()[2:]
zero = ctx.from_dict({})


def tronq(p):
    return ctx.from_dict({e: c for e, c in p.to_dict().items() if sum(e) <= DEG})


def poly_aleatoire(lettre, mini, degre):
    p = zero
    for da in range(mini, degre + 1):
        for db in range(mini, degre - da + 1):
            for al in multi_indices(2, da):
                for be in multi_indices(2, db):
                    x = valeur_aleatoire(f"{lettre}{''.join(map(str, al))}_{''.join(map(str, be))}")
                    p += x * Zs[0] ** al[0] * Zs[1] ** al[1] * Ws[0] ** be[0] * Ws[1] ** be[1]
    return p


vals.clear()
phi_b = Zs[0] * Ws[0] + Zs[1] * Ws[1] + poly_aleatoire("a", 2, DEG)
f_b = poly_aleatoire("f", 0, 6)
dz = lambda p, i: p.derivative(i)
dw = lambda p, i: p.derivative(2 + i)
G = [[dw(dz(phi_b, i), j) for j in range(2)] for i in range(2)]
Gp = [[G[i][j] - (1 if i == j else 0) for j in range(2)] for i in range(2)]
Hinv = [[ctx.from_dict({(0,) * 4: 1}) if i == j else zero for j in range(2)] for i in range(2)]
puiss = Hinv
for _ in range(DEG // 2):                                    # g^{-1} = Σ (−G')^k
    puiss = [[tronq(-sum((puiss[i][l] * Gp[l][j] for l in range(2)), zero)) for j in range(2)]
             for i in range(2)]
    Hinv = [[Hinv[i][j] + puiss[i][j] for j in range(2)] for i in range(2)]
Gam = {(s, m, a): tronq(sum((Hinv[l][s] * dz(G[a][l], m) for l in range(2)), zero))
       for s in range(2) for m in range(2) for a in range(2)}
Gamb = {(s, m, b): tronq(sum((Hinv[s][l] * dw(G[l][b], m) for l in range(2)), zero))
        for s in range(2) for m in range(2) for b in range(2)}
Rb = {(i, j, k, l): tronq(-dw(dz(G[i][j], k), l)
                          + sum((Hinv[p][m] * dz(G[i][p], k) * dw(G[m][j], l)
                                 for p in range(2) for m in range(2)), zero))
      for i in range(2) for j in range(2) for k in range(2) for l in range(2)}


def nabla(T, sortes, holo):
    """Covariant derivative (new last slot), holomorphic or antiholomorphic."""
    R = {}
    for K, val in T.items():
        for x in range(2):
            v = dz(val, x) if holo else dw(val, x)
            for pos, s_ in enumerate(sortes):
                if s_ != ("h" if holo else "a"):
                    continue
                for s in range(2):
                    K2 = K[:pos] + (s,) + K[pos + 1:]
                    v -= (Gam[(s, x, K[pos])] if holo else Gamb[(s, x, K[pos])]) * T[K2]
            R[K + (x,)] = tronq(v)
    return R, sortes + ["h" if holo else "a"]


def eval_ouvert(cle, valeurs_ports, phi, fv):
    """Value of an open graph whose legs carry given indices (average over the symmetrization)."""
    from itertools import permutations
    types, adj, pattes, trav = cle
    assert not trav
    V = len(types)
    places = [(p, [v for v in range(V) for _ in range(c[v])]) for p, c in pattes]
    total, nb = 0, 0
    for affect in product(*[permutations(valeurs_ports[p]) for p, _ in places]):
        hol = [[0] * 2 for _ in range(V)]
        ant = [[0] * 2 for _ in range(V)]
        for (p, sommets), vals_p in zip(places, affect):
            for v, i in zip(sommets, vals_p):
                (hol if p == "H" else ant)[v][i] += 1
        aretes = [(u, w) for u in range(V) for w in range(V) for _ in range(adj[u][w])]
        for idx in product(range(2), repeat=len(aretes)):
            h2 = [list(x) for x in hol]
            a2 = [list(x) for x in ant]
            for (u, w), i in zip(aretes, idx):
                h2[u][i] += 1
                a2[w][i] += 1
            val = 1
            for v in range(V):
                val *= (phi if types[v] == "P" else fv)(tuple(h2[v]), tuple(a2[v]))
            total += val
        nb += 1
    return total / nb


def const(p):
    c = p.to_dict().get((0, 0, 0, 0), 0)
    return sp.Rational(int(c.p), int(c.q)) if c else 0


phiG, fvG = tenseur("a", 2), tenseur("f", 0)
random.seed(2)
nonnuls = [0]
ok = True
T, sortes = Rb, ["h", "a", "h", "a"]
cache = {}
for jh in range(3):
    if jh:
        T, sortes = nabla(T, sortes, True)
    Tq, sq = T, sortes
    for ja in range(3):
        if ja:
            Tq, sq = nabla(Tq, sq, False)
        E = D._jet_T(jh, ja, 0, 0)
        for _ in range(3):
            K = tuple(random.randint(0, 1) for _ in sq)
            hol = [K[i] for i, s_ in enumerate(sq) if s_ == "h"]
            ant = [K[i] for i, s_ in enumerate(sq) if s_ == "a"]
            vp = {"H": hol, "A": ant[:2], "D": ant[2:]}
            moteur = sum(sp.Rational(int(c.p), int(c.q)) * eval_ouvert(k, vp, phiG, fvG)
                         for k, c in E.items())
            ok = ok and (moteur == const(Tq[K]))
            nonnuls[0] += moteur != 0
print("  R_{ij̄kl̄;m…n̄…}, up to 2 + 2 derivatives:", ok)
ok = True
Fh, sf = {(): tronq(f_b)}, []
for jh in range(4):
    if jh:
        Fh, sf = nabla(Fh, sf, True)
    Fq, sq = Fh, sf
    for ja in range(4 - jh if jh else 4):
        if ja:
            Fq, sq = nabla(Fq, sq, False)
        E = D._jet_F(jh, ja, 0, 0)
        for _ in range(3):
            K = tuple(random.randint(0, 1) for _ in sq)
            vp = {"H": [K[i] for i, s_ in enumerate(sq) if s_ == "h"],
                  "D": [K[i] for i, s_ in enumerate(sq) if s_ == "a"]}
            moteur = sum(sp.Rational(int(c.p), int(c.q)) * eval_ouvert(k, vp, phiG, fvG)
                         for k, c in E.items())
            ok = ok and (moteur == const(Fq[K]))
            nonnuls[0] += moteur != 0
print("  f_{;m…n̄…}, up to 4 derivatives:", ok)

print("  (non-zero components compared:", nonnuls[0], "— must not be 0)", nonnuls[0] > 0)
print("G. ℂPⁿ for every n: the curvature formulas give b_k = e_k(1, …, n)")
# Fubini–Study (Lu's normalization): ∇R = 0 and R_{ij̄kl̄} = δ_ij δ_kl + δ_il δ_kj, and
# P_p(x,x) = (p+1)(p+2)…(p+n), so b_k is the elementary symmetric function e_k(1, …, n).
# An invariant vanishes as soon as one of its factors carries a derivative; otherwise all its
# vertices are R_{ij̄kl̄}: each vertex pairs its 2 incoming edges with its 2 outgoing ones in one of
# 2 ways, and the value is Σ n^(number of cycles).  Both sides are polynomials in n of degree ≤ 2k,
# hence it suffices to compare them for n = 1, …, 2k + 1.


def invariant_cpn(J, n):
    types, adj = J[0], J[1]
    V = len(types)
    if any(sum(adj[v]) != 2 or sum(adj[u][v] for u in range(V)) != 2 for v in range(V)):
        return 0
    aretes = [(u, w) for u in range(V) for w in range(V) for _ in range(adj[u][w])]
    sortantes = [[e for e, (u, _) in enumerate(aretes) if u == v] for v in range(V)]
    entrantes = [[e for e, (_, w) in enumerate(aretes) if w == v] for v in range(V)]
    total = 0
    for choix in product((0, 1), repeat=V):
        suivant = {}                 # edge e arriving at w -> edge leaving w paired with it
        for w in range(V):
            a, b = entrantes[w]
            s0, s1 = sortantes[w] if choix[w] == 0 else sortantes[w][::-1]
            suivant[a], suivant[b] = s0, s1
        vus, cycles = set(), 0
        for e in range(len(aretes)):
            if e not in vus:
                cycles += 1
                while e not in vus:
                    vus.add(e)
                    e = suivant[e]
        total += n ** cycles
    return total


def e_k(k, n):
    """Elementary symmetric function e_k(1, …, n)."""
    coeffs = [1]                                   # coefficients of Π (1 + i x)
    for i in range(1, n + 1):
        coeffs = [a + i * b for a, b in zip(coeffs + [0], [0] + coeffs)]
    return coeffs[k] if k < len(coeffs) else 0


for k in range(1, 6):
    invs = D.bergman_invariants(k)
    ok = True
    for n in range(1, 2 * k + 2):
        total = fmpq(0)
        for mono, c in invs.items():
            v = 1
            for J in mono:
                v *= invariant_cpn(J, n)
            total += c * v
        ok = ok and total == e_k(k, n)
    print(f"  b_{k}(ℂPⁿ) = e_{k}(1, …, n) for every n:", ok)

print("H. The DISPLAYED formulas (notation of Ma–Marinescu), read back term by term and evaluated")
# A random potential φ = π|z|² + ψ in ARBITRARY coordinates (n = 2) and random symbols f, g:
# each displayed formula is read back (LaTeX), its terms are evaluated with the curvature of
# g^{TX} computed directly (kernelcalculus/evaluation.py, independent of the graphs), and the
# result is compared with the value given by the package (KahlerExpansion: bergman, toeplitz,
# product), as polynomials in π, 1/π.
from kernelcalculus import kahler_model, KahlerExpansion
KH = 3 if COMPLET else 2
random.seed(3)


def coefs_reels(mini, maxi):
    c = {}
    for d in range(mini, maxi + 1):
        for da in range(d + 1):
            for al in multi_indices(2, da):
                for be in multi_indices(2, d - da):
                    c[(al, be)] = c[(be, al)] if (be, al) in c else fmpq(random.randint(-5, 5), random.randint(1, 4))
    return c


Mu = kahler_model(2)


def pol_u(c):
    p = Mu.zero
    for (al, be), v in c.items():
        m = Mu.constante(v)
        for i in range(2):
            m = m * Mu.z[i] ** al[i] * Mu.zb[i] ** be[i]
        p = p + m
    return p


t0 = time.perf_counter()
Xu_ = KahlerExpansion(Mu, pol_u(coefs_reels(3, 2 * KH + 2)))
fu, gu = pol_u(coefs_reels(0, 2 * KH)), pol_u(coefs_reels(0, 2 * KH))
for k in range(1, KH + 1):
    for nom, formule, paquet, symb in [
            (f"b_{k}", bergman_general(k), lambda: Xu_.bergman(k), ()),
            (f"b_{{{k},f}}", toeplitz_general(k), lambda: Xu_.toeplitz(fu, k), (fu,)),
            (f"C_{k}(f,g)", D.toeplitz_product_general(k), lambda: Xu_.product(fu, gu, k), (fu, gu))]:
        direct = formule.evaluate(Xu_, *symb)
        print(f"  {nom}:", Mu.normaliser(paquet() - direct) == 0 and direct != 0)
print(f"  [{time.perf_counter() - t0:.1f} s]")

print("I. Computing times (general formulas in terms of the curvature)")
taches = [("b_4", lambda: bergman_general(4)), ("b_{3,f}", lambda: toeplitz_general(3)),
          ("C_4(f,g)", lambda: D.toeplitz_product_general(4))]
if COMPLET:
    taches += [("b_5", lambda: bergman_general(5)), ("b_{4,f}", lambda: toeplitz_general(4)),
               ("b_{5,f}", lambda: toeplitz_general(5)), ("C_5(f,g)", lambda: D.toeplitz_product_general(5)),
               ("b_6", lambda: bergman_general(6))]
for nom, tache in taches:
    for objet in vars(D).values():                 # empty the caches (lru_cache) of the module
        if hasattr(objet, "cache_clear"):
            objet.cache_clear()
    t0 = time.perf_counter()
    res = tache()
    print(f"  {nom}: {len(res)} terms [{time.perf_counter() - t0:.1f} s]")

fin()
