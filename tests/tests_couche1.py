"""
Tests of noyau.py (independent of the rewriting engine).

Layers 0 and 1 of the program: normal form of kernels, composition K[F, G], Wick formula
(noyau.py), and operators b, b⁺, z, z̄ (operateurs.py).
Run:  python tests/tests_couche1.py      (a few seconds; requires numpy)

What is checked, and against which reference:
  1. Round trip developper(forme_normale(h)) == h for 60 random polynomials (n = 1, 2).
     forme_normale (rules R2, R3) and developper (formula b_i(JP) = (−2∂J + a(z̄ − w̄)J)P) are two
     different computations.  Then an example to read: the normal form of z̄·P for a = 3/2 must be
     {(1,): 2/3, (0,): wb1}, i.e. (2/3) bP + w̄ P (rule R2).
  2. K[F, G] against the integral ∫ F(Z,U) P(Z,U) G(U,Z') P(U,Z') dU computed NUMERICALLY
     (Gauss–Hermite quadrature 60 × 60, n = 1): a reference fully independent of the program.
     TO BE READ BY EYE: the line prints the maximal relative gap, which must be of order 1e-15;
     it prints neither True nor False and is therefore not counted by fin().
  3. K[1, 1] = 1 (i.e. P∘P = P; line to read: « = 1 », not counted by fin()) and
     associativity K[K[F,G],H] = K[F,K[G,H]] (internal consistency).
  4. Commutation relations [b,b⁺] = −2a δ, [z,b] = 2δ, [z̄,b⁺] = −2δ, [z̄,b] = 0, [z,b⁺] = 0,
     applied to random kernels (n = 1, 2): consistency of the four elementary actions
     with the rules (R0), (R3) checked by hand.
  5. Adjoint: K[F,G]^* = K[G^*,F^*].
  6. Wick formula (_centre_wick, closed formula used by composer) against the component
     α = 0 of the normal form (_centre_forme_normale), for all monomials of degree ≤ 3 in each
     variable, including a = 2π: two independent methods.

Reading the output: each check ends with True (passed) or False (failed); the
last line is the summary from fin() (see _verification.py), and the exit code is 1 in
case of failure.  « n=2: [b1,b2⁺] = -2a·δ: True » reads: in dimension 2, [b_1, b_2⁺] = −2a_1 δ_12 = 0.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import random, cmath, math
import numpy as np
import flint
from kernelcalculus.noyau import Modele, forme_normale, composer, developper

random.seed(1)          # graine fixée : les mêmes tirages « aléatoires » à chaque exécution

# ---------- outil de test : redévelopper une forme normale en J·P ----------

def poly_aleatoire(M, deg=3, nb=4):
    # nb monômes en z, z̄, w, w̄ (exposants ≤ deg), coefficients rationnels aléatoires ;
    # les exposants des autres variables (pi, ipi, paramètres) sont nuls
    d = {}
    for _ in range(nb):
        e = tuple(random.randint(0, deg) for _ in range(4 * M.n)) + (0,) * (M.nvars - 4 * M.n)
        d[e] = flint.fmpq(random.randint(-5, 5), random.randint(1, 4))
    return M.ctx.from_dict(d)

# ---------- 1. aller-retour ----------
for (n, a) in [(1, [1]), (1, [(3, 2)]), (2, [1, (5, 3)])]:
    M = Modele(n, a)
    ok = all(developper(M, forme_normale(M, h)) == h for h in (poly_aleatoire(M) for _ in range(20)))
    print(f"round trip n={n} a={a}: {ok}")

# exemple lisible de (R2) : z̄ P = (1/a) b P + w̄ P
M = Modele(1, [(3, 2)])
print("normal form of z̄·P (a=3/2):", forme_normale(M, M.zb[0]))

# ---------- 2. comparaison numérique de K[F,G] (n = 1) ----------
def eval_poly(M, p, z, w):
    # valeur numérique (complexe) de p(z, z̄, w, w̄) pour n = 1 : z̄ et w̄ sont les conjugués de z et w
    val = 0
    for e, c in p.to_dict().items():
        val += float(c) * z**int(e[0]) * z.conjugate()**int(e[1]) * w**int(e[2]) * w.conjugate()**int(e[3])
    return val

def P_num(a, z, w):
    return a / (2 * math.pi) * cmath.exp(-a / 4 * (abs(z)**2 + abs(w)**2 - 2 * z * w.conjugate()))

def K_numerique(M, F, G, z, w, N=60):
    """∫ F(z,u) P(z,u) G(u,w) P(u,w) du par Gauss–Hermite 2D (u = x + i y)."""
    a = float(M.c[0])
    s, poids = np.polynomial.hermite.hermgauss(N)      # ∫ f(s) e^{-s²} ds ≈ Σ poids f(s)
    c = math.sqrt(2 / a)                                # x = c·s  =>  e^{-a x²/2} = e^{-s²}
    tot = 0
    for sx, px in zip(s, poids):
        for sy, py in zip(s, poids):
            u = complex(c * sx, c * sy)
            f = eval_poly(M, F, z, u) * P_num(a, z, u) * eval_poly(M, G, u, w) * P_num(a, u, w)
            tot += px * py * f * math.exp(a / 2 * abs(u)**2)   # on retire le poids e^{-s²}
    return tot * c * c

for a in [1, (3, 2)]:
    M = Modele(1, [a])
    ecart_max = 0
    for _ in range(8):
        F, G = poly_aleatoire(M, deg=2, nb=3), poly_aleatoire(M, deg=2, nb=3)
        z, w = complex(random.uniform(-1, 1), random.uniform(-1, 1)), complex(random.uniform(-1, 1), random.uniform(-1, 1))
        exact = eval_poly(M, composer(M, F, G), z, w) * P_num(float(M.c[0]), z, w)
        num = K_numerique(M, F, G, z, w)
        ecart_max = max(ecart_max, abs(exact - num) / max(1, abs(num)))
    print(f"K[F,G] vs numerical integration, a={a}: max relative gap = {ecart_max:.1e}")

# ---------- 3. propriétés algébriques ----------
for (n, a) in [(1, [(3, 2)]), (2, [1, (5, 3)])]:
    M = Modele(n, a)
    print(f"n={n}: K[1,1] =", composer(M, M.un, M.un))
    ok = True
    for _ in range(5):
        F, G, H = (poly_aleatoire(M, deg=2, nb=2) for _ in range(3))
        ok &= composer(M, composer(M, F, G), H) == composer(M, F, composer(M, G, H))   # ok = ok and (…)
    print(f"n={n}: associativity K[K[F,G],H] = K[F,K[G,H]]: {ok}")

# ---------- 4. relations de commutation, via la classe Operateur ----------
from kernelcalculus.operateurs import z as Z_, zb as Zb_, b as B_, bp as Bp_, appliquer
from kernelcalculus.noyau import multiplier_coef
for (n, a) in [(1, [(3, 2)]), (2, [1, (5, 3)])]:
    M = Modele(n, a)
    noyaux = [forme_normale(M, poly_aleatoire(M, deg=2, nb=3)) for _ in range(5)]
    for i in range(n):
        for j in range(n):
            d = 1 if i == j else 0
            relations = {
                f"[b{i+1},b{j+1}⁺] = -2a·δ": (B_(i) * Bp_(j) - Bp_(j) * B_(i), -2 * d * M.c[i]),
                f"[z{i+1},b{j+1}] = 2δ":      (Z_(i) * B_(j) - B_(j) * Z_(i), 2 * d),
                f"[z̄{i+1},b{j+1}⁺] = -2δ":    (Zb_(i) * Bp_(j) - Bp_(j) * Zb_(i), -2 * d),
                f"[z̄{i+1},b{j+1}] = 0":       (Zb_(i) * B_(j) - B_(j) * Zb_(i), 0),
                f"[z{i+1},b{j+1}⁺] = 0":       (Z_(i) * Bp_(j) - Bp_(j) * Z_(i), 0),
            }
            for nom, (C, valeur) in relations.items():
                ok = all(appliquer(M, C, K) == multiplier_coef(M, K, valeur) for K in noyaux)
                print(f"n={n}: {nom}: {ok}")

# ---------- 5. adjoint : K[F,G]^* = K[G^*,F^*] ----------
from kernelcalculus.noyau import adjoint_poly
M = Modele(2, [1, (5, 3)])
ok = all(adjoint_poly(M, composer(M, F, G)) == composer(M, adjoint_poly(M, G), adjoint_poly(M, F))
         for F, G in ((poly_aleatoire(M, 2, 3), poly_aleatoire(M, 2, 3)) for _ in range(5)))
print("adjoint K[F,G]^* = K[G^*,F^*]:", ok)

# ---------- 6. formule de Wick pour P∘(z^a z̄^b P) contre la forme normale ----------
# composer utilise la formule fermée (_centre_wick) ; on la compare à l'ancien calcul par
# la forme normale (deux méthodes indépendantes), y compris avec a_j = 2π.
import itertools
from kernelcalculus.noyau import _centre_wick, _centre_forme_normale
for M in (Modele(1, [(3, 2)]), Modele(2, [1, (5, 3)]), Modele(1, [2], avec_pi=True)):
    # itertools.product(range(4), repeat=2n) : tous les tuples h = (α, β) d'exposants entre 0 et 3
    ok = all(_centre_wick(M, h) == _centre_forme_normale(M, h)
             for h in itertools.product(range(4), repeat=2 * M.n))
    print(f"Wick = normal form (n={M.n}, a={M.c}{'·π' if M.avec_pi else ''}):", ok)

fin()
