"""
Independent numerical validation of the formulas for b_2, b_3, b_4 in terms of ρ (dimension 1).
Run:  python tests/tests_numerique_b3_b4.py      (requires mpmath, installed with sympy; 5 to 25 min)

On ℂP¹, toric potential φ = F(log|z|²), F(t) = log(1+e^t) + ε σ(t)², ε = 0.3.
  1. P_p(x,x) = Σ_k e^{kt - pF(t)} / ∫ e^{ks - pF(s)} F''(s) ds  (orthogonal basis of monomials),
     computed with 32 digits for p = 20, 30, …, 160;
  2. fit P_p - p ≈ Σ_j b_{j+1} p^{-j} (variable h = 20/p, QR, degrees 10 and 11);
  3. comparison with the formulas of Theorem 3.1 (wiki « Universal formulas »),
     where ρ and its derivatives are computed through Taylor series of F'' at the point.

Independent reference: step 1 uses nothing from the program (numerical integrals mp.quad,
32 significant digits, mpmath library).  The formulas compared (step 3) are those that
the program produced (tests_formel.py, part D): this test therefore checks both the symbolic
computation of the b_k and their rewriting in terms of ρ.

Reading the output: for each point t0 = log|z|², three lines
« b_k: formula …   numerical … ± uncertainty   compatible: True » (k = 2, 3, 4).
The uncertainty is the gap between the fits of degrees 10 and 11 (plus 1e-12); True means
|numerical − formula| ≤ 3 × uncertainty.  Summary from fin() at the end.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour trouver _verification.py
from _verification import print, fin
import mpmath as mp

N = 10                                             # ordre des séries de Taylor (Δ³ρ : 8 dérivées)
def fabrique(eps):
    eps = mp.mpf(eps)
    sig = lambda t: 1 / (1 + mp.exp(-t))
    F = lambda t: mp.log1p(mp.exp(t)) + eps * sig(t)**2 if t < 0 else t + mp.log1p(mp.exp(-t)) + eps * sig(t)**2
    def F1(t):
        s = sig(t); return s + eps * 2 * s * s * (1 - s)
    def F2(t):
        s = sig(t); return s * (1 - s) * (1 + eps * (4 * s - 6 * s * s))
    return F, F1, F2

def pic(F1, c):
    """t tel que F'(t) = c (0 < c < 1), par dichotomie + Newton.

    (Précision : mp.findroot, appelé avec un seul point de départ, utilise par défaut la méthode
    de la sécante ; le point de départ log(c/(1−c)) est la solution exacte pour ε = 0.)
    """
    return mp.findroot(lambda t: F1(t) - c, mp.log(c / (1 - c)))

def P(eps, p, t0, fonctions=None):
    F, F1, F2 = fonctions or fabrique(eps)
    t0 = mp.mpf(t0)
    tot = mp.mpf(0)
    for k in range(p + 1):
        c = (k + mp.mpf(1) / 2) / (p + 1)                  # position approximative du pic
        tk = pic(F1, c)
        w = 8 / mp.sqrt(p * F2(tk))                        # largeur ~ 1/sqrt(p F'')
        f = lambda t: mp.exp(k * t - p * F(t) - (k * tk - p * F(tk))) * F2(t)
        Nk = mp.quad(f, [-mp.inf, tk - 4 * w, tk - w, tk, tk + w, tk + 4 * w, mp.inf])
        tot += mp.exp(k * t0 - p * F(t0) - (k * tk - p * F(tk))) / Nk
    return tot

def F2f(eps):
    eps = mp.mpf(eps)
    def F2(t):
        s = 1 / (1 + mp.exp(-t)); return s * (1 - s) * (1 + eps * (4 * s - 6 * s * s))
    return F2

# opérations sur des séries tronquées  [c0, c1, …, cN]  (coefficients de (t - t0)^j)
def mul(a, b): return [sum(a[i] * b[j - i] for i in range(j + 1)) for j in range(N + 1)]
def inv(a):
    r = [1 / a[0]] + [mp.mpf(0)] * N
    for j in range(1, N + 1):
        r[j] = -sum(a[i] * r[j - i] for i in range(1, j + 1)) / a[0]
    return r
def der(a): return [a[j + 1] * (j + 1) for j in range(N)] + [mp.mpf(0)]
def log_(a):                                       # (log a)' = a'/a, puis intégration
    d = mul(der(a), inv(a))
    return [mp.log(a[0])] + [d[j - 1] / j for j in range(1, N + 1)]
def add(*xs): return [sum(v) for v in zip(*xs)]
def sc(c, a): return [c * x for x in a]

def predictions(eps, t0):
    F2 = mp.taylor(F2f(eps), mp.mpf(t0), N)
    iF2 = inv(F2)
    lF = log_(F2)
    lap = lambda f: mul(der(der(f)), iF2)
    gr = lambda f, h: mul(mul(der(f), der(h)), iF2)
    rho = sc(-1, mul(der(der(lF)), iF2))
    L1 = lap(rho); L2 = lap(L1); L3 = lap(L2)
    H = add(der(der(rho)), sc(-1, mul(der(lF), der(rho))))
    R = mp.mpf
    b1 = rho[0] / 2
    b2 = L1[0] / 3
    b3 = R(1) / 8 * L2[0] - R(5) / 24 * rho[0] * L1[0] - R(5) / 24 * gr(rho, rho)[0]
    b4 = (R(1) / 30 * L3[0] - R(43) / 240 * rho[0] * L2[0] - R(4) / 15 * L1[0] ** 2
          + R(29) / 240 * rho[0] ** 2 * L1[0] + R(37) / 240 * rho[0] * gr(rho, rho)[0]
          - R(4) / 15 * 2 * gr(rho, L1)[0] - R(7) / 80 * (H[0] * iF2[0]) ** 2)
    return b1, b2, b3, b4



def extraire(eps, t0, ps=range(20, 161, 10)):
    mp.mp.dps = 32
    fn = fabrique(eps)
    ps = list(ps)
    D = [P(eps, p, t0, fn) - p for p in ps]
    res = {}
    for deg in (10, 11):
        A = mp.matrix([[(mp.mpf(20) / p) ** j for j in range(deg + 1)] for p in ps])
        c, _ = mp.qr_solve(A, mp.matrix(D))
        res[deg] = [c[j] * mp.mpf(20) ** j for j in range(4)]
    return res


if __name__ == "__main__":
    for t0 in (0.0, 0.7):
        mp.mp.dps = 60
        pred = predictions(0.3, t0)
        num = extraire(0.3, t0)
        print(f"t0 = {t0}")
        for k in range(1, 4):
            a, b = num[10][k], num[11][k]
            incert = abs(a - b) + mp.mpf(10) ** -12
            ok = abs(b - pred[k]) <= 3 * incert
            print(f"  b_{k+1}: formula {mp.nstr(pred[k], 10)}   numerical {mp.nstr(b, 10)} ± {mp.nstr(incert, 2)}   compatible: {ok}")
    fin()
