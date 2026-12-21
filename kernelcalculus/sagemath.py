"""
sagemath.py — using kernelcalculus in SageMath, with Sage objects.

Why this module?  In Sage (notebook or .sage file), the preparser turns every number that is
typed into a Sage object: 2 becomes Integer(2), 1/3 becomes Rational(1/3).  The python-flint
polynomials used internally by the package cannot be combined with these objects: « s**2/2 »
raises a TypeError.  This module avoids the problem: the potential and the symbols are written
as Sage EXPRESSIONS (with pi, I, exp, log…), and the results are Sage expressions.  The
conversion goes through the Taylor expansion (symboles.jet): one can give φ = log(1 + π|z|²),
a symbol e^{2πix}, etc. directly.

The simplest way (high-level interface: Kahler, X.T(f), …):

    sage: from kernelcalculus.sagemath import *
    sage: z, zb = coordinates()
    sage: X = Kahler(log(1 + pi*z*zb))                  # or X = CP(1)
    sage: T = X.T
    sage: T(z*zb).kernel(), T(z) * T(zb), X.commutator(z, zb), X.poisson(z, zb)

Detailed interface (coefficients one by one; class SageExpansion, near the end of this file):

    sage: from kernelcalculus.sagemath import SageExpansion
    sage: D = SageExpansion(n=1, order=3, max_degree=2) # b_k, b_{k,f}… up to k = 3, jets of degree ≤ 2
    sage: z, zb = D.z[0], D.zb[0]                       # Sage variables z1, zb1
    sage: D.potential(log(1 + pi*z*zb))                 # φ = π|z|² + ψ  (ℂP¹)
    sage: D.bergman(2), D.toeplitz(z*zb, 1), D.product(z, zb, 1, degree=2)
    (0, 1/pi, -2*z1*zb1 - 1/pi)

Conventions: those of the package (wiki: Mathematics, Toeplitz); φ = π|z|² + ψ with ψ = O(|z|³)
real; z̄_i is an independent variable called zb_i.

Conversion functions (usable on their own, with a model M of the package):
    sage_variables(M)          the Sage variables (z1, …), (zb1, …)
    from_sage(M, expr, d)      Sage expression -> polynomial of the model (degree-d jet)
    to_sage(M, p)              result of the package -> Sage expression (matrix if E is given)

Every command also has its original French name (coordonnees, commutateur, noyau, Plat,
Boule, DeveloppementSage, …), which keeps working.
Installation in Sage:  sage -pip install -e .   (from the repository folder; see the wiki,
page « Using SageMath »).

Contents of this file, in this order:
    1. Conversions            variables_sage, depuis_sage, en_sage (and internal helpers)
    2. The manifold           coordonnees, Kahler
    3. Toeplitz operators     OperateurToeplitz, ProduitToeplitz, Commutateur
    4. Ready-made manifolds   CP, Plat, Boule
    5. Formatting             Formule, and the functions that write the formulas (LaTeX, text)
    6. Detailed interface     DeveloppementSage (English name SageExpansion)
    7. English names, and __all__ (what « import * » gives)
(The Sage library itself is imported inside the functions, « from sage.all import … », so that
this file can be read, and the package imported, without Sage.)
"""
import operator
import re
from fractions import Fraction

from .geometrie import modele_kahler
from .developpement import DeveloppementKahler
from .symboles import jet


# =============================================================================================
#  1. Conversions
# =============================================================================================
def _variables_sage_n(n):
    """Les variables de Sage (z1, …, zn) et (zb1, …, zbn) en dimension n (voir variables_sage)."""
    from sage.all import SR
    zs = tuple(SR.var(f"z{i+1}", latex_name=f"z_{{{i+1}}}") for i in range(n))
    zbs = tuple(SR.var(f"zb{i+1}", latex_name=f"\\bar{{z}}_{{{i+1}}}") for i in range(n))
    return zs, zbs


def variables_sage(M):
    """
    The Sage symbolic variables (z1, …, zn) and (zb1, …, zbn) of the model M.
    (latex_name: in LaTeX — show, %display latex — zb1 is displayed \\bar{z}_{1}, not zb_1.)
    """
    return _variables_sage_n(M.n)


def depuis_sage(M, expr, degre):
    """
    Sage expression (or Sage number) -> polynomial of the model M: Taylor expansion at 0 up to
    total degree `degre` in (z, z̄).  The expression is first converted to SymPy (Sage method
    _sympy_), then expanded by symboles.jet.
    """
    from sage.all import SR
    return jet(M, SR(expr)._sympy_(), operator.index(degre))


def en_sage(M, p):
    """
    Result of the package (flint polynomial in pi, ipi, parameters, z, z̄…) -> Sage expression.
    A list of lists (matrix result, bundle E) becomes a Sage matrix.
    """
    from sage.all import SR, QQ, I, matrix, pi
    if isinstance(p, list):
        return matrix(SR, [[en_sage(M, x) for x in ligne] for ligne in p])
    n = M.n
    zs, zbs = variables_sage(M)
    ws = tuple(SR.var(f"w{i+1}", latex_name=f"w_{{{i+1}}}") for i in range(n))
    wbs = tuple(SR.var(f"wb{i+1}", latex_name=f"\\bar{{w}}_{{{i+1}}}") for i in range(n))
    vars_z = zs + zbs + ws + wbs
    cache_t = getattr(M, "avec_t", False)            # la variable interne t n'est pas affichée
    # params : couples (position du paramètre dans les tuples d'exposants, variable de Sage)
    params = [(M.position[nom], I if nom == "I" else SR.var(nom)) for k, nom in enumerate(M.parametres)
              if not (cache_t and k == 0)]
    k_pi, k_ipi = M.position["pi"], M.position["ipi"]
    res = SR(0)
    for e, c in p.to_dict().items():
        terme = QQ((int(c.p), int(c.q))) * pi**(int(e[k_pi]) - int(e[k_ipi]))
        for v, k in zip(vars_z, e[:4 * n]):
            terme *= v**int(k)
        for k, sym in params:
            terme *= sym**int(e[k])
        res += terme
    return res.expand()


def _est_matrice(f):
    """f est-il une matrice (liste de lignes, ou matrice de Sage, qui a une méthode nrows) ?"""
    return isinstance(f, (list, tuple)) or hasattr(f, "nrows")


def _jet_symbole(M, f, R, avant=lambda x: x):
    """
    Jet de degré R du symbole f (expression de Sage, ou matrice d'expressions) : polynôme (ou
    matrice de polynômes) du modèle M.  avant(x) est appliqué à chaque expression avant le
    développement (Kahler y remplace les constantes e, √2… par des paramètres).
    """
    if _est_matrice(f):
        return [[depuis_sage(M, avant(x), R) for x in ligne] for ligne in f]
    return depuis_sage(M, avant(f), R)


def _psi_depuis_phi(M, phi, R):
    """Jet de degré R + 2 de ψ = φ − π|z|² (φ donné par une expression de Sage ; ψ seul accepté aussi)."""
    psi = depuis_sage(M, phi, R + 2)
    # Partie quadratique MIXTE (monômes z_i z̄_j) : π|z|² si l'on a donné φ (on la retire), 0 si
    # l'on a donné ψ.  Les monômes z_i z_j et z̄_i z̄_j sont pluriharmoniques : ils restent dans ψ, et
    # DeveloppementKahler les ignore (ils ne changent pas la métrique).
    n = M.n
    quad = sum((M.pi * a * b for a, b in zip(M.z, M.zb)), M.zero)
    mixte = M.ctx.from_dict({e: c for e, c in psi.to_dict().items()
                             if sum(e[:n]) == 1 and sum(e[n:2 * n]) == 1})
    if mixte == quad:
        psi = psi - quad
    elif mixte != M.zero:
        raise ValueError(f"the quadratic part of φ in z, z̄ must be π|z|² = {quad}, but it is {mixte}; "
                         "change coordinates (wiki: Computing b_k, “Reducing to the required form”)")
    return psi


# -- contrôles des données de l'interface de haut niveau ------------------------------------------
_FONCTIONS_INTERDITES = {"conjugate", "abs", "real_part", "imag_part", "arg"}


def _verifier_expression(e, n, quoi):
    """
    Refuse, dans l'expression de Sage e (φ, un coefficient de H_E ou un symbole), ce que le
    développement de Taylor traiterait mal sans le dire :
      * un nombre décimal (0.5) : le calcul est exact, il faut écrire 1/2 ;
      * conjugate, abs, real_part, imag_part, arg : z̄_i est la variable indépendante zb_i
        (|z|² s'écrit z*zb, Re z s'écrit (z + zb)/2) ;
      * une coordonnée z_k ou zb_k avec k > n (elle serait prise pour un paramètre).
    """
    from sage.all import SR
    pile = [SR(e)]
    while pile:
        x = pile.pop()
        op = x.operator()
        if op is None:
            obj = x.pyobject() if x.is_numeric() else None
            exact = (obj.parent().is_exact() if hasattr(obj, "parent")          # nombre de Sage
                     else not isinstance(obj, (float, complex)))                  # nombre de Python
            if not exact:
                raise TypeError(f"{quoi}: the decimal number {x} is not exact; write a fraction "
                                "(e.g. 1/2 instead of 0.5)")
            continue
        nom = op.name() if callable(getattr(op, "name", None)) else ""   # fonctions de Sage ; « + », « * » : ""
        if nom in _FONCTIONS_INTERDITES:
            raise ValueError(f"{quoi}: {nom}(…) is not supported; z̄ is the independent variable zb "
                             "(write |z|² as z*zb, Re z as (z + zb)/2)")
        pile.extend(x.operands())
    for v in SR(e).variables():
        m = re.fullmatch(r"(z|zb)(\d+)", str(v))
        if m and not 1 <= int(m.group(2)) <= n:
            raise ValueError(f"{quoi}: the coordinate {v} does not exist in dimension {n}")


def _verifier_symbole(X, f, quoi="the symbol"):
    """Contrôle un symbole (expression ou matrice) de la variété X ; il doit être défini en x_0 = 0."""
    from sage.all import SR
    lignes = f if isinstance(f, (list, tuple)) else (f.rows() if hasattr(f, "nrows") else [[f]])
    zero = {v: 0 for v in X.z + X.zb}
    for ligne in lignes:
        for x in ligne:
            _verifier_expression(x, X.n, quoi)
            # Valeur en x_0 : une erreur (1/z) ou une valeur infinie (log(z zb)) signale un symbole
            # qui n'a pas de développement de Taylor en x_0.
            try:
                v = SR(x).subs(zero)
                defini = not (v.is_infinity() or "NaN" in str(v) or "Infinity" in str(v))
            except (ValueError, ZeroDivisionError, ArithmeticError, RuntimeError):
                defini = False
            if not defini:
                raise ValueError(f"{quoi} {x} is not smooth at x_0 = 0 (the computations use its Taylor expansion at x_0)")


def _ordre(K, nom="K", minimum=0):
    """Un ordre (ou un degré) : entier de Python, ≥ minimum (Sage Integer accepté)."""
    K = operator.index(K)
    if K < minimum:
        raise ValueError(f"{nom} must be an integer ≥ {minimum}, got {K}")
    return K


def _dimension(n):
    """Une dimension complexe : entier ≥ 1."""
    return _ordre(n, "the dimension n", 1)


# =============================================================================================
#  2. Interface de haut niveau : une variété, puis des opérateurs de Toeplitz
# =============================================================================================
#
#     sage: from kernelcalculus.sagemath import *
#     sage: z, zb = coordinates()                 # z1, zb1  (coordinates(2): (z1, z2), (zb1, zb2))
#     sage: X = Kahler(log(1 + pi*z*zb))          # or X = CP(1)
#     sage: T = X.T                               # T(f): the Toeplitz operator T_{f,p}
#     sage: T(z*zb).kernel()                      # T_{f,p}(x_0,x_0) = Σ b_{k,f} p^{n-k} + O(…)
#     sage: T(z) * T(zb)                          # = Σ_j p^{-j} T_{C_j(z, z̄), p} + O(…)
#     sage: X.commutator(z, zb)                   # [T_z, T_z̄] = p^{-1} T_{−i{z,z̄}, p} + …
#     sage: X.poisson(z, zb)                      # {z, z̄}, computed from the metric
#
# Everything is computed at the point x_0 = 0 of the coordinates.  The expansion orders are
# extended automatically: nothing needs to be planned in advance.  Conventions (wiki, Barron
# examples): ω_B = i ∂∂̄φ = 2π ω for the Poisson bracket, {f,g} = ω_B(X_f, X_g) with df = X_f ⌟ ω_B, so that
# C_1(f,g) − C_1(g,f) = −i{f,g}  and  ik[T_f, T_g] = T_{{f,g}} + O(1/k)  (Barron, Theorem 2.5(iii)).

def coordonnees(n=1):
    """The complex coordinates as Sage variables: (z1, zb1) if n = 1, ((z1, …, zn), (zb1, …, zbn)) otherwise."""
    n = _dimension(n)
    zs, zbs = _variables_sage_n(n)
    return (zs[0], zbs[0]) if n == 1 else (zs, zbs)


class Kahler:
    """
    A Kähler manifold, given near x_0 = 0 by a potential φ (Sage expression in z1, zb1, …), and
    optionally a bundle E with metric HE (Gram matrix in a holomorphic frame: a list of rows, a Sage
    matrix, or a scalar for rank 1; the results are then matrices, or scalars if E has rank 1).

    X = Kahler(phi, HE=None, parameters=(), name=None, line_bundle=None)
        The dimension n is read from the variables of φ; the free symbols of φ (e.g. a, b) are
        parameters; parameters=[…] adds others (for symbols f that contain some).
        Constants other than rationals, i and π (e, √2, log 2, …) are recognised automatically in φ,
        H_E and the symbols: each becomes an internal parameter, replaced by its value in the results.
        φ is only LOCAL data (near x_0): it defines the metric |e_L|² = e^{-φ} of the line bundle L in
        a local holomorphic frame, but not which manifold or which bundle L is globally.  name and
        line_bundle (LaTeX, e.g. name="CP^1", line_bundle=r"\\mathcal O(1)") only label the display.
        Requirements (checked, with a clear error otherwise): the terms c_{ij} z_i z̄_j of φ are exactly
        π|z|² (terms z_i z_j, z̄_i z̄_j are allowed: they do not change the metric); exact numbers only
        (1/2, not 0.5); z̄_i is the variable zb_i (no conjugate, abs, real_part).
    Computations (at the point x_0):
        X.T(f)                 the Toeplitz operator T_{f,p} (an object that can be multiplied)
        X.bergman(K=3)         P_p(x_0,x_0) = Σ b_k p^{n-k}
        X.bergman_rescaled(R)  the kernel near x_0 at scale 1/√p: P(z,w) Σ_r J_r(z,w) p^{-r/2}
        X.commutator(f, g)     [T_f, T_g] expanded, compared with the Poisson bracket
        X.poisson(f, g)        {f, g} (exact expression)
        X.metric()             the matrix g_{i j̄} = ∂_i ∂_{j̄} φ
        X.scalar_curvature()   ρ(x_0) = g^{i j̄} Ric_{i j̄}(x_0)  (b_1 = ρ/2)
    Attributes: X.n (dimension), X.phi, X.HE, X.z, X.zb (the variables z1…, zb1…), X.par (the
        parameters found in φ or given by parameters=, as Sage variables: X.par["a"]), X.M (the
        model of the package).
    French names (still valid): parametres, nom, fibre (= line_bundle), bergman_rescale,
    commutateur, metrique, courbure_scalaire.
    """

    def __init__(self, phi, HE=None, parameters=(), name=None, line_bundle=None, parametres=None, nom=None,
                 fibre=None):
        # mots-clés français : parametres = parameters, nom = name, fibre = line_bundle
        parametres = parameters if parametres is None else parametres
        nom = name if nom is None else nom
        line_bundle = fibre if fibre is not None else line_bundle
        from sage.all import SR
        self.phi = SR(phi)
        noms = [str(v) for v in self.phi.variables()]
        # re.fullmatch : le nom est-il « z » ou « zb » suivi d'un nombre (groupe 2 : ce nombre) ?
        indices = [int(m.group(2)) for s in noms for m in [re.fullmatch(r"(z|zb)(\d+)", s)] if m]
        if not indices:
            raise ValueError("φ contains none of the coordinates z1, zb1, …: create them with "
                             "z, zb = coordinates()  (or coordinates(n) in dimension n)")
        self.n = max(indices)
        _verifier_expression(self.phi, self.n, "φ")
        coords = {f"z{i+1}" for i in range(self.n)} | {f"zb{i+1}" for i in range(self.n)}
        params = [s for s in noms if s not in coords] + [s for s in parametres if s not in noms]
        self._params = params
        self._constantes = {}             # constante (e, √2, log 2…) -> nom du paramètre interne qui la remplace
        self._jets = {}                   # cache des jets de Sage : (str(expr), degré) -> jet développé
        self._jets_sans_cst = {}          # les mêmes, constantes remplacées (vidé si le modèle change)
        self.M = modele_kahler(self.n, parametres=params, avec_i=True)
        self.z, self.zb = variables_sage(self.M)
        self.par = {p: SR.var(p) for p in params}
        if HE is not None and hasattr(HE, "nrows"):          # une matrice de Sage
            HE = [list(l) for l in HE.rows()]
        elif HE is not None and not isinstance(HE, (list, tuple)):
            HE = [[HE]]                                        # un scalaire : E de rang 1
        for ligne in HE or []:
            for x in ligne:
                _verifier_expression(x, self.n, "h^E")
        self.HE = HE
        self._verifier_quadratique()
        self.nom = nom
        self.nom_latex = None             # nom en LaTeX (variétés toutes prêtes : ℂPⁿ…)
        # Le fibré en droites L s'il est identifié (ℂPⁿ : O(1)) : couple (LaTeX, texte) « L = … » ;
        # None : on ne connaît que sa métrique.
        self._L = None if line_bundle is None else (rf"L={line_bundle}", f"L = {line_bundle}")
        self._R, self._X = -1, None

    def __repr__(self):
        nom = self.nom or f"Kähler manifold X of dimension {self.n}"
        if self._L is None:
            s = (f"{nom}, positive line bundle L with |e_L|^2 = e^(-φ) in a local holomorphic frame, "
                 f"φ = {self.phi}")
        else:
            s = f"{nom}, line bundle {self._L[1]} with metric h^L = e^(-φ), φ = {self.phi}"
        if self.HE is not None:
            if len(self.HE) == 1:
                s += f", line bundle E with metric h^E = {self.HE[0][0]}"
            else:
                s += f", bundle E of rank {len(self.HE)} with Gram matrix h^E = {[list(l) for l in self.HE]}"
        return s

    def _latex_(self):
        # la variété, le fibré en droites L et sa métrique h^L = e^{-φ}, et le fibré E s'il est donné
        from sage.all import latex, matrix, SR
        nom = self.nom_latex or "X"
        if self.nom and not self.nom_latex:      # un nom avec ^ ou \ (« CP^1 ») est du LaTeX, sinon du texte
            texte = self.nom.replace("_", r"\_")         # (pas de « \ » dans une f-chaîne en Python 3.10)
            nom = self.nom if any(c in self.nom for c in "^\\") else rf"\text{{{texte}}}"
        if self._L is None:
            # φ ne donne que la métrique de L dans un repère local : le fibré n'est pas identifié
            s = (rf"{nom},\quad L\ \text{{positive line bundle}},\ |e_L|^2_{{h^L}}=e^{{-\varphi}}"
                 rf"\ \text{{(local holomorphic frame)}},\quad \varphi={latex(self.phi)}")
        else:
            s = rf"{nom},\quad {self._L[0]},\ h^L=e^{{-\varphi}},\quad \varphi={latex(self.phi)}"
        if self.HE is not None:
            if len(self.HE) == 1:
                s += rf",\quad E\ \text{{of rank 1}},\ h^E={latex(self.HE[0][0])}"
            else:
                s += rf",\quad E\ \text{{of rank {len(self.HE)}}},\ h^E={latex(matrix(SR, self.HE))}"
        return s

    def _verifier_quadratique(self):
        """
        La partie quadratique mixte de φ (les termes c_{ij} z_i z̄_j) doit être π|z|² : c'est la forme
        requise par le paquet, et metric(), poisson(), scalar_curvature() utilisent φ tel quel.
        (Les termes z_i z_j, z̄_i z̄_j sont pluriharmoniques : ils ne changent pas la métrique.)
        """
        from sage.all import diff, pi
        J2 = self._jet_sage(self.phi, 2)
        c = [[diff(J2, a, b) for b in self.zb] for a in self.z]
        if all(bool(x == 0) for l in c for x in l):
            raise ValueError("φ has no term in z_i z̄_j: Kahler takes the whole potential φ = π|z|² + ψ "
                             "(if you gave ψ alone, write pi*z*zb + ψ)")
        if not all(bool(c[i][j] == (pi if i == j else 0)) for i in range(self.n) for j in range(self.n)):
            q = sum(c[i][j] * self.z[i] * self.zb[j] for i in range(self.n) for j in range(self.n))
            raise ValueError(f"the quadratic part of φ in z, z̄ must be π|z|², but it is {q}; change "
                             "coordinates (wiki: Computing b_k, “Reducing to the required form”)")

    # -- calcul interne, avec extension automatique des ordres -------------------------------------
    def _dev(self, R, symboles=()):
        """
        Le DeveloppementKahler du paquet, avec ψ (et H_E) développés jusqu'au degré utile pour R.
        symboles : ceux qui vont être calculés avec lui ; leurs constantes et paramètres sont repérés
        d'abord (_reperer_parametres), car un nouveau paramètre oblige à recréer le modèle.
        """
        R = operator.index(R)
        self._reperer_parametres(symboles, R)
        if R > self._R:
            M = self.M
            HEp = None if self.HE is None else [[depuis_sage(M, self._sans_constantes(x, R), R) for x in l]
                                                for l in self.HE]
            self._X = DeveloppementKahler(M, _psi_depuis_phi(M, self._sans_constantes(self.phi, R + 2), R), HE=HEp)
            self._R = R
        # Les J_0 … J_R d'un coup : sinon, une boucle sur les ordres (C_0, C_1, C_2 … d'un produit)
        # relancerait la récurrence à chaque ordre, car le cache de DeveloppementKahler ne s'étend
        # pas pas à pas (il recalcule tout dès que l'ordre demandé dépasse ce qu'il a).
        self._X._J_jusqua(R)
        return self._X

    def _donnees_locales(self, symboles, R):
        """
        (M, ψ, [jets des symboles]) : le modèle, le jet de degré R + 2 de ψ = φ − π|z|² et les
        jets de degré R des symboles, sans lancer le calcul de Ma–Marinescu (utilisé par
        dimension_n : F.evaluate(X), module evaluation.py).
        """
        self._reperer_parametres(symboles, R)
        psi = _psi_depuis_phi(self.M, self._sans_constantes(self.phi, R + 2), R)
        return self.M, psi, [self._jet(s, R) for s in symboles]

    def _en_sage(self, p):
        """Résultat du paquet -> Sage ; les paramètres internes redeviennent les constantes (e, √2…) ;
        si E est de rang 1, une matrice 1×1 devient son unique terme."""
        from sage.all import SR
        r = en_sage(self.M, p)
        if self._constantes:
            r = r.subs({SR.var(nom): c for c, nom in self._constantes.items()})
        if self.HE is not None and len(self.HE) == 1 and hasattr(r, "nrows"):
            return r[0, 0]
        return r

    def _jet(self, f, R):
        """Jet de degré R du symbole f (constantes remplacées), polynôme du modèle self.M."""
        return _jet_symbole(self.M, f, R, lambda x: self._sans_constantes(x, R))

    # -- constantes autres que les rationnels, i et π (e, √2, log 2…) --------------------------------
    def _jet_sage(self, expr, R):
        """Jet de Taylor de degré R en (z, z̄) de l'expression de Sage expr, développé (mis en cache)."""
        from sage.all import SR, taylor
        cle = (str(expr), R)
        if cle not in self._jets:
            t = SR.var("t_jet")
            e = SR(expr).subs({v: t * v for v in self.z + self.zb})
            self._jets[cle] = taylor(e, t, 0, R).subs({t: 1}).expand()
        return self._jets[cle]

    @staticmethod
    def _constantes_de(P):
        """Les facteurs constants de l'expression développée P qui ne sont ni rationnels, ni i, ni π^k
        (k entier) : e, √2, log 2, e^2…  Chaque facteur est gardé tel quel (√2 et 1/√2 sont deux
        facteurs différents : c'est sans importance, ils sont remplacés à la fin par leur valeur)."""
        from sage.all import pi, I
        from sage.symbolic.operators import add_vararg, mul_vararg
        termes = P.operands() if P.operator() is add_vararg else [P]
        res = []
        for terme in termes:
            for f in (terme.operands() if terme.operator() is mul_vararg else [terme]):
                if f.variables() or f.is_numeric() or f == pi or f == I:
                    continue
                if f.operator() is operator.pow and f.operands()[0] == pi and f.operands()[1].is_integer():
                    continue
                if f not in res:
                    res.append(f)
        return res

    def _reperer_parametres(self, symboles, R):
        """Repère, dans les jets de degré R de φ, H_E et des symboles :
          * les constantes (e, √2, log 2…) : chacune devient un paramètre interne ;
          * les symboles libres absents de φ (par ex. a dans T(a*z*zb)) : ils deviennent des
            paramètres, comme ceux de φ (plus besoin de parameters=[…]).
        Un nouveau paramètre oblige à recréer le modèle (et à recalculer le développement) : on
        le fait AVANT tout calcul de jet, pour que tous les jets soient dans le même modèle."""
        exprs = [(self.phi, R + 2)] + [(x, R) for l in (self.HE or []) for x in l]
        for f in symboles:
            lignes = f if isinstance(f, (list, tuple)) else (f.rows() if hasattr(f, "nrows") else [[f]])
            exprs += [(x, R) for l in lignes for x in l]
        coords = {str(v) for v in self.z + self.zb}
        nouvelles, libres = [], []
        for e, d in exprs:
            P = self._jet_sage(e, d)
            for c in self._constantes_de(P):
                if c not in self._constantes and c not in nouvelles:
                    nouvelles.append(c)
            for v in P.variables():
                if str(v) not in coords and str(v) not in self._params and str(v) not in libres:
                    libres.append(str(v))
        if nouvelles or libres:
            for c in nouvelles:
                self._constantes[c] = f"cst{len(self._constantes) + 1}"
            self._params = self._params + libres
            self.M = modele_kahler(self.n, parametres=self._params + list(self._constantes.values()), avec_i=True)
            self._R, self._X = -1, None
            self._jets_sans_cst.clear()

    def _sans_constantes(self, expr, R):
        """Le jet de degré R de expr, où chaque constante reconnue est remplacée par son paramètre."""
        from sage.all import SR
        cle = (str(expr), R)
        if cle not in self._jets_sans_cst:
            self._jets_sans_cst[cle] = self._jet_sage(expr, R).subs(
                {c: SR.var(nom) for c, nom in self._constantes.items()})
        return self._jets_sans_cst[cle]

    # -- les coefficients, en expressions de Sage (b_k, b_{k,f}, b_{k,f,g}, jet de C_k(f,g)) ----------
    def _b(self, k):
        return self._en_sage(self._dev(2 * k).bergman(k))

    def _bf(self, f, k):
        X = self._dev(2 * k, (f,))
        return self._en_sage(X.toeplitz(self._jet(f, 2 * k), k))

    def _bfg(self, f, g, k):
        X = self._dev(2 * k, (f, g))
        return self._en_sage(X.composition(self._jet(f, 2 * k), self._jet(g, 2 * k), k))

    def _C(self, f, g, k, degre):
        R = 2 * k + degre
        X = self._dev(R, (f, g))
        return self._en_sage(X.produit(self._jet(f, R), self._jet(g, R), k, degre=degre))

    # -- géométrie classique (calculée avec Sage, indépendamment du paquet) -----------------------
    def _derivees_secondes(self):
        """Les ∂_i ∂_{j̄} φ, sans simplification (liste de lignes) : la matrice g_{i j̄}."""
        from sage.all import diff
        return [[diff(self.phi, a, b) for b in self.zb] for a in self.z]

    def metrique(self):
        """The matrix g_{i j̄} = ∂_i ∂_{j̄} φ (computed by Sage from φ, independently of the package)."""
        from sage.all import matrix
        return matrix([[_simplifier(x) for x in ligne] for ligne in self._derivees_secondes()])

    def poisson(self, f, g):
        """
        Poisson bracket of f and g for ω_B = i ∂∂̄φ = 2π ω (Barron's convention):
        {f, g} = −i Σ_{i,j} g^{j̄ i} (∂_i f ∂_{j̄} g − ∂_{j̄} f ∂_i g).
        f, g: scalar symbols (Sage expressions), or operators T(f), T(g) of this manifold.
        """
        f, g = self._symbole_scalaire(f), self._symbole_scalaire(g)
        return _simplifier(self._poisson_brut(f, g))

    def _symbole_scalaire(self, f):
        """Le symbole f (expression de Sage) ; T(f) de cette variété est accepté et donne f."""
        from sage.all import SR
        if isinstance(f, OperateurToeplitz):
            if f.X is not self:
                raise ValueError("T(f) belongs to another manifold")
            f = f.f
        if _est_matrice(f):
            raise TypeError("the Poisson bracket is computed here for scalar symbols only")
        _verifier_symbole(self, f)
        return SR(f)

    # Algèbre linéaire sur la métrique.  En symbolique général (SR), inverser la matrice g_{i j̄}
    # puis simplifier coûte très cher dès la dimension 5 ou 6 (environ 40 s pour un crochet de
    # Poisson sur ℂP⁶).  Quand les g_{i j̄} sont des fractions rationnelles en z, z̄, π et les
    # paramètres (φ = log de polynômes + polynômes : ℂPⁿ, boule, déformations…), on fait le calcul
    # dans le corps des fractions rationnelles exactes de Sage, où l'inverse et le déterminant sont
    # immédiats (0,05 s sur ℂP⁶).  Sinon (exponentielle dans φ…), on revient au calcul symbolique.
    def _corps(self):
        """(F, vers_F, vers_SR) : le corps des fractions rationnelles en z, z̄, π, paramètres (et i),
        et les deux conversions ; None si la métrique n'y vit pas."""
        if getattr(self, "_corps_cache", None) is None:
            from sage.all import SR, PolynomialRing, QuadraticField, pi, I
            pv, iv = SR.var("pi_v"), SR.var("i_v")
            noms = [str(v) for v in self.z + self.zb] + ["pi_v"] + list(self._params)
            F = PolynomialRing(QuadraticField(-1, "i_v"), noms).fraction_field()
            vers_F = lambda e: F(SR(e).subs({pi: pv, I: iv}))
            vers_SR = lambda x: SR(str(x)).subs({pv: pi, iv: I})
            try:
                G = [[vers_F(x) for x in ligne] for ligne in self._derivees_secondes()]
                self._corps_cache = (F, vers_F, vers_SR, G)
            except (TypeError, ValueError, ArithmeticError):
                self._corps_cache = False                    # métrique non rationnelle
        return self._corps_cache or None

    def _inverse_metrique(self):
        """La matrice H[j][i] = g^{j̄ i} (expressions de Sage), calculée une fois."""
        if getattr(self, "_H", None) is None:
            from sage.all import matrix
            c = self._corps()
            if c is not None:
                F, vers_F, vers_SR, G = c
                self._H = matrix(F, G).inverse().apply_map(vers_SR)
            else:
                self._H = matrix(self._derivees_secondes()).inverse()
        return self._H

    def _poisson_brut(self, f, g):
        """{f, g} sans simplification ni factorisation (sert aux vérifications)."""
        from sage.all import diff, I
        H = self._inverse_metrique()                         # H[j][i] = g^{j̄ i}
        s = sum(H[j][i] * (diff(f, self.z[i]) * diff(g, self.zb[j]) - diff(f, self.zb[j]) * diff(g, self.z[i]))
                for i in range(self.n) for j in range(self.n))
        return -I * s

    def courbure_scalaire(self):
        """ρ(x_0) = −g^{i j̄} ∂_i ∂_{j̄} log det g, at x_0 = 0 (b_1 = ρ/2)."""
        # ρ(x_0) ne dépend que du jet de degré 4 de φ : on travaille sur des polynômes, pas sur les
        # fonctions entières (inverser puis dériver log det g en symbolique est très lent dès n ≈ 5).
        # Avec g = g_0 + (g − g_0) et N = g_0^{-1}(g − g_0), qui s'annule en x_0 :
        #     log det g = log det g_0 + tr N − tr(N²)/2 + O(|z|³),
        # et seuls les termes de degré ≤ 2 comptent pour ∂_i ∂_j̄ en x_0.
        from sage.all import diff, matrix
        n, zero = self.n, {v: 0 for v in self.z + self.zb}
        J = self._jet_sage(self.phi, 4)
        g = matrix([[diff(J, a, b) for b in self.zb] for a in self.z])
        g0i = g.subs(zero).inverse()                         # g0i[j][i] = g^{j̄ i}(x_0)
        N = g0i * (g - g.subs(zero))
        L = (N.trace() - (N * N).trace() / 2).expand()
        rho = -sum(g0i[j][i] * diff(L, self.z[i], self.zb[j]) for i in range(n) for j in range(n))
        return rho.subs(zero).simplify_full()

    # -- les objets ------------------------------------------------------------------------------
    def T(self, f, name=None, nom=None):
        """The Toeplitz operator T_{f,p} with symbol f (Sage expression, or matrix if E is given);
        name: displayed name of the symbol (e.g. name="ζ"), defined on a separate line."""
        return OperateurToeplitz(self, f, nom if nom is not None else name)

    def bergman(self, K=3):
        """P_p(x_0, x_0) = Σ_{k ≤ K} b_k p^{n-k} + O(p^{n-K-1})."""
        K = _ordre(K)
        self._dev(2 * K)                 # le développement à l'ordre maximal, calculé une seule fois
        b = [self._b(k) for k in range(K + 1)]
        return Formule(_GAUCHE_BERGMAN, _serie_en_p(b, self.n), b)

    def bergman_rescale(self, R=4):
        """
        The Bergman kernel near x_0, at scale 1/√p:
        p^{-n} κ^{1/2}(z/√p) P_p(z/√p, w/√p) κ^{1/2}(w/√p) = P(z,w) Σ_{r ≤ R} J_r(z,w) p^{-r/2} + O(p^{-(R+1)/2}),
        in the unitary frame e^{pφ/2} e_L^p, where e_L is the holomorphic frame with |e_L|² = e^{-φ}
        (φ as given: its pluriharmonic part, if any, is taken into account; see _phase).
        """
        R = _ordre(R, "R")
        J = self._dans_le_repere_de_phi([self._en_sage(x) for x in self._dev(R).bergman_rescale(R)], R)
        return _formule_rescale(self, ("P_p", "P_p"), "J", J, R)

    def _phase(self, R):
        """
        Le paquet calcule les noyaux hors de la diagonale dans le repère e^{pφ°/2} e°^p, où φ° est φ
        privé de sa partie pluriharmonique h + h̄ (h holomorphe, sans terme constant) et |e°|² = e^{-φ°}.
        Le repère de φ est e_L = e^{-h} e°, et  e^{pφ/2} e_L^p = e^{p(h̄ − h)/2} e^{pφ°/2} e°^p.
        Dans ce repère, le noyau K(Z, W) est multiplié par e^{p(h − h̄)(Z)/2} e^{-p(h − h̄)(W)/2} ;
        à l'échelle Z/√p, p h_d(Z/√p) = t^{d-2} h_d(Z) (t = 1/√p, h_d de degré d), d'où le facteur
            exp( ½ Σ_d t^{d-2} [h_d(z) − h̄_d(z̄) − h_d(w) + h̄_d(w̄)] ) = Σ_r c_r t^r,
        dont on renvoie [c_0, …, c_R] (expressions de Sage en z, z̄, w, w̄).  Un terme h_d de degré
        1 ou 2 donnerait t^{-1} ou un facteur d'ordre 1 qui n'est pas un polynôme : le noyau n'a
        alors pas de développement de cette forme, et l'on refuse.
        """
        from sage.all import SR, exp, taylor
        t = SR.var("t_phase")
        ws = tuple(SR.var(f"w{i+1}", latex_name=f"w_{{{i+1}}}") for i in range(self.n))
        wbs = tuple(SR.var(f"wb{i+1}", latex_name=f"\\bar{{w}}_{{{i+1}}}") for i in range(self.n))
        J = self._jet_sage(self.phi, R + 2)
        zero = lambda vs: {v: 0 for v in vs}
        c0 = J.subs(zero(self.z + self.zb))
        hol = (J.subs(zero(self.zb)) - c0).subs({v: t * v for v in self.z}).expand()      # Σ t^d h_d(z)
        anti = (J.subs(zero(self.z)) - c0).subs({v: t * v for v in self.zb}).expand()     # Σ t^d h̄_d(z̄)
        for d in (1, 2):
            if not (bool(hol.coefficient(t, d) == 0) and bool(anti.coefficient(t, d) == 0)):
                raise ValueError(f"φ has a pluriharmonic part of degree {d} (terms in z only or z̄ only): the kernel "
                                 "off the diagonal, in the frame of φ, has no expansion of this form; remove these "
                                 "terms (a change of holomorphic frame, which does not change the metric)")
        if bool(hol == 0) and bool(anti == 0):
            return [SR(1)] + [SR(0)] * R
        a_w = {**{z: w for z, w in zip(self.z, ws)}, **{zb: wb for zb, wb in zip(self.zb, wbs)}}
        expo = ((hol - anti - hol.subs(a_w) + anti.subs(a_w)) / (2 * t ** 2)).expand()
        serie = taylor(exp(expo), t, 0, R).expand()
        return [serie.coefficient(t, r) for r in range(R + 1)]

    def _dans_le_repere_de_phi(self, coefs, R):
        """[K_0, …, K_R] (développement en t = 1/√p) multiplié par le facteur de phase de _phase."""
        c = self._phase(R)
        if all(bool(x == 0) for x in c[1:]):
            return coefs
        res = []
        for r in range(R + 1):
            s = coefs[r]                                       # c_0 = 1
            for a in range(1, r + 1):
                s = s + c[a] * coefs[r - a]
            res.append(s.apply_map(lambda x: x.expand()) if hasattr(s, "nrows") else s.expand())
        return res

    def commutateur(self, f, g, K=2, degre=2):
        """[T_{f,p}, T_{g,p}] = Σ_{1 ≤ j ≤ K} p^{-j} T_{D_j,p} + O(p^{-K-1}), D_j = C_j(f,g) − C_j(g,f).
        f, g: symbols, or operators T(f), T(g) of this manifold."""
        A = f if isinstance(f, OperateurToeplitz) else self.T(f)
        B = g if isinstance(g, OperateurToeplitz) else self.T(g)
        return A.commutateur(B, K, degre)

    # -- English names (the same methods; commutator is written out because a keyword changes) ---------
    def commutator(self, f, g, K=2, degree=2):
        """[T_{f,p}, T_{g,p}] = Σ_{1 ≤ j ≤ K} p^{-j} T_{D_j,p} + O(p^{-K-1}), D_j = C_j(f,g) − C_j(g,f),
        followed by the Poisson bracket {f,g} and the check D_1 = −i{f,g}."""
        return self.commutateur(f, g, K, degree)

    bergman_rescaled = bergman_rescale
    metric = metrique
    scalar_curvature = courbure_scalaire


# =============================================================================================
#  3. Opérateurs de Toeplitz : T(f), T(f) T(g), [T(f), T(g)]
# =============================================================================================
class OperateurToeplitz:
    """
    The Toeplitz operator T_{f,p} = P_p f P_p on the manifold X (English name: ToeplitzOperator).
        T(f) + T(g) = T(f + g),  c * T(f) = T(c f)      (linearity)
        T(f) * T(g)              the product, expanded as Σ_j p^{-j} T_{C_j(f,g),p}
        T(f).kernel(K=3)         T_{f,p}(x_0,x_0) = Σ_k b_{k,f} p^{n-k}
        T(f).kernel_rescaled(R)  the kernel near x_0 at scale 1/√p: P(z,w) Σ_r Q_r(f)(z,w) p^{-r/2}
        T(f).commutator(T(g))    [T_f, T_g]
    French names (still valid): noyau, noyau_rescale, commutateur.
    """

    def __init__(self, X, f, nom=None):
        from sage.all import SR
        if isinstance(f, (OperateurToeplitz, ProduitToeplitz)):
            raise TypeError("T(f): f must be a function (a symbol), not an operator")
        _verifier_symbole(X, f)
        self.X = X
        self.f = f if _est_matrice(f) else SR(f)
        self.nom = nom

    def _indice(self, defaut="f"):
        """Indice (LaTeX, texte) de T, et lignes de définition (voir _nommer)."""
        return _indice_operateur(self, defaut)

    def __repr__(self):
        return f"T_{{{self._indice()[0][1]},p}}"

    def _latex_(self):
        return rf"T_{{{self._indice()[0][0]},p}}"

    # -- linéarité : T(f) ± T(g) = T(f ± g), c·T(f) = T(c f), T(f) + c = T(f + c) (T(c) = c·Id) ---------
    def _scalaire(self, c):
        """c est-il un scalaire (nombre, constante, paramètre), et non une fonction de z, z̄ ?"""
        from sage.all import SR
        if isinstance(c, (OperateurToeplitz, ProduitToeplitz, list, tuple)) or hasattr(c, "nrows"):
            return False
        coords = {str(v) for v in self.X.z + self.X.zb}
        return not any(str(v) in coords for v in SR(c).variables())

    def _symbole_de(self, autre, operation):
        """Le symbole de autre (un opérateur de la même variété, ou un scalaire c, qui vaut T(c))."""
        if isinstance(autre, OperateurToeplitz):
            self._meme_variete(autre)
            return autre.f
        if self._scalaire(autre):
            return autre
        raise TypeError(f"T(f) {operation} …: write T(f) {operation} T(g) for a function g "
                        "(a function g alone is ambiguous)")

    def __add__(self, autre):
        return OperateurToeplitz(self.X, self.f + self._symbole_de(autre, "+"))

    def __radd__(self, autre):
        return OperateurToeplitz(self.X, self._symbole_de(autre, "+") + self.f)

    def __sub__(self, autre):
        return OperateurToeplitz(self.X, self.f - self._symbole_de(autre, "-"))

    def __rsub__(self, autre):
        return OperateurToeplitz(self.X, self._symbole_de(autre, "-") - self.f)

    def __neg__(self):
        return OperateurToeplitz(self.X, -self.f)

    def __rmul__(self, c):
        if not self._scalaire(c):
            raise TypeError("c * T(f): c must be a scalar; for a function g, write T(g) * T(f)")
        return OperateurToeplitz(self.X, c * self.f)

    def _meme_variete(self, autre):
        """Deux opérateurs ne se combinent que s'ils sont sur la même variété (le même objet X)."""
        if autre.X is not self.X:
            raise ValueError("these two Toeplitz operators belong to different manifolds")

    def __mul__(self, autre):
        if isinstance(autre, OperateurToeplitz):
            self._meme_variete(autre)
            return ProduitToeplitz(self, autre)
        if isinstance(autre, ProduitToeplitz):
            raise TypeError("products of three Toeplitz operators are not implemented (only T(f) * T(g))")
        if not self._scalaire(autre):
            # T(f) * g n'est PAS T(f g) (g n'est pas un opérateur) : on refuse plutôt que de se tromper
            raise TypeError("T(f) * g: g must be a scalar; for a function g, write T(f) * T(g)")
        return OperateurToeplitz(self.X, self.f * autre)

    def __pow__(self, k):
        # T(f)^2 = T(f) * T(f) ; d'autres puissances demanderaient des produits de trois opérateurs
        if k == 1:
            return self
        if k == 2:
            return ProduitToeplitz(self, self)
        raise TypeError("T(f)^k: only k = 1 or 2 (products of two Toeplitz operators)")

    def __truediv__(self, c):
        if not self._scalaire(c):
            raise TypeError("T(f) / c: c must be a scalar")
        return OperateurToeplitz(self.X, self.f / c)

    def noyau(self, K=3):
        """T_{f,p}(x_0, x_0) = Σ_{k ≤ K} b_{k,f} p^{n-k} + O(p^{n-K-1})."""
        K = _ordre(K)
        self.X._dev(2 * K, (self.f,))    # le développement à l'ordre maximal, calculé une seule fois
        b = [self.X._bf(self.f, k) for k in range(K + 1)]
        i, defs = self._indice()
        return Formule(_gauche_noyau_toeplitz(i), _serie_en_p(b, self.X.n), b, defs)

    def noyau_rescale(self, R=4):
        """
        The kernel of T_{f,p} near x_0, at scale 1/√p:
        p^{-n} κ^{1/2}(z/√p) T_{f,p}(z/√p, w/√p) κ^{1/2}(w/√p) = P(z,w) Σ_{r ≤ R} Q_r(f)(z,w) p^{-r/2} + O(…),
        in the unitary frame e^{pφ/2} e_L^p of the frame with |e_L|² = e^{-φ} (as for X.bergman_rescaled).
        """
        R = _ordre(R, "R")
        X = self.X
        Q = X._dans_le_repere_de_phi(
            [X._en_sage(x) for x in X._dev(R, (self.f,)).toeplitz_rescale(X._jet(self.f, R), R)], R)
        i, defs = self._indice()
        return _formule_rescale(X, (rf"T_{{{i[0]},p}}", f"T_{{{i[1]},p}}"), "Q", Q, R, defs)

    def commutateur(self, autre, K=2, degre=2):
        """[T_f, T_g] (autre = T_g), expanded, with the Poisson bracket and the check D_1 = −i{f,g}."""
        if not isinstance(autre, OperateurToeplitz):
            raise TypeError("T(f).commutator(T(g)): the argument must be an operator T(g)")
        return Commutateur(self, autre, K, degre)

    # -- English names (the same methods; commutator is written out because a keyword changes) ---------
    kernel = noyau
    kernel_rescaled = noyau_rescale

    def commutator(self, other, K=2, degree=2):
        """[T_f, T_g], expanded, with the Poisson bracket and the check D_1 = −i{f,g}."""
        return self.commutateur(other, K, degree)


class ProduitToeplitz:
    """
    The product T_{f,p} T_{g,p} (English name: ToeplitzProduct).  Displayed, it gives its expansion
    Σ_j p^{-j} T_{C_j,p} (K = 2, jets of degree 2); for other orders: .expansion(K, degree).
    .kernel(K): the kernel on the diagonal, (T_f T_g)(x_0, x_0) = Σ_k b_{k,f,g} p^{n-k}.
    French names (still valid): developpement(K, degre), noyau.
    """

    def __init__(self, A, B):
        self.A, self.B = A, B

    def __mul__(self, autre):
        raise TypeError("a product T(f) * T(g) cannot be multiplied further (products of three operators, "
                        "and multiples of a product, are not implemented)")

    __rmul__ = __mul__

    def developpement(self, K=2, degre=2):
        """T_{f,p} T_{g,p} = Σ_{j ≤ K} p^{-j} T_{C_j(f,g),p} + O(p^{-K-1}), then the C_j up to degree `degre`."""
        K, degre = _ordre(K), _ordre(degre, "degree")
        X = self.A.X
        X._dev(2 * K + degre, (self.A.f, self.B.f))   # l'ordre maximal, calculé une seule fois
        C = [X._C(self.A.f, self.B.f, j, degre) for j in range(K + 1)]
        (i, j), defs = _indices_deux(self.A, self.B)
        return Formule(_gauche_produit(i, j), _somme_toeplitz("C", range(K + 1), K), C,
                       defs + _lignes_jets("C", range(K + 1), C, degre))

    def noyau(self, K=3):
        """(T_{f,p} T_{g,p})(x_0, x_0) = Σ_{k ≤ K} b_{k,f,g} p^{n-k} + O(p^{n-K-1})."""
        X = self.A.X
        K = _ordre(K)
        X._dev(2 * K, (self.A.f, self.B.f))           # l'ordre maximal, calculé une seule fois
        b = [X._bfg(self.A.f, self.B.f, k) for k in range(K + 1)]
        (i, j), defs = _indices_deux(self.A, self.B)
        return Formule(_gauche_composition(i, j), _serie_en_p(b, X.n), b, defs)

    # -- English names (expansion is written out because a keyword changes) -------------------------
    def expansion(self, K=2, degree=2):
        """T_{f,p} T_{g,p} = Σ_{j ≤ K} p^{-j} T_{C_j(f,g),p} + O(p^{-K-1}), then the C_j up to degree `degree`."""
        return self.developpement(K, degree)

    kernel = noyau

    def _formule(self):
        """Le développement par défaut (K = 2, degré 2), calculé à la première demande puis gardé :
        un notebook demande souvent à la fois __repr__ et _latex_."""
        if getattr(self, "_cache", None) is None:
            self._cache = self.developpement()
        return self._cache

    def __repr__(self):
        return repr(self._formule())

    def _latex_(self):
        return self._formule()._latex_()


class Commutateur:
    """
    [T_{f,p}, T_{g,p}] = Σ_{1 ≤ j ≤ K} p^{-j} T_{D_j,p} + O(p^{-K-1}),  D_j = C_j(f,g) − C_j(g,f),
    followed by the Poisson bracket {f, g} (computed by Sage from φ) (English name: Commutator).
    .check(): True if D_1 = −i{f,g} up to the requested degree (quantum-classical correspondence).
    Matrix symbols (bundle E): the expansion starts with T_{D_0,p}, D_0 = [f, g], if f and g do not
    commute; there is no Poisson bracket line and no check (D_1 then involves covariant derivatives).
    French names (still valid): verifier, formule.
    """

    def __init__(self, A, B, K=2, degre=2):
        # (Contrairement à ProduitToeplitz, tout est calculé ici, dès la création.)
        A._meme_variete(B)
        self.A, self.B = A, B
        self.K, self.degre = _ordre(K, "K", 1), _ordre(degre, "degree")
        X = A.X
        X._dev(2 * self.K + self.degre, (A.f, B.f))     # l'ordre maximal, calculé une seule fois
        self.matriciel = _est_matrice(A.f) or _est_matrice(B.f)
        D = [_developper(X._C(A.f, B.f, j, self.degre) - X._C(B.f, A.f, j, self.degre))
             for j in range(0, self.K + 1)]
        # D_0 = fg − gf : nul pour des symboles scalaires ; pour des matrices, gardé s'il est non nul
        self.D0 = D[0] if self.matriciel and not _est_nul(D[0]) else None
        self.D = D[1:]
        if self.matriciel:
            self._crochet_brut = self.crochet = None
        else:
            self._crochet_brut = X._poisson_brut(A.f, B.f)  # forme brute (vérification)
            self.crochet = _simplifier(self._crochet_brut)   # forme lisible (affichage), du même calcul
        self.bracket = self.crochet                         # nom anglais

    def verifier(self):
        """D_1 = −i{f,g} (Taylor expansion up to the requested degree); scalar symbols only."""
        from sage.all import I, taylor
        if self.matriciel:
            raise ValueError("check(): D_1 = −i{f,g} is checked for scalar symbols only")
        if getattr(self, "_verifie", None) is None:          # calculé une fois, puis gardé
            X = self.A.X
            cible = taylor(-I * self._crochet_brut, *[(v, 0) for v in X.z + X.zb], self.degre)
            self._verifie = _est_nul(_developper(self.D[0] - cible))
        return self._verifie

    def formule(self):
        """The displayed formula: expansion, D_j, Poisson bracket and the check D_1 = −i{f,g}."""
        from sage.all import latex
        if getattr(self, "_cache", None) is not None:
            return self._cache
        (i, j), defs = _indices_deux(self.A, self.B)
        debut = 0 if self.D0 is not None else 1
        valeurs = ([self.D0] if self.D0 is not None else []) + self.D
        lignes = _lignes_jets("D", range(debut, self.K + 1), valeurs, self.degre)
        if not self.matriciel:
            lignes.append((rf"\{{{i[0]},{j[0]}\}}", latex(self.crochet), f"{{{i[1]},{j[1]}}} = {self.crochet}"))
            lignes.append(("D_1", r"-i\{" + i[0] + "," + j[0] + r"\}" + (r" \;\checkmark" if self.verifier() else r" \;\text{(false!)}"),
                           f"D_1 = -i{{{i[1]},{j[1]}}} : {self.verifier()}"))
        self._cache = Formule((rf"\big[T_{{{i[0]},p}},\,T_{{{j[0]},p}}\big]", f"[T_{{{i[1]},p}}, T_{{{j[1]},p}}]"),
                              _somme_toeplitz("D", range(debut, self.K + 1), self.K), valeurs, defs + lignes)
        return self._cache

    # -- English names ------------------------------------------------------------------------------
    check = verifier
    formula = formule

    def __repr__(self):
        return repr(self.formule())

    def _latex_(self):
        return self.formule()._latex_()


# =============================================================================================
#  4. Quelques variétés toutes prêtes
# =============================================================================================
def _variete(phi, nom, nom_latex, L):
    """Kahler(phi) avec son nom (texte, LaTeX) et son fibré en droites L, couple (LaTeX, texte)."""
    X = Kahler(phi, nom=nom)
    X.nom_latex = nom_latex
    X._L = L
    return X


def CP(n=1):
    """ℂPⁿ with the Fubini–Study metric: φ = log(1 + π|z|²)."""
    from sage.all import log, pi
    z, zb = _variables_sage_n(_dimension(n))
    return _variete(log(1 + pi * sum(a * b for a, b in zip(z, zb))), f"CP^{n} (Fubini–Study)",
                    rf"\mathbb{{CP}}^{{{n}}}\ \text{{(Fubini–Study)}}", (r"L=\mathcal O(1)", "L = O(1)"))


def Plat(n=1):
    """ℂⁿ, or a torus ℂⁿ/Λ, with the flat metric: φ = π|z|² (Bargmann–Fock space) (English name: Flat)."""
    from sage.all import pi
    z, zb = _variables_sage_n(_dimension(n))
    return _variete(pi * sum(a * b for a, b in zip(z, zb)), f"flat C^{n}",
                    rf"\mathbb{{C}}^{{{n}}}\ \text{{(flat)}}", (r"L\ \text{trivial}", "L trivial"))


def Boule(n=1):
    """The unit ball (radius 1/√π) with the Bergman–Poincaré metric: φ = −log(1 − π|z|²) (English name: Ball)."""
    from sage.all import log, pi
    z, zb = _variables_sage_n(_dimension(n))
    return _variete(-log(1 - pi * sum(a * b for a, b in zip(z, zb))), f"ball B^{n} (Poincaré)",
                    rf"B^{{{n}}}\ \text{{(Poincaré ball)}}", (r"L\ \text{trivial}", "L trivial"))


# =============================================================================================
#  5. Mise en forme des formules (LaTeX et texte)
# =============================================================================================
# Chaque morceau de formule est un couple (LaTeX, texte).  Une ligne de définition (« C_1 = … »)
# est un triplet (membre de gauche en LaTeX, membre de droite en LaTeX, ligne en texte).
class Formule:
    """
    A formula « left-hand side = expansion », followed by optional lines (definitions of the
    symbols, coefficients C_j).  The two sides are pairs (LaTeX, text); each line is a triple
    (LaTeX left-hand side, LaTeX right-hand side, text).  Sage displays the formula in LaTeX
    through the method _latex_ (notebook with %display latex, or show(F)), and as text through
    __repr__.  F.coefficients, or F[k]: the coefficients (Sage expressions).
    """

    def __init__(self, gauche, membre, coefficients, lignes=()):
        self.gauche, self.membre, self.lignes = gauche, membre, list(lignes)
        self.coefficients = coefficients

    def _latex_(self):
        # Tableau array aligné à gauche : « gauche = développement », puis chaque ligne de définition
        # avec un retrait ; les longues sommes sont coupées (_couper), car MathJax ne coupe pas les
        # lignes lui-même.  « {} » en tête : une formule qui commence par « [ » (un commutateur) ne doit
        # pas être lue comme un argument optionnel.  \displaystyle : fractions en taille normale.
        d = r"\displaystyle "
        lignes = [d + r"{}" + self.gauche[0] + " = " + _couper(self.membre[0], d + r"\qquad ")]
        for gauche, droite, _ in self.lignes:
            lignes.append(d + r"\qquad " + gauche.strip() + " = " + _couper(droite.strip(), d + r"\qquad\qquad "))
        return r"\begin{array}{l}" + r" \\[6pt] ".join(lignes) + r"\end{array}"

    def __repr__(self):
        return "\n".join([f"{self.gauche[1]} = {self.membre[1]}"] + ["  " + l[2] for l in self.lignes])

    def __getitem__(self, k):
        return self.coefficients[k]


# -- membres de gauche ---------------------------------------------------------------------------
_GAUCHE_BERGMAN = (r"P_p(x_0,x_0)", "P_p(x0,x0)")


def _gauche_noyau_toeplitz(i):
    """T_{f,p}(x_0,x_0), où i = indice (LaTeX, texte) de T."""
    return rf"T_{{{i[0]},p}}(x_0,x_0)", f"T_{{{i[1]},p}}(x0,x0)"


def _gauche_composition(i, j):
    """(T_{f,p} T_{g,p})(x_0,x_0)."""
    return (rf"\big(T_{{{i[0]},p}}\,T_{{{j[0]},p}}\big)(x_0,x_0)", f"(T_{{{i[1]},p}} T_{{{j[1]},p}})(x0,x0)")


def _gauche_produit(i, j):
    """T_{f,p} T_{g,p}."""
    return rf"T_{{{i[0]},p}}\,T_{{{j[0]},p}}", f"T_{{{i[1]},p}} T_{{{j[1]},p}}"


# -- puissances de p et sommes -------------------------------------------------------------------
def _puissance_p(e):
    """
    Couple (LaTeX, texte) de p^e, pour un exposant e entier ou demi-entier (Fraction(-3, 2)) :
    ("", "") si e = 0, ("p", "p") si e = 1, sinon par ex. ("p^{-2}", "p^-2"), ("p^{-3/2}", "p^-3/2").
    (str(Fraction(-3, 2)) est « -3/2 », str(Fraction(-2)) est « -2 ».)
    """
    e = Fraction(e)
    if e == 0:
        return "", ""
    if e == 1:
        return "p", "p"
    return f"p^{{{e}}}", f"p^{e}"


def _grand_O(e):
    """Couple (LaTeX, texte) de O(p^e) ; O(1) si e = 0."""
    tex, txt = _puissance_p(e)
    return f"O({tex or 1})", f"O({txt or 1})"


def _est_nul(c):
    return bool(c.is_zero()) if hasattr(c, "is_zero") else c == 0


def _developper(c):
    """c développé (expand) ; une matrice, coefficient par coefficient."""
    return c.apply_map(lambda x: x.expand()) if hasattr(c, "nrows") else c.expand()


def _serie_en_p(coefs, n):
    """Couple (LaTeX, texte) de Σ_k coefs[k] p^{n-k} + O(p^{n-K-1}) : k croissants, termes nuls omis."""
    from sage.all import latex, SR
    morceaux = []                                     # couples (LaTeX, texte) des termes non nuls
    for k, c in enumerate(coefs):
        if _est_nul(c):
            continue
        e = n - k
        p_tex, p_txt = _puissance_p(e)
        matrice = hasattr(c, "nrows")
        tex, txt = latex(c), (str([list(l) for l in c]) if matrice else str(c))
        somme = not matrice and getattr(SR(c).operator(), "__name__", "") == "add_vararg"
        if e and not matrice and SR(c) in (1, -1):                 # 1·p -> p, −1·p -> −p
            tex = txt = "" if SR(c) == 1 else "-"
        elif e and somme:
            tex, txt = rf"\left({tex}\right)", f"({txt})"
        sep = (r"\," if tex not in ("", "-") else "", "·" if txt not in ("", "-") else "")
        morceaux.append((tex + (sep[0] + p_tex if e else ""), txt + (sep[1] + p_txt if e else "")))
    o = _grand_O(n - len(coefs))
    res = []
    for r in (0, 1):                                  # r = 0 : LaTeX, r = 1 : texte
        s = ""
        for m in morceaux:
            m = m[r]
            s += (m if not s else (f" - {m[1:]}" if m.startswith("-") else f" + {m}"))
        res.append(f"{s} + {o[r]}" if s else o[r])
    return tuple(res)


def _somme_toeplitz(lettre, indices, K):
    """Couple (LaTeX, texte) de Σ_j p^{-j} T_{L_j,p} + O(p^{-K-1})  (L = lettre, j dans indices)."""
    tex, txt = [], []
    for j in indices:
        pt, px = _puissance_p(-j)
        tex.append((pt + r"\," if j else "") + rf"T_{{{lettre}_{j},p}}")
        txt.append((px + " " if j else "") + f"T_{{{lettre}_{j},p}}")
    o = _grand_O(-(K + 1))
    return " + ".join(tex) + " + " + o[0], " + ".join(txt) + " + " + o[1]


# -- noms des symboles et lignes de définition -----------------------------------------------------
def _nommer(couples):
    """
    Pour chaque (symbole, nom) : le couple (LaTeX, texte) à mettre en indice de T, et la liste des
    lignes de définition.  Un symbole court est écrit tel quel (T_{z_1\\bar z_1,p}) ; un symbole
    long (fraction, matrice…) est remplacé par son nom, défini sur une ligne à part.
    """
    from sage.all import latex, SR
    indices, definitions = [], []
    for f, nom in couples:
        court = not hasattr(f, "nrows") and len(latex(SR(f))) <= 24 and r"\frac" not in latex(SR(f))
        if court:
            indices.append((latex(SR(f)), str(f)))
        else:
            indices.append((nom, nom))
            definitions.append((nom, latex(f), f"{nom} = {f}"))
    return indices, definitions


def _indice_operateur(op, defaut):
    """Indice de T_{f,p} : le nom donné (avec sa définition), sinon le symbole s'il est court (voir _nommer)."""
    from sage.all import latex
    if op.nom is not None:
        return (op.nom, op.nom), [(op.nom, latex(op.f), f"{op.nom} = {op.f}")]
    (i,), defs = _nommer([(op.f, defaut)])
    return i, defs


def _indices_deux(A, B):
    """Indices de T_f et T_g dans un produit ou un commutateur, et leurs lignes de définition."""
    i, da = _indice_operateur(A, "f")
    j, db = _indice_operateur(B, "g")
    return (i, j), da + db


def _lignes_jets(lettre, indices, valeurs, degre):
    """Lignes « L_j = … + O(|z|^{d+1}) » (ou « L_j(x_0) = … » si degre = 0)."""
    from sage.all import latex
    o = (rf"O(|z|^{{{degre + 1}}})", f"O(|z|^{degre + 1})")     # reste du développement de Taylor
    lignes = []
    for j, v in zip(indices, valeurs):
        if degre == 0:
            lignes.append((rf"{lettre}_{j}(x_0)", latex(v), f"{lettre}_{j}(x0) = {v}"))
        elif _est_nul(v):          # jet nul : « O(|z|^{d+1}) » et non « 0 + O(|z|^{d+1}) »
            lignes.append((f"{lettre}_{j}", o[0], f"{lettre}_{j} = {o[1]}"))
        else:
            lignes.append((f"{lettre}_{j}", f"{latex(v)} + {o[0]}", f"{lettre}_{j} = {v} + {o[1]}"))
    return lignes


def _formule_rescale(X, noyau, lettre, valeurs, R, defs=()):
    """
    Formule  p^{-n} κ^{1/2}(z/√p) K_p(z/√p, w/√p) κ^{1/2}(w/√p) = P(z,w) [X_0 + X_1 p^{-1/2} + …] + O(p^{-(R+1)/2}),
    puis les X_r non nuls et la définition de P (noyau du modèle de Bargmann–Fock).
    noyau = (LaTeX, texte) du nom du noyau (P_p, T_{f,p}) ; lettre = "J" ou "Q".
    """
    from sage.all import latex
    n = X.n
    z = "z" if n == 1 else r"\mathbf z"
    w = "w" if n == 1 else r"\mathbf w"
    pn = _puissance_p(-n)
    gauche = (rf"{pn[0]}\,\kappa^{{1/2}}\big(\tfrac{{{z}}}{{\sqrt p}}\big)\,{noyau[0]}\big(\tfrac{{{z}}}{{\sqrt p}},\tfrac{{{w}}}{{\sqrt p}}\big)"
              rf"\,\kappa^{{1/2}}\big(\tfrac{{{w}}}{{\sqrt p}}\big)",
              f"{pn[1]} κ^1/2(z/√p) {noyau[1]}(z/√p, w/√p) κ^1/2(w/√p)")

    def puissance(r):                                  # p^{-r/2}, précédé d'une espace
        if r == 0:
            return "", ""
        tex, txt = _puissance_p(Fraction(-r, 2))
        return r"\," + tex, " " + txt

    non_nuls = [r for r, v in enumerate(valeurs) if not _est_nul(v)]
    tex = " + ".join(rf"{lettre}_{r}" + puissance(r)[0] for r in non_nuls) or "0"
    txt = " + ".join(f"{lettre}_{r}" + puissance(r)[1] for r in non_nuls) or "0"
    o = _grand_O(Fraction(-(R + 1), 2))
    membre = (rf"P(z,w)\,\big[{tex}\big] + {o[0]}", f"P(z,w) [{txt}] + {o[1]}")
    lignes = list(defs) + [(f"{lettre}_{r}", latex(valeurs[r]), f"{lettre}_{r} = {valeurs[r]}") for r in non_nuls]
    # P écrit avec les mêmes variables z_i, w_i que les coefficients X_r
    somme = " + ".join(rf"|z_{i}|^2 + |w_{i}|^2 - 2 z_{i}\bar w_{i}" for i in range(1, n + 1))
    somme_txt = " + ".join(f"|z{i}|² + |w{i}|² - 2 z{i} wb{i}" for i in range(1, n + 1))
    lignes.append(("P(z,w)", rf"e^{{-\frac{{\pi}}{{2}}\left({somme}\right)}}", f"P(z,w) = exp(-π/2 ({somme_txt}))"))
    return Formule(gauche, membre, valeurs, lignes)


# -- simplification ------------------------------------------------------------------------------
def _simplifier(e):
    """
    Forme lisible d'une expression rationnelle : simplifiée, puis factorisée quand Sage y arrive.
    Ce résultat ne sert qu'à l'affichage ; les vérifications utilisent les expressions brutes.
    La factorisation de Sage (pynac, g_factor) peut planter (erreur de segmentation, selon le
    processus) sur un polynôme à coefficients dans Q(i) : on ne factorise donc qu'une expression sans i,
    en écrivant e = u·P avec u = 1 ou i et P sans i ; sinon, on garde la forme simplifiée.  La forme
    factorisée n'est gardée que si elle est égale à e (test exact pour des fractions rationnelles).
    """
    from sage.all import SR, I
    if hasattr(e, "nrows"):                              # une matrice (fibré E) : terme à terme
        return e.apply_map(_simplifier)
    e = SR(e).simplify_rational()
    for u in (1, I):
        P = e if u == 1 else (e / u).simplify_rational()
        if not P.has(I):
            break
    else:
        return e
    try:
        f = u * P.factor()
        if bool((f - e).simplify_rational() == 0):
            return f
    except Exception:
        pass
    return e


# -- découpage des longues formules (LaTeX) ------------------------------------------------------
def _termes(s):
    """Découpe le LaTeX d'une somme en ses termes de premier niveau (coupures avant « + » et « - »
    hors des accolades et des parenthèses \\left( … \\right))."""
    termes, courant, profondeur, i = [], "", 0, 0
    while i < len(s):
        if s.startswith(r"\left", i) or s[i] == "{":
            profondeur += 1
        elif s.startswith(r"\right", i) or s[i] == "}":
            profondeur -= 1
        if profondeur == 0 and (s.startswith(" + ", i) or s.startswith(" - ", i)) and courant.strip():
            termes.append(courant)
            courant = s[i + 1]                       # le signe commence le terme suivant
            i += 3
            continue
        courant += s[i]
        i += 1
    termes.append(courant)
    return [x.strip() for x in termes if x.strip()]


def _largeur(s):
    """Largeur visible approximative d'une formule LaTeX (sans les commandes ni les accolades)."""
    return len(re.sub(r"\\[a-zA-Z]+|[{}^_ ]", "", s))


def _couper(s, retrait, largeur=70):
    """Coupe une longue somme en lignes d'au plus `largeur` caractères visibles (tableau array)."""
    signe = lambda x: x if x[0] not in "+-" else x[0] + " " + x[1:].strip()     # « +6 » -> « + 6 »
    termes = _termes(s)
    lignes, courante = [], ""
    for x in termes:
        morceau = x if not courante else (" " + signe(x) if x[0] in "+-" else " + " + x)
        if courante and _largeur(courante + morceau) > largeur:
            lignes.append(courante)
            courante = signe(x) if x[0] in "+-" else "+ " + x
        else:
            courante += morceau
    lignes.append(courante)
    return (r" \\[4pt] " + retrait).join(lignes)


# =============================================================================================
#  6. Interface détaillée : comme DeveloppementKahler, mais avec des expressions de Sage
# =============================================================================================
class DeveloppementSage:
    """
    French name of SageExpansion (detailed interface; see SageExpansion for the English names).

    D = DeveloppementSage(n=1, ordre=K, degre_max=0, parametres=(), avec_i=False)
    D.potentiel(phi, HE=None); D.bergman(k), D.toeplitz(f, k), D.composition(f, g, k),
    D.produit(f, g, k, degre=0); D.developpement_bergman(K), developpement_toeplitz(f, K, nom),
    developpement_composition(f, g, K, noms), developpement_produit(f, g, K, degre, noms).
    Unlike Kahler, the orders are fixed in advance (ordre, degre_max), every parameter must be
    declared, and constants such as e or √2 are not recognised.
    """

    def __init__(self, n=1, ordre=4, degre_max=0, parametres=(), avec_i=False):
        from sage.all import SR
        self.M = modele_kahler(_dimension(n), parametres=list(parametres), avec_i=avec_i)
        self.ordre, self.degre_max = _ordre(ordre, "order"), _ordre(degre_max, "max_degree")
        self.z, self.zb = variables_sage(self.M)
        self.par = {nom: SR.var(nom) for nom in parametres}
        self.X = None

    def potentiel(self, phi, HE=None):
        """Sets φ (and possibly h^E); computes the expansion of ψ = φ − π|z|² to the useful degree."""
        M, R = self.M, 2 * self.ordre + self.degre_max
        psi = _psi_depuis_phi(M, phi, R)
        HEp = None if HE is None else [[depuis_sage(M, x, R) for x in ligne] for ligne in HE]
        self.X = DeveloppementKahler(M, psi, HE=HEp)      # vérifie ψ = O(|z|³), réel, …
        return self

    # -- contrôles ---------------------------------------------------------------------------
    def _verifier(self, k, degre=0):
        """Contrôle k et degre, et les convertit en entiers de Python (dans Sage, 2 est un Integer de Sage)."""
        k, degre = _ordre(k, "k"), _ordre(degre, "degree")
        if self.X is None:
            raise ValueError("give the potential first: D.potential(phi)")
        if k > self.ordre or degre > self.degre_max:
            raise ValueError(f"k = {k}, degree = {degre}: create D with order ≥ {k} and max_degree ≥ {degre} "
                             "(the potential was expanded only up to the necessary degree)")
        return k, degre

    def _symbole(self, f, R):
        """Symbole (expression de Sage, ou matrice/liste de listes d'expressions) -> jet de degré R."""
        return _jet_symbole(self.M, f, R)

    # -- calculs -----------------------------------------------------------------------------
    def bergman(self, k):
        """b_k(x_0): P_p(x_0, x_0) = Σ_k b_k p^{n-k}."""
        k, _ = self._verifier(k)
        return en_sage(self.M, self.X.bergman(k))

    def toeplitz(self, f, k):
        """b_{k,f}(x_0): T_{f,p}(x_0, x_0) = Σ_k b_{k,f} p^{n-k}."""
        k, _ = self._verifier(k)
        return en_sage(self.M, self.X.toeplitz(self._symbole(f, 2 * k), k))

    def composition(self, f, g, k):
        """b_{k,f,g}(x_0): (T_{f,p} T_{g,p})(x_0, x_0) = Σ_k b_{k,f,g} p^{n-k}."""
        k, _ = self._verifier(k)
        return en_sage(self.M, self.X.composition(self._symbole(f, 2 * k), self._symbole(g, 2 * k), k))

    def produit(self, f, g, k, degre=0):
        """C_k(f,g) at x_0 (degre = 0) or its Taylor expansion up to degree `degre`."""
        k, degre = self._verifier(k, degre)
        R = 2 * k + degre
        return en_sage(self.M, self.X.produit(self._symbole(f, R), self._symbole(g, R), k, degre=degre))

    # -- formules lisibles (affichage LaTeX) ---------------------------------------------------
    # Ces méthodes renvoient un objet Formule : dans un notebook avec « %display latex » (ou par
    # show(F)), il s'affiche comme la formule complète, par exemple
    #     T_{z_1 \bar z_1, p}(x_0, x_0) = \frac{1}{\pi} + \frac{1}{\pi} p^{-1} + O(p^{-3}) ;
    # sinon, en texte.  F.coefficients (ou F[k]) : la liste des coefficients (expressions de Sage).

    def _K(self, K):
        return self.ordre if K is None else _ordre(K)

    def developpement_bergman(self, K=None):
        """P_p(x_0, x_0) = Σ_{k ≤ K} b_k p^{n-k} + O(p^{n-K-1})."""
        b = [self.bergman(k) for k in range(self._K(K) + 1)]
        return Formule(_GAUCHE_BERGMAN, _serie_en_p(b, self.M.n), b)

    def developpement_toeplitz(self, f, K=None, nom="f"):
        """T_{f,p}(x_0, x_0) = Σ_{k ≤ K} b_{k,f} p^{n-k} + O(p^{n-K-1})."""
        b = [self.toeplitz(f, k) for k in range(self._K(K) + 1)]
        (i,), defs = _nommer([(f, nom)])
        return Formule(_gauche_noyau_toeplitz(i), _serie_en_p(b, self.M.n), b, defs)

    def developpement_composition(self, f, g, K=None, noms=("f", "g")):
        """(T_{f,p} T_{g,p})(x_0, x_0) = Σ_{k ≤ K} b_{k,f,g} p^{n-k} + O(p^{n-K-1})."""
        b = [self.composition(f, g, k) for k in range(self._K(K) + 1)]
        (i, j), defs = _nommer(list(zip((f, g), noms)))
        return Formule(_gauche_composition(i, j), _serie_en_p(b, self.M.n), b, defs)

    def developpement_produit(self, f, g, K=None, degre=None, noms=("f", "g")):
        """
        T_{f,p} T_{g,p} = Σ_{j ≤ K} p^{-j} T_{C_j(f,g),p} + O(p^{-K-1}), followed by the C_j: their values
        at x_0 (degre = 0) or their Taylor expansions up to degree `degre` (default: degre_max).
        """
        K = self._K(K)
        degre = self.degre_max if degre is None else operator.index(degre)
        C = [self.produit(f, g, j, degre=degre) for j in range(K + 1)]
        (i, j), defs = _nommer(list(zip((f, g), noms)))
        return Formule(_gauche_produit(i, j), _somme_toeplitz("C", range(K + 1), K), C,
                       defs + _lignes_jets("C", range(K + 1), C, degre))


class SageExpansion(DeveloppementSage):
    """
    Bergman and Toeplitz expansions for a potential written with Sage (detailed interface).

    D = SageExpansion(n=1, order=4, max_degree=0, parameters=(), with_i=False)
        n          : complex dimension;
        order      : maximal k for bergman, toeplitz, composition, product;
        max_degree : maximal degree of the jets of C_k requested from product(…, degree=d);
        parameters : names of free symbols (e.g. ["c"]); in Sage: D.par["c"];
        with_i     : True if the potential, the metric of E or the symbols contain the number i.
    D.potential(phi, HE=None): φ = π|z|² + ψ, a Sage expression (ψ alone is accepted too: a zero
        quadratic part is read as ψ, a quadratic part π|z|² as φ); HE: Gram matrix of E, optional.
    Methods (results: Sage expressions, matrices if HE is given):
        D.bergman(k), D.toeplitz(f, k), D.composition(f, g, k), D.product(f, g, k, degree=0);
        whole formulas: D.bergman_expansion(K), D.toeplitz_expansion(f, K, name),
        D.composition_expansion(f, g, K, names), D.product_expansion(f, g, K, degree, names).
    """

    def __init__(self, n=1, order=4, max_degree=0, parameters=(), with_i=False):
        super().__init__(n=n, ordre=order, degre_max=max_degree, parametres=parameters, avec_i=with_i)

    def potential(self, phi, HE=None):
        """Sets φ (and possibly h^E); returns D."""
        return self.potentiel(phi, HE)

    def product(self, f, g, k, degree=0):
        """C_k(f,g) at x_0 (degree = 0) or its Taylor expansion up to `degree`."""
        return self.produit(f, g, k, degree)

    def bergman_expansion(self, K=None):
        """P_p(x_0, x_0) = Σ_{k ≤ K} b_k p^{n-k} + O(p^{n-K-1}) (whole formula)."""
        return self.developpement_bergman(K)

    def toeplitz_expansion(self, f, K=None, name="f"):
        """T_{f,p}(x_0, x_0) = Σ_{k ≤ K} b_{k,f} p^{n-k} + O(p^{n-K-1}) (whole formula)."""
        return self.developpement_toeplitz(f, K, name)

    def composition_expansion(self, f, g, K=None, names=("f", "g")):
        """(T_{f,p} T_{g,p})(x_0, x_0) = Σ_{k ≤ K} b_{k,f,g} p^{n-k} + O(p^{n-K-1}) (whole formula)."""
        return self.developpement_composition(f, g, K, names)

    def product_expansion(self, f, g, K=None, degree=None, names=("f", "g")):
        """T_{f,p} T_{g,p} = Σ_{j ≤ K} p^{-j} T_{C_j(f,g),p} + O(p^{-K-1}), followed by the C_j."""
        return self.developpement_produit(f, g, K, degree, names)


# =============================================================================================
#  7. English names
# =============================================================================================
coordinates = coordonnees
sage_variables = variables_sage
from_sage = depuis_sage
to_sage = en_sage
Flat = Plat
Ball = Boule
ToeplitzOperator = OperateurToeplitz
ToeplitzProduct = ProduitToeplitz
Commutator = Commutateur
Formula = Formule


# Les noms publics : ce que donne « from kernelcalculus.sagemath import * » (noms anglais et
# français).  Sans cette liste, l'import * exporterait aussi les outils internes (operator, jet…).
__all__ = [
    "coordinates", "coordonnees", "Kahler", "CP", "Flat", "Plat", "Ball", "Boule",
    "ToeplitzOperator", "OperateurToeplitz", "ToeplitzProduct", "ProduitToeplitz",
    "Commutator", "Commutateur", "Formula", "Formule",
    "SageExpansion", "DeveloppementSage",
    "sage_variables", "variables_sage", "from_sage", "depuis_sage", "to_sage", "en_sage",
]
