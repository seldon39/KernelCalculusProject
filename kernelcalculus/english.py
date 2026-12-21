"""
english.py — the English names of the commands of kernelcalculus.

The package was written with French names (modele_kahler, DeveloppementKahler, …).  This module
provides the same commands under English names, with English documentation; the French names
keep working.  Everything below is exported by the package itself:

    from kernelcalculus import kahler_model, KahlerExpansion
    M = kahler_model(1)
    z, zb = M.z[0], M.zb[0]
    s = M.pi * z * zb
    X = KahlerExpansion(M, -s**2/2 + s**3/3 - s**4/4 + s**5/5)     # ℂP¹ : φ = log(1 + π|z|²)
    X.bergman(1), X.toeplitz(z * zb, 1), X.product(z, zb, 2)

Correspondence (English name = French name):
    Model = Modele                         kahler_model = modele_kahler
    KahlerExpansion = DeveloppementKahler  (methods bergman, toeplitz, composition, product = produit,
                                            bergman_rescaled = bergman_rescale,
                                            toeplitz_rescaled = toeplitz_rescale)
    kahler_bergman_coefficient = coefficient_bergman_kahler
    formal_bergman_coefficient = coefficient_bergman_formel
    to_sympy = en_sympy, to_latex = en_latex, sympy_variables = variables_sympy, jet = jet
    layers 0–2 (developer level): kernel_P, add_kernels, scale_kernel, apply_b, apply_bplus,
    multiply_z, multiply_zb, multiply_monomial, normal_form, expand, projection_PN, inverse_L_perp,
    adjoint_poly, compose, value_at_zero, Operator, z, zb, b, bp, monomial, apply,
    compute_all_J, compute_J, bergman_coefficient, kahler_operators, kahler_series, truncate,
    Q_toeplitz, Q_composition, product_jets, inverse_model, homogeneous_part.
The SageMath interface has its own English names (kernelcalculus.sagemath), and so does the
experimental module kernelcalculus.dimension_n (bergman_general = bergman_generale, …).
"""
from . import noyau as _nx
from . import operateurs as _op
from . import recurrence as _rec
from . import geometrie as _geo
from . import toeplitz as _tp
from . import affichage as _aff
from . import symboles as _sym
from .noyau import Modele as _Modele
from .developpement import DeveloppementKahler as _DeveloppementKahler


# ---------------------------------------------------------------------------------------------
#  Main commands (English documentation)
# ---------------------------------------------------------------------------------------------
class Model(_Modele):
    """
    The model at a point: dimension n, eigenvalues a_1..a_n of the curvature, and free symbols.

    Model(n=1, a=None, with_pi=False, parameters=(), inverses=(), conjugates=(), with_i=False)
        n          : complex dimension;
        a          : list of the a_i (integers, or pairs (p, q) for p/q);
        with_pi    : if True, the actual eigenvalue is a_i·π (Kähler case: a = [2], with_pi=True);
        parameters : names of free symbols, e.g. ['c'];
        inverses   : pairs (x, y) of parameter names with x·y = 1;
        conjugates : pairs (x, y) of complex conjugate parameters (y = x̄); the others are real;
        with_i     : if True, adds the parameter 'I' (the number i, I² = −1).
    Main attributes: M.n; M.z, M.zb, M.w, M.wb (the variables z_i, z̄_i, w_i, w̄_i); M.pi, M.ipi
    (π and 1/π); M.par['c'] (the parameter c); M.zero, M.one (0 and 1; French name M.un).
    Methods: M.normalize(p) (simplifies pi·ipi = 1, I² = −1), M.constant(c), M.P00().
    """

    def __init__(self, n=1, a=None, with_pi=False, parameters=(), inverses=(), conjugates=(),
                 with_i=False, **francais):
        # the French keywords (avec_pi, parametres, conjugues, avec_i) are still accepted
        super().__init__(n=n, a=a, avec_pi=francais.pop("avec_pi", with_pi),
                         parametres=francais.pop("parametres", parameters), inverses=inverses,
                         conjugues=francais.pop("conjugues", conjugates),
                         avec_i=francais.pop("avec_i", with_i), **francais)


def kahler_model(n=1, parameters=(), conjugates=(), with_i=False):
    """
    The Kähler model of dimension n (a_j = 2π), ready for a potential φ = π|z|² + ψ.
    parameters : names of free symbols (coefficients of the potential, of the symbols…);
    conjugates : pairs (x, y) of complex conjugate symbols (y = x̄);
    with_i     : adds the symbol 'I' (the number i).
    The names 't', 's', 'r' are reserved (internal variables).
    """
    return _geo.modele_kahler(n, parametres=parameters, conjugues=conjugates, avec_i=with_i)


def kahler_bergman_coefficient(M, psi, k):
    """b_k(x_0) for the potential φ = π|z|² + ψ (ψ = O(|z|³) real, given by its Taylor polynomial)."""
    return _geo.coefficient_bergman_kahler(M, psi, k)


def formal_bergman_coefficient(n, k):
    """
    b_k(x_0) as a universal polynomial in the coefficients a_{α β̄} of the potential in Kähler
    normal coordinates (k ≥ 1).  Returns (M, b_k, symbols).
    """
    from .formel import coefficient_bergman_formel
    return coefficient_bergman_formel(n, k)


class KahlerExpansion(_DeveloppementKahler):
    """
    Bergman and Berezin–Toeplitz expansions at the point x_0 = 0 of the coordinates.

    X = KahlerExpansion(M, psi, HE=None)
        M   : a model from kahler_model(n, …);
        psi : φ − π|z|² (Taylor polynomial in M.z, M.zb; real, O(|z|³));
        HE  : optional Gram matrix of an auxiliary bundle E in a holomorphic frame (q×q list of
              lists, HE(x_0) = I).
    Methods (results: polynomials in pi, ipi and the parameters, q×q matrices if HE is given):
        X.bergman(k)                  b_k(x_0)                P_p(x_0,x_0) = Σ_k b_k p^{n-k}
        X.toeplitz(f, k)              b_{k,f}(x_0)            T_{f,p}(x_0,x_0) = Σ_k b_{k,f} p^{n-k}
        X.composition(f, g, k)        b_{k,f,g}(x_0)          (T_f T_g)(x_0,x_0) = Σ_k b_{k,f,g} p^{n-k}
        X.product(f, g, k, degree=0)  C_k(f,g): its value at x_0, or its Taylor expansion up to
                                      `degree`, where T_f T_g = Σ_k p^{-k} T_{C_k(f,g)}
        X.bergman_rescaled(R)         [J_0, …, J_R]: the kernel near x_0 at scale 1/√p,
                                      p^{-n} κ^{1/2} P_p(Z/√p, Z'/√p) κ^{1/2} = P(Z,Z') Σ_r J_r p^{-r/2}
        X.toeplitz_rescaled(f, R)     [Q_0(f), …, Q_R(f)]: the same for T_{f,p}
    Symbols are polynomials in z, z̄ (their Taylor expansions at x_0); b_{k,f} uses f up to degree
    2k, the degree-d jet of C_k uses f, g up to degree 2k + d.
    """

    def bergman(self, k):
        """b_k(x_0): P_p(x_0, x_0) = Σ_k b_k p^{n-k}."""
        return super().bergman(k)

    def toeplitz(self, f, k):
        """b_{k,f}(x_0): T_{f,p}(x_0, x_0) = Σ_k b_{k,f} p^{n-k}."""
        return super().toeplitz(f, k)

    def composition(self, f, g, k):
        """b_{k,f,g}(x_0): (T_{f,p} T_{g,p})(x_0, x_0) = Σ_k b_{k,f,g} p^{n-k}."""
        return super().composition(f, g, k)

    def product(self, f, g, k, degree=0):
        """C_k(f,g) where T_{f,p} T_{g,p} = Σ_k p^{-k} T_{C_k(f,g),p}: value at x_0 (degree = 0), or
        Taylor expansion at x_0 up to `degree` (polynomial in z, z̄)."""
        return super().produit(f, g, k, degre=degree)

    def bergman_rescaled(self, R):
        """[J_0, …, J_R], polynomials in (z, z̄, w, w̄) (w = z'):
        p^{-n} κ^{1/2}(Z/√p) P_p(Z/√p, Z'/√p) κ^{1/2}(Z'/√p) = Σ_r J_r(Z,Z') P(Z,Z') p^{-r/2} + O(p^{-(R+1)/2}),
        P(Z,Z') = exp(−π/2 Σ_i (|z_i|² + |w_i|² − 2 z_i w̄_i)), κ the volume density; b_k = J_{2k}(0,0).
        Frame of L: the unitary frame e^{pφ°/2} e°^p, where φ° = π|z|² + ψ without its pluriharmonic
        part (the pluriharmonic terms of ψ are ignored); the sagemath interface (Kahler) converts to
        the frame of φ as given (wiki: Toeplitz, §2)."""
        return super().bergman_rescale(R)

    def toeplitz_rescaled(self, f, R):
        """[Q_0(f), …, Q_R(f)]: the same expansion for the kernel of T_{f,p}; Q_r(1) = J_r and
        b_{k,f} = Q_{2k}(f)(0,0).  Uses f up to degree R."""
        return super().toeplitz_rescale(f, R)


def to_sympy(M, p):
    """A result of the package (flint polynomial in pi, ipi, parameters, z, z̄…) as a SymPy expression."""
    return _aff.en_sympy(M, p)


def to_latex(M, p):
    """LaTeX string of a result (through SymPy)."""
    return _aff.en_latex(M, p)


def sympy_variables(M):
    """The SymPy symbols (z1, …, zn) and (zb1, …, zbn) of the model M."""
    return _sym.variables_sympy(M)


def jet(M, expr, degree):
    """
    Taylor expansion at 0 of the SymPy expression expr (written with z1, zb1, …), up to total
    degree `degree` in (z, z̄), as a polynomial of the model M.  Coefficients may contain integer
    powers of π, the number i (model with with_i=True) and the parameters of the model.
    """
    return _sym.jet(M, expr, degree)


# ---------------------------------------------------------------------------------------------
#  Developer level (layers 0–2): plain aliases of the French functions
# ---------------------------------------------------------------------------------------------
kernel_P = _nx.noyau_P
add_kernels = _nx.additionner
scale_kernel = _nx.multiplier_coef
apply_b = _nx.appliquer_b
apply_bplus = _nx.appliquer_bplus
multiply_z = _nx.multiplier_z
multiply_zb = _nx.multiplier_zb
multiply_monomial = _nx.multiplier_monome
normal_form = _nx.forme_normale
expand = _nx.developper
projection_PN = _nx.projection_PN
inverse_L_perp = _nx.inverse_L_perp
adjoint_poly = _nx.adjoint_poly
compose = _nx.composer
value_at_zero = _nx.valeur_en_zero

Operator = _op.Operateur
z, zb, b, bp = _op.z, _op.zb, _op.b, _op.bp
monomial = _op.monome
apply = _op.appliquer

compute_all_J = _rec.calculer_tous_J


def compute_J(M, r, O, method="mutualisee", methode=None):
    """J_r with F_r = J_r·P; method = "mutualisee" (pooled: default, fast) or "mots" (words: reference method)."""
    return _rec.calculer_J(M, r, O, methode=methode or method)


def bergman_coefficient(M, r, O, method="mutualisee", methode=None):
    """b_r for given operators O_j (dictionary {j: Operator}); method as in compute_J."""
    return _rec.coefficient_bergman(M, r, O, methode=methode or method)


kahler_operators = _geo.operateurs_kahler
kahler_series = _geo.series_kahler
truncate = _geo.tronquer

Q_toeplitz = _tp.Q_toeplitz
Q_composition = _tp.Q_composition
product_jets = _tp.jets_produit
inverse_model = _tp.inverse_modele
homogeneous_part = _tp.partie_de_degre
