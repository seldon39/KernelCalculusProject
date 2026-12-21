"""
kernelcalculus — exact symbolic computation of the coefficients of Bergman and Toeplitz kernels
by the method of Ma–Marinescu.

Recommended entry point:

    from kernelcalculus import kahler_model, KahlerExpansion
    M = kahler_model(1)                       # dimension 1
    z, zb = M.z[0], M.zb[0]
    psi = -(M.pi * z * zb)**2 / 2             # φ = π|z|² + ψ
    X = KahlerExpansion(M, psi)
    X.bergman(1), X.toeplitz(z * zb, 1), X.product(z, zb, 1)

In SageMath:  from kernelcalculus.sagemath import *   (Kahler, CP, X.T(f), X.commutator, …).

Organisation (from the most elementary to the most geometric; file names are French):
    noyau         layers 0–1: polynomial kernels, normal form, composition K[F, G]
    operateurs    operators written with z, z̄, b, b⁺
    recurrence    layer 2: formal spectral projector, J_r
    geometrie     layer 3: O_r of a Kähler potential, b_k (E trivial)
    matrices      matrix-valued kernels and operators (bundle E)
    fibre         O_r for L^p ⊗ E
    toeplitz      Toeplitz operators: b_{k,f}, b_{k,f,g}, C_k(f, g)
    developpement the class DeveloppementKahler (= KahlerExpansion), which gathers everything
    formel        universal formulas (symbolic coefficients)
    dimension_n   EXPERIMENTAL: b_k, b_{k,f}, C_k(f,g) in terms of the curvature in any dimension (graphs of
                  H. Xu); not imported here:  from kernelcalculus.dimension_n import bergman_general
    evaluation    EXPERIMENTAL: value of a displayed general formula on a manifold (used by F.evaluate)
    invariants_dim1  expression in terms of the curvature (dimension 1)
    kahler        O_2 written by hand (normal coordinates, book): a check
    affichage     conversion to SymPy / LaTeX
    symboles      symbols given by a SymPy formula -> Taylor expansion
    sagemath      SageMath interface (Sage expressions in and out)
    english       the English names of all the commands (except sagemath and dimension_n, which have their own)
(Details: wiki/Architecture.md.)

The commands have English names (kahler_model, KahlerExpansion, Model, to_sympy, …) and their
original French names (modele_kahler, DeveloppementKahler, Modele, en_sympy, …): both work.
Developer-level functions (layers 0–2) are available under English names too, e.g.
    from kernelcalculus import normal_form, compose, compute_all_J
"""

from .noyau import Modele
from .geometrie import modele_kahler, coefficient_bergman_kahler
from .developpement import DeveloppementKahler
from .formel import coefficient_bergman_formel
from .english import (Model, kahler_model, kahler_bergman_coefficient, formal_bergman_coefficient,
                      KahlerExpansion, to_sympy, to_latex, sympy_variables, jet,
                      kernel_P, add_kernels, scale_kernel, apply_b, apply_bplus, multiply_z,
                      multiply_zb, multiply_monomial, normal_form, expand, projection_PN,
                      inverse_L_perp, adjoint_poly, compose, value_at_zero, Operator, monomial,
                      compute_all_J, compute_J, bergman_coefficient, kahler_operators,
                      kahler_series, truncate, Q_toeplitz, Q_composition, product_jets,
                      inverse_model, homogeneous_part, apply, z, zb, b, bp)

# (The developer-level names imported above, kernel_P … homogeneous_part, are thus available as
#  kernelcalculus.normal_form, etc., but not through « import * »: see __all__ below.)

__version__ = "0.2.0"
# « from kernelcalculus import * » imports only the main commands (not z, b, expand… which could
# hide other names in a notebook)
__all__ = ["Model", "kahler_model", "kahler_bergman_coefficient", "KahlerExpansion",
           "formal_bergman_coefficient", "to_sympy", "to_latex", "sympy_variables", "jet",
           "Modele", "modele_kahler", "coefficient_bergman_kahler", "DeveloppementKahler",
           "coefficient_bergman_formel"]
