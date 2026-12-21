"""
kahler.py — opérateurs O_r du cas Kähler (ω = Θ, a_j = 2π, E trivial), n = 1.

Attention : malgré son nom, ce n'est PAS le module principal du cas kählérien (qui est
geometrie.py, avec developpement.py) : c'est seulement un CONTRÔLE, O_2 recopié du livre pour n = 1.

Source : Ma–Marinescu, Théorème 4.1.25 (formule (4.1.100)), avec R^E = 0.
Notation : K0 = < R^TX(∂_z, ∂_z̄) ∂_z , ∂_z̄ >   (forme C-bilinéaire de g^TX).
Alors  r^X = 8 K0   (dernière égalité de (4.1.110) pour n = 1).
Attention : K0 n'est PAS la courbure scalaire ρ = r^X/(4π) de la page « Formules
universelles » (convention de Z. Lu) ; on a ρ = 2 K0 / π.

Traduction de (4.1.100) avec ∇_{0,∂z} = -b/2, ∇_{0,∂z̄} = b⁺/2, Σ e_i⊗e_i = 2(∂z⊗∂z̄ + ∂z̄⊗∂z) :
  (1/3)<R(R,e_i)R,e_j> ∇_i∇_j   = (K0/3) [ z² b b + z z̄ (b b⁺ + b⁺ b) + z̄² b⁺ b⁺ ]
  (1/3)<R(R,e_k)e_k,e_j> ∇_j    = (2 K0/3) ( z̄ b⁺ - z b )
  (π/3)<R(z,z̄)R,e_j> ∇_j        = -(π K0/3) z z̄ ( z b + z̄ b⁺ )
  -r^X/6                         = -4 K0/3
Le coefficient π/3 du troisième terme est confirmé par (4.1.109) (terme -π/3 <R(z,z̄)z, ∂z̄_j> b_j).

Rôle dans le projet : ce fichier n'est pas utilisé par DeveloppementKahler.  Il donne O_2
écrit « à la main » d'après le livre (coordonnées normales géodésiques), et sert de contrôle
indépendant dans les tests (tests_couche2.py, tests_mutualisation.py, tests_cp1_torique.py).
O_2 est écrit avec les lettres z, z̄, b, b⁺ de operateurs.py : z(0), zb(0), b(0), bp(0)
désignent z_1, z̄_1, b_1, b_1⁺, et « * » est la composition (wiki, Notions de Python,
« Surcharge des opérateurs »).
"""
from .noyau import Modele
from .operateurs import z, zb, b, bp


def modele_kahler_dim1():
    """Modèle n = 1, a = 2π, avec le symbole de courbure 'K0'."""
    return Modele(n=1, a=[2], avec_pi=True, parametres=["K0"])


def operateurs_kahler_dim1(M):
    """Renvoie {2: O_2}  (O_1 = 0 dans ce cas, Théorème 4.1.25)."""
    K0, pi = M.par["K0"], M.pi
    Z, Zb, B, Bp = z(0), zb(0), b(0), bp(0)
    O2 = ((K0 / 3) * (Z * Z * B * B + Z * Zb * (B * Bp + Bp * B) + Zb * Zb * Bp * Bp)
          + (2 * K0 / 3) * (Zb * Bp - Z * B)
          - (pi * K0 / 3) * Z * Zb * (Z * B + Zb * Bp)
          - 4 * K0 / 3)
    return {2: O2}
