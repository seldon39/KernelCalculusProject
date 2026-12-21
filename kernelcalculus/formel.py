"""
formel.py — calcul FORMEL de b_k : le résultat est une formule valable pour toute
métrique kählérienne (E trivial), et non une valeur sur un exemple.

Principe
--------
En tout point x_0 d'une variété kählérienne, il existe des coordonnées holomorphes
(« coordonnées normales de Kähler », ou « K-coordonnées », cf. Z. Lu 2000) dans
lesquelles le potentiel s'écrit

        φ(u) = |u|² + Σ_{|α| ≥ 2, |β| ≥ 2}  a_{α β̄} u^α ū^β ,

avec a_{β ᾱ} = conj(a_{α β̄})  (φ est réel), la métrique étant g_{i j̄} = ∂_i ∂_j̄ φ
et ω = (i/2π) g_{i j̄} du_i ∧ dū_j (normalisation de Lu).
Il n'y a donc pas de termes de degré 3, ni de termes u^α ū^β avec |α| = 1 ou |β| = 1.

On prend TOUS les a_{α β̄} (jusqu'au degré 2k+2, le seul qui intervient dans b_k)
comme symboles, et on lance le calcul : b_k(x_0) sort comme un polynôme à
coefficients rationnels en ces symboles. C'est une formule universelle.

Pour interpréter : a_{α β̄} avec |α| = |β| = 2 donne la courbure
(R_{i j̄ k l̄}(x_0) = -∂_i ∂_j̄ ∂_k ∂_l̄ φ(0)), les degrés supérieurs donnent ses dérivées
covariantes (et des produits). En dimension 1, voir le module invariants_dim1.py pour
l'écriture en fonction de la courbure scalaire ρ et de ses dérivées.  (Wiki : page
« Formules universelles ».)

Le calcul se fait dans le modèle a = 2 (pas de π, voir geometrie.py) ; comme
F_{2k}(0,0)/P(0,0) ne dépend pas des coordonnées, b_k = J_{2k}(0,0).
(Ici φ = |u|² + … est directement écrit dans les coordonnées u du modèle interne de
geometrie.py : il n'y a ni π ni variable s, et pas de traduction à faire.)
"""

from itertools import product
from .noyau import Modele
from . import noyau as nx
from .geometrie import operateurs_kahler
from .recurrence import calculer_tous_J


def _nom(alpha, beta):
    """
    Nom du symbole a_{α β̄} : par ex. α = (2,), β = (3,) -> 'a2_3' (n = 1) ;
    α = (2, 0), β = (0, 2) -> 'a20_02' (n = 2).
    (map(str, alpha) transforme chaque entier en texte, "".join(…) colle les morceaux.)
    """
    return "a" + "".join(map(str, alpha)) + "_" + "".join(map(str, beta))


def multi_indices(n, degre):
    """Tous les multi-indices α ∈ N^n de longueur |α| = degre."""
    # product(range(degre + 1), repeat=n) énumère tous les n-uplets d'entiers entre 0 et degre
    # (wiki, Notions de Python, « Générateurs (yield) et itertools.product ») ; on garde ceux de somme degre.
    return [a for a in product(range(degre + 1), repeat=n) if sum(a) == degre]


def potentiel_normal_generique(n, degre_max):
    """
    Construit le modèle et le potentiel générique en K-coordonnées :
        ψ = Σ_{|α|,|β| ≥ 2, |α|+|β| ≤ degre_max}  a_{α β̄} u^α ū^β.
    Renvoie (M, psi, symboles) où symboles est la liste des (nom, α, β).
    Les symboles a_{α β̄} et a_{β ᾱ} (α ≠ β) sont déclarés conjugués ; a_{α ᾱ} est réel.
    """
    symboles = []
    # da = |α|, db = |β| : da ≥ 2, db ≥ 2 et da + db ≤ degre_max (donc da ≤ degre_max − 2)
    for da in range(2, degre_max - 1):
        for db in range(2, degre_max - da + 1):
            for alpha in multi_indices(n, da):
                for beta in multi_indices(n, db):
                    symboles.append((_nom(alpha, beta), alpha, beta))
    noms = [s[0] for s in symboles]
    # Un couple (a_{αβ̄}, a_{βᾱ}) par paire {α, β} avec α ≠ β : la comparaison (a, b) < (b, a)
    # (ordre lexicographique des tuples) ne retient qu'un des deux ordres.
    conjugues = [(_nom(a, b), _nom(b, a)) for (_, a, b) in symboles if (a, b) < (b, a)]
    # Le premier paramètre doit être "t" : c'est la variable de développement utilisée par
    # geometrie.operateurs_kahler (position 4n + 2).
    M = Modele(n=n, a=[2] * n, parametres=["t"] + noms, conjugues=conjugues)
    psi = M.zero
    for nom, alpha, beta in symboles:
        mono = M.un
        for i in range(n):
            mono = mono * M.z[i] ** alpha[i] * M.zb[i] ** beta[i]
        psi = psi + M.par[nom] * mono
    return M, psi, symboles


def coefficient_bergman_formel(n, k):
    """
    b_k(x_0) comme polynôme universel en les coefficients a_{α β̄} du potentiel en
    K-coordonnées (pour k ≥ 1). Renvoie (M, b_k, symboles).
    b_k dépend du potentiel jusqu'au degré 2k + 2 ; on calcule O_1, …, O_{2k}, puis
    J_{2k}, et b_k = J_{2k}(0,0).
    """
    M, psi, symboles = potentiel_normal_generique(n, 2 * k + 2)
    O = operateurs_kahler(M, psi, 2 * k)
    J = calculer_tous_J(M, 2 * k, O)[2 * k]
    return M, nx.valeur_en_zero(M, J), symboles
