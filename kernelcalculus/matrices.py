"""
matrices.py — noyaux et opérateurs à valeurs matricielles (fibré E de rang q).

Pourquoi ?
----------
Quand le fibré auxiliaire E est de rang q, les sections de L^p ⊗ E sont (dans un repère)
des vecteurs de q fonctions ; les opérateurs O_r ont des coefficients matriciels q×q, et
les noyaux F_r = J_r P ont des coefficients J_r matriciels.  Les lettres z, z̄, b, b⁺
restent scalaires (elles agissent de la même façon sur chaque composante) : seules les
matrices ne commutent pas entre elles.

Représentations (q = rang de E)
-------------------------------
* matrice de polynômes : liste de q listes de q polynômes flint (« MatPoly ») ;
* noyau matriciel en forme normale : liste de q listes de dictionnaires {α: G_α}
  (chaque case est un noyau scalaire de noyau.py) ;
* opérateur matriciel : dictionnaire {mot: matrice de coefficients}, qui représente
      Σ_mot  A_mot · mot,
  où A_mot est une matrice de polynômes en pi, ipi, paramètres (constante en Z) qui
  multiplie à GAUCHE, et mot un produit de lettres scalaires (comme dans operateurs.py).

Toutes les opérations se ramènent aux opérations scalaires de noyau.py, case par case :
    (A·B)_ij = Σ_k A_ik B_kj ,     K[A, B]_ij = Σ_k K[A_ik, B_kj] ,   (A^*)_ij = (A_ji)^* .
Le produit de composition respecte l'ordre des matrices (il n'est pas commutatif).
(L'adjoint (A^*)_ij = (A_ji)^* suppose que le repère de E est unitaire, de sorte que
l'adjoint d'une matrice est sa transconjuguée : c'est le cas dans fibre.py, qui
travaille dans le repère unitaire e·A, voir wiki/Fibre.md.)

Conventions de nom : mat_* agit sur des matrices de POLYNÔMES (les J), nf_* sur des
matrices de FORMES NORMALES (les {α: G_α}).  La plupart de ces fonctions tiennent en
une ligne : ce sont des compréhensions de listes imbriquées (wiki/Notions-de-Python.md,
§6) qui appliquent la fonction scalaire correspondante de noyau.py à chaque case ;
zip(la, lb) parcourt en parallèle deux lignes de matrices.
Comme dans le cas scalaire, une forme normale vide {} représente le noyau nul.
"""

from . import noyau as nx
from .operateurs import Operateur, appliquer
from .geometrie import tronquer


# ---------------------------------------------------------------------------
#  Matrices de polynômes
# ---------------------------------------------------------------------------

def mat_zero(M, q):
    """Matrice nulle q×q (chaque case est le polynôme 0)."""
    return [[M.zero for _ in range(q)] for _ in range(q)]


def mat_id(M, q):
    """Matrice identité q×q : c'est la matrice J de P ⊗ Id_E (J = Id)."""
    return [[M.un if i == j else M.zero for j in range(q)] for i in range(q)]


def mat_add(M, A, B):
    """Somme A + B, case par case."""
    return [[M.normaliser(a + b) for a, b in zip(la, lb)] for la, lb in zip(A, B)]


def mat_sub(M, A, B):
    """Différence A − B, case par case."""
    return [[M.normaliser(a - b) for a, b in zip(la, lb)] for la, lb in zip(A, B)]


def mat_scal(M, c, A):
    """c · A  (c : nombre ou polynôme scalaire)."""
    return [[M.normaliser(a * c) for a in l] for l in A]


def mat_mul(M, A, B):
    """Produit matriciel A·B (l'ordre compte)."""
    q = len(A)
    return [[M.normaliser(sum((A[i][k] * B[k][j] for k in range(q)
                               if not A[i][k].is_zero() and not B[k][j].is_zero()), M.zero))
             for j in range(q)] for i in range(q)]


def mat_mul_tronque(M, A, B, R):
    """Produit A·B de matrices de séries en t, chaque case tronquée à l'ordre t^R (geometrie.tronquer)."""
    return [[tronquer(M, x, R) for x in l] for l in mat_mul(M, A, B)]


def mat_est_nulle(A):
    """True si toutes les cases sont nulles (« for l in A for a in l » parcourt toutes les cases)."""
    return all(a.is_zero() for l in A for a in l)


def composer_mat(M, A, B):
    """
    K[A, B] pour des matrices de polynômes :  (AP)∘(BP) = K[A,B] P,
    avec K[A, B]_ij = Σ_k K[A_ik, B_kj] (composer de noyau.py pour chaque produit).
    """
    q = len(A)
    return [[M.normaliser(sum((nx.composer(M, A[i][k], B[k][j]) for k in range(q)
                               if not A[i][k].is_zero() and not B[k][j].is_zero()), M.zero))
             for j in range(q)] for i in range(q)]


def adjoint_mat(M, A):
    """Noyau adjoint : transposée + adjoint de chaque case (conj(J(Z',Z)))."""
    q = len(A)
    return [[nx.adjoint_poly(M, A[j][i]) for j in range(q)] for i in range(q)]


# ---------------------------------------------------------------------------
#  Noyaux matriciels en forme normale
# ---------------------------------------------------------------------------

def nf_P(M, q):
    """Le projecteur P ⊗ Id_E, en forme normale : {0: 1} sur la diagonale, {} ailleurs."""
    return [[nx.noyau_P(M) if i == j else {} for j in range(q)] for i in range(q)]


def nf_additionner(M, A, B):
    """Somme de deux noyaux matriciels en forme normale, case par case."""
    return [[nx.additionner(M, a, b) for a, b in zip(la, lb)] for la, lb in zip(A, B)]


def nf_scal(M, A, c):
    """c · A pour un coefficient scalaire c (sans z, z̄ ; voir noyau.multiplier_coef)."""
    return [[nx.multiplier_coef(M, a, c) for a in l] for l in A]


def nf_forme_normale(M, J):
    """Matrice de polynômes J ↦ matrice des formes normales de J_ij P."""
    return [[nx.forme_normale(M, a) if not a.is_zero() else {} for a in l] for l in J]


def nf_developper(M, K):
    """Inverse de nf_forme_normale : formes normales ↦ matrice de polynômes J.
    (« if a » est faux pour un dictionnaire vide.)"""
    return [[nx.developper(M, a) if a else M.zero for a in l] for l in K]


def nf_projection(M, K):
    """P ∘ K, case par case (P ⊗ Id_E commute avec les matrices constantes)."""
    return [[nx.projection_PN(M, a) for a in l] for l in K]


def nf_inverse_L_perp(M, K):
    """L^{-1} P^⊥ appliqué à chaque case (L agit de la même façon sur chaque composante)."""
    return [[nx.inverse_L_perp(M, a) for a in l] for l in K]


def nf_est_nul(K):
    """True si toutes les cases sont le noyau nul {}."""
    return all(not a for l in K for a in l)


def appliquer_mat(M, O, K):
    """
    Applique l'opérateur matriciel O = Σ A_mot · mot au noyau matriciel K :
        (O K)_ij = Σ_mot Σ_k (A_mot)_ik · mot(K_kj).
    Chaque mot (scalaire) est appliqué une seule fois à chaque case K_kj.
    Ici O est un simple dictionnaire {mot: matrice} (et non un Operateur) ; pour
    appliquer un mot seul, on fabrique l'Operateur scalaire {mot: 1} et on utilise
    operateurs.appliquer.  W[k][j] = mot(K_kj), puis on multiplie à gauche par A_mot.
    Comme dans operateurs.appliquer, la somme est faite EN PLACE (nx._ajouter modifie res[i][j]).
    """
    q = len(K)
    res = [[{} for _ in range(q)] for _ in range(q)]
    for mot, A in O.items():
        op = Operateur({mot: 1})
        W = [[appliquer(M, op, K[k][j]) if K[k][j] else {} for j in range(q)] for k in range(q)]
        for i in range(q):
            for k in range(q):
                if A[i][k].is_zero():
                    continue
                for j in range(q):
                    for al, G in W[k][j].items():          # res[i][j] += A_ik · W_kj
                        nx._ajouter(M, res[i][j], al, G * A[i][k])
    return res


# ---------------------------------------------------------------------------
#  Récurrence (méthode du sous-espace propre, cas matriciel)
# ---------------------------------------------------------------------------

def calculer_tous_J_mat(M, R, O, q):
    """
    Version matricielle de recurrence.calculer_tous_J : renvoie [J_0, …, J_R] (matrices
    q×q de polynômes) avec F_r = J_r P.  O = {j: opérateur matriciel}.
    Les formules sont exactement celles de la Proposition 6.1 (voir recurrence.py) ; seul
    l'ordre des produits compte désormais.
    Les noms NF, JW, JL, JWs, N, S, T ont le même sens que dans
    recurrence.calculer_tous_J (chaque objet est ici une matrice q×q).  `comp` et
    `nulle` sont de simples raccourcis (lambda et renommage de mat_est_nulle) ;
    somme(termes) calcule Σ K[X, Y] sur une suite de couples (X, Y), en sautant les
    produits dont un facteur est nul.
    À garder en accord avec recurrence.calculer_tous_J (même suite de calculs) : toute
    modification de l'une doit être reportée dans l'autre.
    """
    comp = lambda A, B: composer_mat(M, A, B)
    nulle = mat_est_nulle
    NF = [nf_P(M, q)]
    JW = [mat_id(M, q)]
    JL = [mat_zero(M, q)]
    for r in range(1, R + 1):
        A = [[{} for _ in range(q)] for _ in range(q)]
        for j in range(1, r + 1):
            if j in O and not nf_est_nul(NF[r - j]):
                A = nf_additionner(M, A, appliquer_mat(M, O[j], NF[r - j]))
        proj = nf_projection(M, A)
        JL.append([[p.get((0,) * M.n, M.zero) for p in l] for l in proj])
        WL = mat_zero(M, q)
        for j in range(1, r):
            if not nulle(JL[j]) and not nulle(JW[r - j]):
                WL = mat_add(M, WL, comp(JW[r - j], JL[j]))
        X = nf_additionner(M, nf_forme_normale(M, WL), nf_scal(M, A, -1))
        NF.append(nf_inverse_L_perp(M, X))
        JW.append(nf_developper(M, NF[r]))

    JWs = [adjoint_mat(M, J) for J in JW]

    def somme(termes):
        res = mat_zero(M, q)
        for X, Y in termes:
            if not nulle(X) and not nulle(Y):
                res = mat_add(M, res, comp(X, Y))
        return res

    N = [mat_id(M, q)] + [somme((JWs[a], JW[r - a]) for a in range(r + 1)) for r in range(1, R + 1)]
    S = [mat_id(M, q)]
    for r in range(1, R + 1):
        S.append(mat_scal(M, -1, somme((N[j], S[r - j]) for j in range(1, r + 1))))
    T = [somme((JW[a], S[m - a]) for a in range(m + 1)) for m in range(R + 1)]
    return [somme((T[m], JWs[r - m]) for m in range(r + 1)) for r in range(R + 1)]
