"""
fibre.py — cas d'un fibré auxiliaire E non trivial : les O_r de L^p ⊗ E.

Données
-------
En plus du potentiel φ = π|z|² + ψ de L, on se donne un repère holomorphe (e_1, …, e_q)
de E près de x_0 et sa matrice de Gram
        H_E(z)_{kl} = h^E(e_l, e_k)          (matrice hermitienne, H_E(x_0) = I),
donnée comme matrice q×q de polynômes en z, z̄ (développement de Taylor).

Formule (voir la page « Fibré E » du wiki pour la preuve)
--------------------------------------------------------
Connexion de Chern de E dans le repère holomorphe : ∇_i = ∂_i + H_E^{-1} ∂_i H_E, ∇_{j̄} = ∂_{j̄}.
Dans le repère unitaire  e·A,  A = H_E^{-1/2}  (si f est le vecteur des composantes d'une
section dans le repère holomorphe e, et u celui de ses composantes dans e·A, alors f = A u
et f^* H_E f = u^* u), elle devient (wiki, Fibré E, Lemme 2.1)
        ∇_i = ∂_i + U_i,   ∇_{j̄} = ∂_{j̄} + V_j,
        U_i = -(∂_i A) A^{-1},    V_j = A^{-1} ∂_{j̄} A     (et V_j^* = -U_j).
Après changement d'échelle Z -> tZ et conjugaison par κ^{1/2} (comme dans geometrie.py ;
wiki, Fibré E, (F.2)) :
        L_t = Σ_{i,j} C_ij (b_i + u_i - 2 U_i^t)(b_j⁺ + v_j + 2 V_j^t),
où U^t, V^t sont calculés avec A(tZ) à la place de A, et dérivés par rapport à Z (donc
U_i^t(Z) = t U_i(tZ), V_j^t(Z) = t V_j(tZ)) ; C, u, v sont ceux du cas scalaire
(geometrie.series_kahler) :
        C = (Hᵀ)^{-1},   u_i = ∂_{z_i}(ψ_t + ℓ),   v_j = ∂_{z̄_j}(ψ_t − ℓ),   ℓ = log det H.
Pour E trivial (H_E = I) on retrouve exactement geometrie.py.
Attention : la lettre u désigne donc, selon le contexte, le vecteur des composantes dans le
repère unitaire (f = A u), les fonctions u_i ci-dessus, ou les coordonnées u = √π z.

Tous les calculs sont faits dans le modèle interne sans π (coordonnées u = √π z, a = 2 ;
variables  z, z̄, w, w̄, pi, ipi, t, s, r, paramètres : voir le wiki, Architecture).
La dépendance en t est codée comme une variable ordinaire du polynôme : un monôme de
degré d en (z, z̄) de H_E(tZ) porte le facteur t^d (voir avec_t).

Représentation des opérateurs « gradués »
-----------------------------------------
Pour développer le produit ci-dessus, on utilise un dictionnaire
        {(r, mot): matrice q×q}
qui représente Σ t^r · A · mot.  Ici :
  * r est un entier (la puissance de t) ;
  * mot est un tuple de lettres, lu de droite à gauche comme une composition
    (conventions de operateurs.py) : ("b", i) pour b_i, ("bp", j) pour b_j⁺, et
    ("m", e) pour la multiplication par le monôme z^a z̄^b, e = (a_1..a_n, b_1..b_n) ;
    le mot vide () est l'identité ;
  * A est une matrice q×q (liste de listes) de polynômes constants en Z (ils ne
    contiennent que s, r et les paramètres), qui multiplie à GAUCHE.
Les lettres sont scalaires (elles agissent de la même façon sur chaque composante) et
commutent donc avec les matrices constantes A : (A_1·mot_1)(A_2·mot_2) = (A_1 A_2)·(mot_1 mot_2).
Le produit de deux tels objets concatène donc les mots (en fusionnant deux lettres 'm'
voisines : les multiplications commutent entre elles), multiplie les matrices dans
l'ordre, additionne les degrés en t et oublie ce qui dépasse t^R.
(Le résultat, {r: {mot: matrice}}, est l'« opérateur matriciel » de matrices.py.)
"""

import flint
from . import matrices as mx
from .geometrie import series_kahler, tronquer


def _coef_binomial(x, m):
    """Coefficient binomial généralisé  binom(x, m) = x(x-1)…(x-m+1)/m!  pour x rationnel."""
    c = flint.fmpq(1)
    for i in range(m):
        c = c * (x - i) / (i + 1)          # après ce tour : x(x-1)…(x-i) / (i+1)!
    return c


# ---------------------------------------------------------------------------
#  Données de E dans le modèle interne
# ---------------------------------------------------------------------------

def avec_t(Mi, p, R, decalage=0):
    """
    Remplace chaque monôme de degré d en (z, z̄) par t^{d+decalage} · monôme ; tronque à t^R.

    Avec decalage = 0, c'est le passage de p(Z) à p(tZ) = Σ_d t^d p_d(Z) (p_d : partie
    homogène de degré d), où t est la variable t du modèle (position Mi.position["t"]).
    p ne doit pas contenir t (l'exposant de t est remplacé, pas augmenté).
    (Sans rapport avec l'attribut M.avec_t des modèles, voir geometrie.modele_kahler.)
    """
    n, kt = Mi.n, Mi.position["t"]
    res = {}
    # p.to_dict() : {tuple des exposants de toutes les variables : coefficient}
    # (wiki, Notions de Python, « python-flint ») ; e[:2n] sont les exposants de z_1..z_n, z̄_1..z̄_n.
    for e, c in p.to_dict().items():
        d = sum(e[:2 * n]) + decalage
        if d > R:
            continue
        e2 = list(e)
        e2[kt] = d
        res[tuple(e2)] = c
    return Mi.ctx.from_dict(res)


def verifier_hermitienne(Mi, H):
    """
    H_E doit être hermitienne : conj(H_kl) (z ↔ z̄, coefficients conjugués) = H_lk.
    (Comme fonctions de z : conj(H_kl(z)) = H_lk(z) pour tout z ; sinon, erreur ValueError.)
    """
    q = len(H)
    for k in range(q):
        for l in range(q):
            # Mi.conjuguer : conjugué complexe (z ↔ z̄, coefficients conjugués), voir noyau.py
            if Mi.normaliser(Mi.conjuguer(H[k][l])) != Mi.normaliser(H[l][k]):
                raise ValueError("h^E must be Hermitian: conj(H[k][l]) must equal H[l][k].")


def racines_HE(Mi, Ht, R):
    """
    A = H^{-1/2} et A^{-1} = H^{1/2} (séries tronquées à t^R), avec H = I + D, D = O(t) :
        H^{x} = Σ_m binom(x, m) D^m     (x = -1/2 ou 1/2 ; D commute avec lui-même).
    Ht est la matrice H_E(tZ) (produite par avec_t) ; comme D = H_E(tZ) - I s'annule en
    Z = 0, D^m = O(t^m) et la série s'arrête à m = R après troncature à t^R.  Les A obtenus
    sont donc A(tZ) et A(tZ)^{-1}, comme fonctions de Z.
    """
    q = len(Ht)
    Id = mx.mat_id(Mi, q)
    D = [[Mi.normaliser(Ht[k][l] - Id[k][l]) for l in range(q)] for k in range(q)]     # D = H - I
    # tronquer(…, 0) garde la partie en t^0, c.-à-d. la valeur en Z = 0 : elle doit être nulle.
    # (any(… for …) : vrai si la condition est vraie pour au moins une case (k, l).)
    if any(not tronquer(Mi, D[k][l], 0).is_zero() for k in range(q) for l in range(q)):
        raise ValueError("h^E(x_0) must be the identity (normalise the frame of E at x_0).")
    A, Ainv, puissance = Id, Id, Id
    # À la fin du tour m : puissance = D^m, A = Σ_{j≤m} binom(-1/2, j) D^j, Ainv = Σ_{j≤m} binom(1/2, j) D^j.
    for m in range(1, R + 1):
        puissance = mx.mat_mul_tronque(Mi, puissance, D, R)
        if mx.mat_est_nulle(puissance):
            break
        A = mx.mat_add(Mi, A, mx.mat_scal(Mi, _coef_binomial(flint.fmpq(-1, 2), m), puissance))
        Ainv = mx.mat_add(Mi, Ainv, mx.mat_scal(Mi, _coef_binomial(flint.fmpq(1, 2), m), puissance))
    return A, Ainv


# ---------------------------------------------------------------------------
#  Opérateurs gradués à coefficients matriciels  (préfixe _go_ : « opérateur gradué »)
# ---------------------------------------------------------------------------

def _go_fonction(Mi, F, q, R):
    """
    Fonction (polynôme scalaire, ou matrice q×q) -> opérateur gradué de multiplication.

    F contient t (c'est une série en t, par ex. C_ij ou U_i).  Chaque monôme
    c · t^d · z^a z̄^b · m(s, 1/s, paramètres)  de la case (k, l) de F (m : un monôme en les
    variables s, r = 1/s et les paramètres) donne la contribution
    « t^d · (c·m) E_kl · ("m", (a, b)) », où E_kl est la matrice élémentaire.
    Un polynôme scalaire est compris comme F·Id.
    """
    n, kt = Mi.n, Mi.position["t"]
    if not isinstance(F, list):              # isinstance : « F est-il une liste ? »
        F = [[F if k == l else Mi.zero for l in range(q)] for k in range(q)]
    res = {}
    for k in range(q):
        for l in range(q):
            for e, c in F[k][l].to_dict().items():
                deg_t = e[kt]                                # puissance de t
                if deg_t > R:
                    continue
                ez = tuple(e[:2 * n])                        # exposants de z, z̄ -> lettre 'm'
                reste = [0] * (4 * n) + list(e[4 * n:])      # le reste (s, r, paramètres) -> coefficient de la matrice
                reste[kt] = 0
                cle = (deg_t, (("m", ez),) if any(ez) else ())  # monôme constant en Z : mot vide
                # res.setdefault(cle, X) : renvoie res[cle], en le créant égal à X s'il n'existe
                # pas encore ; A est la matrice stockée dans res (la modifier modifie res).
                A = res.setdefault(cle, mx.mat_zero(Mi, q))
                A[k][l] = A[k][l] + Mi.ctx.from_dict({tuple(reste): c})
    return res


def _go_lettre(Mi, lettre, q):
    """L'opérateur gradué « lettre ⊗ Id » (par ex. lettre = ("b", i)), d'ordre t^0."""
    return {(0, (lettre,)): mx.mat_id(Mi, q)}


def _go_ajouter(Mi, G, H):
    """Somme G + H de deux opérateurs gradués (les clés communes s'additionnent)."""
    res = dict(G)                            # copie du dictionnaire G (G n'est pas modifié)
    for cle, A in H.items():
        res[cle] = mx.mat_add(Mi, res[cle], A) if cle in res else A
    return res


def _concatener(m1, m2):
    """Concatène deux mots, en fusionnant une lettre 'm' finale de m1 et une lettre 'm' initiale de m2."""
    # m1[-1] : dernière lettre de m1 ; m2[0] : première lettre de m2 ; une lettre est un
    # couple (nom, donnée), donc m1[-1][0] est son nom.  z^a z̄^b · z^c z̄^d = z^{a+c} z̄^{b+d} :
    # on additionne les exposants case par case (zip parcourt les deux tuples en parallèle).
    # m1[:-1] : m1 sans sa dernière lettre ; m2[1:] : m2 sans sa première lettre.
    if m1 and m2 and m1[-1][0] == "m" and m2[0][0] == "m":
        e = tuple(x + y for x, y in zip(m1[-1][1], m2[0][1]))
        return m1[:-1] + (("m", e),) + m2[1:]
    return m1 + m2


def _go_mul(Mi, G, H, R):
    """
    Produit (composition) G·H de deux opérateurs gradués, tronqué à t^R :
        (Σ t^{r1} A1·m1)(Σ t^{r2} A2·m2) = Σ t^{r1+r2} (A1 A2)·(m1 m2)
    (les matrices A sont constantes en Z et commutent avec les lettres scalaires ;
    l'ordre A1 A2 est respecté).
    """
    res = {}
    for (r1, m1), A1 in G.items():
        for (r2, m2), A2 in H.items():
            r = r1 + r2
            if r > R:
                continue
            A = mx.mat_mul(Mi, A1, A2)
            if mx.mat_est_nulle(A):
                continue
            cle = (r, _concatener(m1, m2))
            res[cle] = mx.mat_add(Mi, res[cle], A) if cle in res else A
    return res


# ---------------------------------------------------------------------------
#  Les O_r
# ---------------------------------------------------------------------------

def operateurs_fibre(Mi, psi_u, HE_u, R):
    """
    {r: O_r} (1 ≤ r ≤ R) pour L^p ⊗ E, dans le modèle interne Mi.
    psi_u : ψ en coordonnées internes ; HE_u : matrice de Gram de E (polynômes, sans t).
    Chaque O_r est un dictionnaire {mot: matrice q×q}.
    Renvoie aussi (A_t, A_t^{-1}) : le changement de repère unitaire, utile pour Toeplitz.
    Ici A_t = A(tZ) = H_E(tZ)^{-1/2}, série en t tronquée à t^R ; un vecteur de composantes
    u dans le repère unitaire correspond à f = A_t u dans le repère holomorphe.

    Étapes : (1) C, u, v du cas scalaire ; (2) H_E(tZ), puis A et A^{-1} (racines_HE) ;
    (3) U_i^t, V_j^t ; (4) développement de L_t = Σ C_ij (b_i + u_i − 2U_i^t)(b_j⁺ + v_j + 2V_j^t)
    avec les opérateurs gradués ; (5) contrôle de l'ordre 0 ; (6) tri par puissance de t.
    """
    n, q = Mi.n, len(HE_u)
    verifier_hermitienne(Mi, HE_u)
    C, u, v = series_kahler(Mi, psi_u, R)
    Ht = [[avec_t(Mi, x, R) for x in l] for l in HE_u]              # H_E(tZ)
    A, Ainv = racines_HE(Mi, Ht, R)

    def deriv(Mat, var):
        # dérivée de chaque case par rapport à la variable numéro var :
        # var = i pour ∂/∂z_{i+1}, var = n + j pour ∂/∂z̄_{j+1} (ordre des variables du modèle)
        return [[x.derivative(var) for x in l] for l in Mat]

    # U_i = -(∂_i A) A^{-1},  V_j = A^{-1} ∂_{j̄} A   (déjà « avec t » : dérivées en Z)
    # A est A(tZ), donc ∂_{Z_i}[A(tZ)] = t (∂_i A)(tZ) : on obtient directement U_i^t(Z) = t U_i(tZ).
    U = [mx.mat_scal(Mi, -1, mx.mat_mul_tronque(Mi, deriv(A, i), Ainv, R)) for i in range(n)]
    V = [mx.mat_mul_tronque(Mi, Ainv, deriv(A, n + j), R) for j in range(n)]

    # L = Σ_{i,j} C_ij · B_i · B⁺_j  (opérateur gradué), avec
    #   B_i  = b_i  + u_i − 2 U_i^t      (premier facteur de (F.2)),
    #   B⁺_j = b_j⁺ + v_j + 2 V_j^t      (second facteur).
    # Les termes avec C_ij = 0 (par ex. i ≠ j si ψ ne mélange pas z_i et z_j) sont sautés.
    # (C'est le développement de geometrie.operateurs_kahler, avec des coefficients matriciels ;
    # ici le produit est développé par _go_mul au lieu d'être écrit en quatre termes.)
    Bp = [_go_ajouter(Mi, _go_lettre(Mi, ("bp", j), q),
                      _go_ajouter(Mi, _go_fonction(Mi, v[j], q, R),
                                  _go_fonction(Mi, mx.mat_scal(Mi, 2, V[j]), q, R)))
          for j in range(n)]                                       # les B⁺_j
    L = {}
    for i in range(n):
        Bi = _go_ajouter(Mi, _go_lettre(Mi, ("b", i), q),
                         _go_ajouter(Mi, _go_fonction(Mi, u[i], q, R),
                                     _go_fonction(Mi, mx.mat_scal(Mi, -2, U[i]), q, R)))
        for j in range(n):
            if C[i][j].is_zero():
                continue
            terme = _go_mul(Mi, _go_mul(Mi, _go_fonction(Mi, C[i][j], q, R), Bi, R), Bp[j], R)
            L = _go_ajouter(Mi, L, terme)

    # Ordre 0 : doit être le modèle Σ b_i b_i⁺ ⊗ Id  (wiki, Fibré E, Proposition 2.2 : L_0 = L ⊗ Id).
    # Contrôle de cohérence : en cas d'échec, c'est une erreur du programme, pas des données.
    ordre0 = {m: A0 for (r, m), A0 in L.items() if r == 0 and not mx.mat_est_nulle(A0)}
    attendu = {(("b", i), ("bp", i)): mx.mat_id(Mi, q) for i in range(n)}
    if ordre0 != attendu:
        raise AssertionError("order 0 of L_t is not the model operator")

    # Tri par puissance de t : O[r] = {mot: matrice} (O.setdefault(r, {}) crée O[r] au besoin).
    O = {}
    for (r, m), A0 in L.items():
        if r >= 1 and not mx.mat_est_nulle(A0):
            O.setdefault(r, {})[m] = A0
    return O, (A, Ainv)
