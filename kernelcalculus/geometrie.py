"""
geometrie.py — couche 3 : les opérateurs O_r d'une géométrie kählérienne, calculés
automatiquement à partir d'un potentiel de Kähler, et le coefficient b_k.

Cadre
-----
X kählérienne de dimension n, L munie d'une métrique h^L = e^{-φ} dans un repère
holomorphe, ω = (i/2π) ∂∂̄φ, g^TX = ω(·,J·), E trivial.  On se place en un point x_0
et dans des coordonnées holomorphes centrées en x_0 où

        φ(z) = π |z|² + ψ(z, z̄),        ψ = O(|z|³),  ψ réel.

(Ce choix donne a_j = 2π et g^TX(x_0) standard, comme au §4.1.8 du livre, (4.1.99).)
C'est la normalisation (M.10) de wiki/Mathematiques.md.

Formule utilisée : (M.11), Proposition 7.1 de wiki/Mathematiques.md (démontrée ;
vérifiée en plus symboliquement pour n = 1)
----------------------------------------------------------------------------
Dans le repère unitaire e^{pφ/2} e_L^p, après changement d'échelle Z -> tZ (t = 1/√p)
et conjugaison par κ^{1/2} (κ = densité du volume), l'opérateur 2□_p devient

        L_t = Σ_{i,j} C_ij (b_i + u_i)(b_j⁺ + v_j)

  * H_ij = ∂_i ∂_{j̄} φ(tZ) / π = δ_ij + (1/π) ∂_i ∂_{j̄} ψ_t(Z),   ψ_t(Z) = t^{-2} ψ(tZ) ;
  * C = (Hᵀ)^{-1} ;
  * ℓ = log det H  (vient de κ) ;
  * u_i = ∂_{z_i}(ψ_t + ℓ),   v_j = ∂_{z̄_j}(ψ_t − ℓ).

En t = 0 on retrouve le modèle L = Σ b_i b_i⁺. Les O_r sont les coefficients de t^r.

Remarque : le livre travaille en coordonnées normales géodésiques ; on utilise ici
des coordonnées holomorphes. Le noyau sur la diagonale en (0,0) ne dépend pas de ce
choix (changements de jauge et de coordonnées fixant x_0). Cette équivalence est
testée numériquement/exactement dans tests_bk.py (Proposition 7.2 du wiki, esquissée).

Comment le programme représente les séries en t
-----------------------------------------------
Le paramètre de développement t est une VARIABLE des polynômes (le premier paramètre
du modèle créé par modele_kahler).  Positions dans les tuples d'exposants e :
    e[0:n] z,  e[n:2n] z̄,  e[2n:3n] w,  e[3n:4n] w̄,  e[4n] pi,  e[4n+1] ipi,
    e[4n+2] t,  puis les paramètres de l'utilisateur.
Dans le code, ces positions sont lues dans M.position (par ex. M.position["t"] = 4n + 2).
Une série tronquée Σ_{r≤R} t^r A_r est donc un polynôme dont on supprime les monômes
de degré en t > R (fonction tronquer).  O_r s'obtient en lisant les monômes de
degré r en t (fonction operateurs_kahler).

Plan du fichier
---------------
  modele_kahler, verifier_*        création du modèle, contrôle des données ;
  tronquer, _mul, _matmul          calcul sur les séries tronquées ;
  preparer_potentiel               ψ ↦ ψ_t ;
  series_kahler                    C, u, v de (M.11) ;
  operateurs_kahler                {r: O_r} ;
  _vers_interne, _depuis_interne   passage au modèle sans π (Remarque 7.3 du wiki) ;
  (_modele_interne, _traduire)     ses deux étapes : choix du modèle interne, traduction ;
  coefficient_bergman_kahler       b_k(x_0), fonction principale.
"""

import operator

import flint
from .noyau import Modele
from .operateurs import Operateur
from . import noyau as nx
from .recurrence import calculer_tous_J


# ---------------------------------------------------------------------------
#  Création du modèle
# ---------------------------------------------------------------------------

def modele_kahler(n=1, parametres=(), conjugues=(), avec_i=False):
    """
    Modèle kählérien de dimension n : a_j = 2π, avec une variable auxiliaire 't'
    (paramètre de développement) et d'éventuels symboles libres (coefficients du
    potentiel, par exemple).
    conjugues : couples (x, y) de symboles complexes conjugués (y = x̄) ;
    avec_i    : ajoute le symbole 'I' (le nombre i, I² = -1).
    Les noms 't', 's', 'r' sont réservés (variables internes, voir _vers_interne).
    """
    if isinstance(parametres, str):
        raise TypeError(f"parameters must be a LIST of names, e.g. parameters=[{parametres!r}] (with brackets)")
    # « & » entre deux ensembles = intersection : les noms réservés que l'utilisateur a pris.
    reserves = {"t", "s", "r"} & set(parametres)          # utilisés par le programme (modèle interne)
    if reserves:
        raise ValueError(f"reserved parameter names: {sorted(reserves)}; choose other names")
    M = Modele(n=n, a=[2] * n, avec_pi=True, parametres=["t"] + list(parametres),
               conjugues=conjugues, avec_i=avec_i)
    # Attribut lu par l'affichage (affichage.en_sympy, sagemath.en_sage) : le premier paramètre est
    # la variable interne t, à ne pas afficher.  (Sans rapport avec la fonction fibre.avec_t.)
    M.avec_t = True
    return M


def verifier_donnee(M, p, nom="psi"):
    """
    Contrôle qu'une donnée (potentiel, symbole…) est un polynôme du modèle M ; un nombre exact
    (entier ou flint.fmpq) est accepté et transformé en polynôme constant.
    Renvoie le polynôme ; lève TypeError (avec un message explicatif) sinon.
    isinstance(p, (A, B, C)) teste si p est de l'un des types A, B, C ;
    p.context() est le contexte flint de p, qui doit être celui du modèle (M.ctx).
    """
    if isinstance(p, (int, flint.fmpz, flint.fmpq)):
        return M.constante(p)
    if isinstance(p, float):
        raise TypeError(f"{nom} contains a floating-point number: write exact fractions, "
                        "e.g. x/3 or flint.fmpq(1, 3) (not 1/3 or 0.5)")
    if not isinstance(p, flint.fmpq_mpoly) or p.context() != M.ctx:
        raise TypeError(f"{nom} must be built from the variables of THIS model M (M.z, M.zb, M.pi, "
                        "M.par[...]); if you re-created M, recompute z, zb, s, psi…")
    return p


def verifier_potentiel(M, psi):
    """
    Contrôles sur ψ, faits dans le modèle de l'utilisateur (messages lisibles) :
    pas de terme de degré ≤ 2 autre que pluriharmonique, et ψ réel.
    Un monôme z^a z̄^b est pluriharmonique si a = 0 ou b = 0 (« not any(a) » : tous les
    exposants de z sont nuls).  ψ est réel si conj(ψ) = ψ (M.conjuguer : z^a z̄^b ↦ z^b z̄^a
    et coefficients conjugués) ; seule la partie non pluriharmonique est testée.
    Renvoie ψ inchangé (les termes pluriharmoniques sont retirés plus tard, dans
    preparer_potentiel, qui appelle cette fonction).
    """
    n, kt = M.n, M.position["t"]
    psi = verifier_donnee(M, psi, "psi")
    garde = {}
    for e, c in psi.to_dict().items():
        if any(e[2 * n:4 * n]) or e[kt]:
            raise ValueError("psi must depend on z, z̄ only (not on w, w̄, nor t)")
        a, b = e[:n], e[n:2 * n]
        if not any(a) or not any(b):
            continue                                  # partie pluriharmonique : ignorée
        if sum(e[:2 * n]) <= 2:
            raise ValueError(f"ψ must be O(|z|³): the quadratic part of φ is π|z|², but ψ contains the "
                             f"term {M.ctx.from_dict({e: c})}.  Put only φ − π|z|² in psi; if the quadratic "
                             "part of φ is not π|z|², change coordinates (wiki: Computing b_k, "
                             "“Reducing to the required form”).")
        garde[e] = c
    p = M.ctx.from_dict(garde)
    conj = M.normaliser(M.conjuguer(p))
    if conj != M.normaliser(p):
        raise ValueError("ψ must be real: each term c·z^a z̄^b must come with conj(c)·z^b z̄^a. "
                         f"Non-real part (ψ − conj ψ): {M.normaliser(p - conj)}")
    return psi


def verifier_ordre(k):
    """Contrôle que l'ordre k demandé est un entier ≥ 0 (lève ValueError sinon) et le renvoie comme
    entier de Python ; un entier de Sage ou de flint (objet qui a une méthode __index__) est accepté."""
    try:
        entier = operator.index(k)
    except TypeError:
        entier = None
    if entier is None or entier < 0:
        raise ValueError(f"the order k must be an integer ≥ 0 (got: {k!r})")
    return entier                     # un entier de Python (renvoyé : à utiliser à la place de k)


# ---------------------------------------------------------------------------
#  Outils sur les séries tronquées en t
# ---------------------------------------------------------------------------

def tronquer(M, p, R):
    """Supprime les monômes de degré en t strictement supérieur à R."""
    k = M.position["t"]
    d = p.to_dict()
    if all(e[k] <= R for e in d):
        return p
    return M.ctx.from_dict({e: c for e, c in d.items() if e[k] <= R})


def _mul(M, p, q, R):
    """Produit de deux séries, simplifié (pi·ipi = 1) et tronqué à l'ordre t^R."""
    return tronquer(M, M.normaliser(p * q), R)


def _matmul(M, A, B, R):
    """
    Produit de deux matrices n×n (listes de listes) de séries tronquées :
    (AB)_ij = Σ_k A_ik B_kj, chaque produit étant tronqué à t^R.
    Écrit comme une compréhension imbriquée : la liste extérieure parcourt les lignes i,
    la liste intérieure les colonnes j.
    """
    n = len(A)
    return [[sum((_mul(M, A[i][k], B[k][j], R) for k in range(n)), M.zero)
             for j in range(n)] for i in range(n)]


# ---------------------------------------------------------------------------
#  Préparation du potentiel
# ---------------------------------------------------------------------------

def preparer_potentiel(M, psi, R):
    """
    Fabrique ψ_t(Z) = t^{-2} ψ(tZ), tronqué à l'ordre t^R (après les contrôles de
    verifier_potentiel : ψ ne dépend que de z, z̄, est O(|z|³) et réel).

    * Les monômes purement holomorphes (sans z̄) ou purement antiholomorphes (sans z)
      sont supprimés : ils correspondent à un changement de repère holomorphe de L
      et ne modifient pas la métrique.
    * Un monôme z^a z̄^b de degré d devient t^{d-2} z^a z̄^b ; seuls les degrés
      d ≤ R + 2 interviennent jusqu'à l'ordre t^R.
      (En effet ψ_t(Z) = t^{-2} ψ(tZ) et un monôme de degré d de ψ(tZ) porte t^d.)
      Dans le code, on écrit simplement d - 2 dans la case e[k] (k = position de t).
    """
    psi = verifier_potentiel(M, psi)
    n, k = M.n, M.position["t"]
    res = {}
    for e, c in psi.to_dict().items():
        a, b = e[:n], e[n:2 * n]
        if not any(a) or not any(b):
            continue                                     # partie pluriharmonique : ignorée
        d = sum(e[:2 * n])                               # degré total en (z, z̄)
        if d - 2 > R:
            continue
        e2 = list(e)
        e2[k] = d - 2
        res[tuple(e2)] = c
    return M.ctx.from_dict(res)


# ---------------------------------------------------------------------------
#  Calcul des O_r
# ---------------------------------------------------------------------------

def series_kahler(M, psi, R):
    """
    Les séries (tronquées à t^R) qui entrent dans la formule de L_t :
    renvoie (C, u, v) avec C = (Hᵀ)^{-1} (matrice n×n), u_i = ∂_{z_i}(ψ_t + ℓ),
    v_j = ∂_{z̄_j}(ψ_t − ℓ).  Utilisé par operateurs_kahler et par fibre.py.
    Notations de (M.11) : H = I + E,  ℓ = log det H.  C est une liste de n listes de n
    séries ; u, v sont des listes de n séries.
    Dérivées : p.derivative(i) est ∂/∂z_i (variable en position i) et
    p.derivative(n + j) est ∂/∂z̄_j (variable en position n + j).
    """
    n = M.n
    psi_t = preparer_potentiel(M, psi, R)

    # E = H - I,  avec  H_ij = δ_ij + (2/a) ∂_{z_i} ∂_{z̄_j} ψ_t
    # (2/a = 1/π dans le modèle utilisateur a = 2π ; 2/a = 1 dans le modèle interne a = 2)
    if any(ci != M.c[0] for ci in M.c):
        raise ValueError("The a_i must be equal (Kähler case, ω = Θ).")
    facteur = M.normaliser(M.inv_a[0] * 2)
    E = [[M.normaliser(psi_t.derivative(i).derivative(n + j) * facteur) for j in range(n)]
         for i in range(n)]

    # C = (Hᵀ)^{-1} = Σ_m (-Eᵀ)^m     (série géométrique ; E = O(t) donc m ≤ R)
    # (E = O(t) car ψ_t ne contient que des puissances t^{d-2} avec d ≥ 3.)
    Id = [[M.un if i == j else M.zero for j in range(n)] for i in range(n)]
    mEt = [[-E[j][i] for j in range(n)] for i in range(n)]        # la matrice -Eᵀ
    # Après le m-ième tour de boucle : puissance = (-Eᵀ)^m et C = Σ_{m'≤m} (-Eᵀ)^{m'}.
    # (« for _ in range(R) » : boucle répétée R fois, le compteur « _ » ne sert pas.)
    C, puissance = Id, Id
    for _ in range(R):
        puissance = _matmul(M, puissance, mEt, R)
        C = [[C[i][j] + puissance[i][j] for j in range(n)] for i in range(n)]

    # ℓ = log det(I + E) = Σ_{m≥1} (-1)^{m+1} tr(E^m) / m
    ell, puissance = M.zero, Id
    for m in range(1, R + 1):
        puissance = _matmul(M, puissance, E, R)
        trace = sum((puissance[i][i] for i in range(n)), M.zero)
        ell = ell + trace * flint.fmpq((-1) ** (m + 1), m)

    u = [tronquer(M, (psi_t + ell).derivative(i), R) for i in range(n)]
    v = [tronquer(M, (psi_t - ell).derivative(n + j), R) for j in range(n)]
    return C, u, v


def operateurs_kahler(M, psi, R):
    """
    Renvoie le dictionnaire {r : O_r} pour 1 ≤ r ≤ R (les O_r nuls sont omis).
    psi : polynôme en z, z̄ (et éventuellement pi, paramètres) : φ = π|z|² + ψ.

    Méthode : on développe (M.11) terme à terme ; chaque série (C_ij, u_i, v_j, ou un
    produit) est découpée en monômes, et chaque monôme  c · t^r z^a z̄^b  donne :
      * le degré r en t (l'ordre de O_r auquel il contribue) ;
      * la lettre ('m', (a, b)) de operateurs.py, « multiplier par z^a z̄^b »
        (mot vide si a = b = 0) ;
      * le coefficient c (polynôme en pi, ipi, paramètres, sans t).
    C'est le rôle de la fonction interne `decouper`.  La fonction interne `ajouter` range
    « coefficient · mot » dans termes[r], le dictionnaire {mot: coefficient} de O_r
    (en ignorant r = 0, qui est le modèle L, et r > R).  Le degré en t d'un monôme est
    donc l'ordre r de l'opérateur O_r auquel il contribue.
    Un mot est lu comme une composition (operateurs.py) : mot1 + bi + mot2 représente
    (mult. par le monôme 1) ∘ b_i ∘ (mult. par le monôme 2).
    Le même développement en quatre termes, avec des coefficients matriciels, est fait
    dans fibre.operateurs_fibre (fibré E non trivial).
    """
    n, kt = M.n, M.position["t"]
    C, u, v = series_kahler(M, psi, R)

    # Développement de  C_ij (b_i + u_i)(b_j⁺ + v_j)
    #   = C_ij b_i b_j⁺  +  C_ij b_i v_j  +  (C_ij u_i) b_j⁺  +  C_ij u_i v_j
    termes = {}                                   # r -> {mot: coefficient}

    def decouper(e, c):
        """Monôme -> (degré en t, mot du monôme en z, z̄, coefficient en pi/ipi/paramètres)."""
        deg_t = e[kt]
        ez = tuple(e[:2 * n])                     # exposants (a, b) de z, z̄
        reste = [0] * (4 * n) + list(e[4 * n:])   # exposants de pi, ipi, paramètres (t remis à 0 ci-dessous)
        reste[kt] = 0
        coef = M.ctx.from_dict({tuple(reste): c})
        mot = (("m", ez),) if any(ez) else ()
        return deg_t, mot, coef

    def ajouter(r, mot, coef):
        if r == 0 or r > R:
            return
        d = termes.setdefault(r, {})
        s = M.normaliser(d[mot] + coef if mot in d else coef)
        if s.is_zero():
            d.pop(mot, None)
        else:
            d[mot] = s

    for i in range(n):
        for j in range(n):
            Cij = C[i][j]
            Cij_monomes = Cij.to_dict()
            Cu = _mul(M, Cij, u[i], R)              # C_ij u_i, utilisé par les deux derniers termes
            bi, bpj = (("b", i),), (("bp", j),)     # les mots d'une lettre b_i et b_j⁺
            # C_ij b_i b_j⁺   (le terme t^0 de C est δ_ij : c'est le modèle, on l'écarte)
            for e, c in Cij_monomes.items():
                r, mot, coef = decouper(e, c)
                ajouter(r, mot + bi + bpj, coef)
            # C_ij b_i v_j   (b_i est entre les deux multiplications)
            for e1, c1 in Cij_monomes.items():
                r1, mot1, coef1 = decouper(e1, c1)
                for e2, c2 in v[j].to_dict().items():
                    r2, mot2, coef2 = decouper(e2, c2)
                    ajouter(r1 + r2, mot1 + bi + mot2, coef1 * coef2)
            # (C_ij u_i) b_j⁺
            for e, c in Cu.to_dict().items():
                r, mot, coef = decouper(e, c)
                ajouter(r, mot + bpj, coef)
            # C_ij u_i v_j
            for e, c in _mul(M, Cu, v[j], R).to_dict().items():
                r, mot, coef = decouper(e, c)
                ajouter(r, mot, coef)

    return {r: Operateur(d) for r, d in sorted(termes.items()) if d}


# ---------------------------------------------------------------------------
#  Calcul interne sans π : coordonnées u = √π z  (modèle a = 2, rationnel)
# ---------------------------------------------------------------------------
#
#  Dans les coordonnées u = √π z, on a π|z|² = |u|² : le modèle devient celui de
#  a = 2, qui ne contient plus π. Un monôme de ψ de degré d en (z, z̄) voit son
#  coefficient multiplié par s^d, avec s = π^{-1/2} (une variable ordinaire).
#  La formule de L_t est la même (avec 2/a = 1), et le rapport
#  J_{2k}(0,0) = F_{2k}(0,0)/P(0,0) ne dépend pas des coordonnées : b_k = J_{2k}(0,0).
#  À la fin on remplace s² par 1/π (les puissances de s sont paires, par la
#  symétrie u -> -u).
#
#  Les puissances de π présentes dans les coefficients de ψ (π = s^{-2}) peuvent
#  donner des exposants négatifs : on utilise alors r = s^{-1} (et la
#  simplification s·r = 1). C'est rare (ex. Fubini–Study : π^m |z|^{2m} donne s^0,
#  exposant nul mais pas encore négatif ; il faut plus de π que la moitié du degré).


def _exposant_s(M, e):
    """
    Exposant de s = π^{-1/2} que reçoit le monôme d'exposants e (modèle utilisateur M) quand on
    le traduit dans le modèle interne : un monôme  c · π^p π^{-q} z^a z̄^b  de degré
    d = |a| + |b| devient  c · s^{d - 2p + 2q} u^a ū^b  (car z = s·u et π = s^{-2}).
    """
    pos = M.position
    return sum(e[:2 * M.n]) - 2 * e[pos["pi"]] + 2 * e[pos["ipi"]]


def _besoin_r(M, polys):
    """Vrai si l'un des polynômes (modèle M) donne un exposant de s négatif : il faut alors
    la variable r = s^{-1} dans le modèle interne.  (« for e in p.to_dict() » parcourt les clés
    du dictionnaire, c.-à-d. les tuples d'exposants.)"""
    return any(_exposant_s(M, e) < 0 for p in polys for e in p.to_dict())


def _modele_interne(M, avec_r):
    """
    Le modèle interne Mi associé au modèle utilisateur M : a_i = 2, pas de π ; paramètres, dans
    l'ordre : t, s = π^{-1/2}, r = s^{-1}, puis ceux de l'utilisateur.  avec_r : déclare s·r = 1
    (simplifié par Mi.normaliser) ; sinon r reste une variable inutilisée.
    Positions dans les tuples d'exposants :
        Mi : e[4n] pi, e[4n+1] ipi (inutilisés, toujours 0), e[4n+2] t, e[4n+3] s,
             e[4n+4] r, puis les paramètres de l'utilisateur ;
        M  : e[4n] pi, e[4n+1] ipi, e[4n+2] t, puis les paramètres de l'utilisateur.
    """
    user = M.parametres[1:]                       # paramètres de l'utilisateur (après 't')
    return Modele(n=M.n, a=[2] * M.n, parametres=["t", "s", "r"] + user,
                  inverses=[("s", "r")] if avec_r else (),
                  conjugues=M.conjugues, avec_i=M.pos_I is not None)


def _traduire(M, Mi, p):
    """
    Traduit le polynôme p (en z, z̄ : potentiel, entrée de h^E, symbole…) du modèle M dans
    le modèle interne Mi : un monôme  c · π^p π^{-q} z^a z̄^b  devient  c · s^{es} u^a ū^b,
    es = _exposant_s ; si es < 0 on écrit r^{-es} (Mi doit alors contenir s·r = 1).
    Les exposants de z, z̄ sont recopiés tels quels (u joue le rôle de z dans Mi).
    """
    n, pos = M.n, M.position
    res = {}
    for e, c in p.to_dict().items():
        if any(e[2 * n:4 * n]) or e[pos["t"]]:
            raise ValueError("the data must depend neither on w, w̄ nor on t.")
        es = _exposant_s(M, e)
        # z, z̄, w, w̄ | pi, ipi = 0, 0 | t = 0, s, r | paramètres de l'utilisateur (après t dans M)
        e2 = list(e[:4 * n]) + [0, 0] + [0, max(es, 0), max(-es, 0)] + list(e[pos["t"] + 1:])
        res[tuple(e2)] = c
    return Mi.normaliser(Mi.ctx.from_dict(res))


def _vers_interne(M, psi, autres=None, forcer_r=False):
    """
    Construit le modèle interne et y traduit ψ.  Renvoie (Mi, psi_u).
    autres : liste facultative d'autres polynômes en z, z̄ (entrées de h^E, symboles de
    Toeplitz…) à traduire de la même façon ; on renvoie alors (Mi, psi_u, autres_u).
    forcer_r : si True, déclare s·r = 1 même si aucune donnée ne l'exige.
    Deux étapes : choix du modèle interne (_modele_interne : avec r = s^{-1} si une donnée
    l'exige, _besoin_r), puis traduction de chaque polynôme (_traduire).
    """
    Mi = _modele_interne(M, forcer_r or _besoin_r(M, [psi] + list(autres or [])))
    if autres is None:
        return Mi, _traduire(M, Mi, psi)
    return Mi, _traduire(M, Mi, psi), [_traduire(M, Mi, p) for p in autres]


def _depuis_interne(M, Mi, val, nz=0):
    """
    Traduit un résultat du modèle interne (s, r, paramètres) vers M (pi, ipi, paramètres).
    nz = 0 (par défaut) : val doit être une constante en Z, Z' et t (par ex. J_{2k}(0,0)) ;
    nz = 2n : val est un polynôme en (z, z̄) (jet d'un symbole) ; nz = 4n : en (z, z̄, w, w̄)
    (noyau hors de la diagonale) ; ce sont les nz premières variables, gardées telles quelles.
    Un monôme c · s^a r^b · u^α (|α| = d, u = √π z = s^{-1} z) vaut c · s^net z^α avec
    net = a − b − d ; net est pair (symétrie u ↦ -u, Remarque 7.3 du wiki), et
    s^net = ipi^{net/2} si net ≥ 0, pi^{-net/2} sinon.
    """
    n, pos = M.n, Mi.position
    res = {}
    for e, c in val.to_dict().items():
        if nz == 0 and (any(e[:4 * n]) or e[pos["t"]]):
            raise ValueError("unexpected result: still depends on z, w or t")
        net = e[pos["s"]] - e[pos["r"]] - sum(e[:nz])   # puissance de s = π^{-1/2}
        if net % 2:
            raise ValueError("odd power of π^{-1/2}: should not happen")
        # z, z̄ (, w, w̄) gardés | 0 pour le reste de z…w̄ | pi, ipi | t = 0 |
        # paramètres de l'utilisateur (après t, s, r dans Mi)
        e2 = tuple(e[:nz]) + (0,) * (4 * n - nz) + (max(-net // 2, 0), max(net // 2, 0), 0) \
            + tuple(e[pos["r"] + 1:])
        res[e2] = res.get(e2, 0) + c
    return M.ctx.from_dict(res)


# ---------------------------------------------------------------------------
#  Fonction principale
# ---------------------------------------------------------------------------

def coefficient_bergman_kahler(M, psi, k):
    """
    b_k(x_0) pour le potentiel φ = π|z|² + ψ (coordonnées holomorphes centrées en x_0).
    M : modèle créé par modele_kahler.  Le résultat est un polynôme en pi, ipi et
    les éventuels paramètres de ψ.
    Le calcul est fait dans les coordonnées u = √π z, sans π (voir plus haut).
    Étapes : contrôles → traduction dans le modèle interne Mi → O_1, …, O_{2k} par
    (M.11) → J_0, …, J_{2k} par la récurrence (M.8)–(M.9) → b_k = J_{2k}(0,0)  (M.12)
    (dans Mi, P(0,0) = 1) → retour au modèle M (π réintroduit).
    Pour plusieurs calculs sur le même ψ, la classe DeveloppementKahler
    (developpement.py) évite de tout recalculer.
    """
    psi = verifier_potentiel(M, psi)
    k = verifier_ordre(k)
    if k == 0:
        return M.un
    Mi, psi_u = _vers_interne(M, psi)
    O = operateurs_kahler(Mi, psi_u, 2 * k)
    J = calculer_tous_J(Mi, 2 * k, O)[2 * k]
    return _depuis_interne(M, Mi, nx.valeur_en_zero(Mi, J))
