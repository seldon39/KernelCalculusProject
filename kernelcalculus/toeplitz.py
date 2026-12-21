"""
toeplitz.py — opérateurs de Berezin–Toeplitz  T_{f,p} = P_p f P_p.

Tout se passe dans le modèle (interne) et avec des noyaux matriciels (rang q de E ;
q = 1 pour E trivial).  Les entrées sont
  * J = [J_0, J_1, …] : les polynômes du noyau de Bergman, F_r = J_r P (J_0 = Id) ;
  * f_k : la partie homogène de degré k du développement de Taylor du symbole f
          (dans les coordonnées rescalées : f(tZ) = Σ_k t^k f_k(Z)).
Les coordonnées sont celles du modèle interne (u = √π z, a = 2) et, si E est non trivial,
les symboles sont écrits dans le repère UNITAIRE e·A de E (la conversion depuis le repère
holomorphe est faite par developpement.py).

Structures de données : une « matrice » est une liste de q listes de q polynômes flint
(q = 1 : matrice 1×1, [[p]]) ; J, fk et les Q sont des listes de matrices indexées par
l'ordre (J[r] = J_r, fk[k] = f_k).  Les J_r et Q_r dépendent de (z, z̄, w, w̄), les f_k de
(z, z̄) seulement.  Le produit de composition K[·,·] est noyau.composer (case par case :
matrices.composer_mat).

Formules (wiki, Toeplitz, §§2–3 ; Ma–Marinescu, livre (7.2.15)–(7.2.16) ; arXiv:1009.4405, §3)
--------------------------------------------------------------------------------------------
1. Noyau de T_{f,p} (wiki (T.3)) :  p^{-n} T_{f,p}(Z,Z') ≈ Σ_r (Q_r(f) P)(√p Z, √p Z') p^{-r/2}, avec
        Q_r(f) = Σ_{a+b+k=r} K[J_a, f_k J_b].
   (Le noyau de P f P est ∫ P(Z,U) f(U) P(U,Z') dU ; on remplace chaque P par Σ J_a P.)
   Sur la diagonale : T_{f,p}(x_0,x_0) = Σ_r b_{r,f} p^{n-r},  b_{r,f} = Q_{2r}(f)(0,0).

2. Composition (wiki, Corollaire 2.2) :  Q_r(f,g) = Σ_{a+b=r} K[Q_a(f), Q_b(g)],
   b_{r,f,g} = Q_{2r}(f,g)(0,0).

3. Produit :  T_f T_g = Σ_j p^{-j} T_{C_j(f,g)} + O(p^{-∞})  (Théorème 0.3 de l'article).
   En égalant les noyaux (et pas seulement leur valeur sur la diagonale ; wiki, Proposition 3.2) :
        Q_r(f,g) = Σ_j Σ_{a+b+m = r-2j} K[J_a, (C_j)_m J_b]            (★)  = (T.4)
   où (C_j)_m est la partie de degré m de C_j.  À l'ordre r, les seules inconnues sont
   les (C_j)_{r-2j} (j ≥ 1), qui apparaissent dans le terme a = b = 0 :
        K[1, H_r] = Q_r(f,g) − (termes connus),     H_r = Σ_{j≥1} (C_j)_{r-2j}.
   L'application h ↦ K[1, h] est inversible (formule de Wick, wiki, Lemme 3.1) :
        K[1, h](z, w̄) = exp(s Σ_i ∂_{z_i}∂_{z̄_i}) h |_{z̄ → w̄},   s = 2/a,
   donc h = exp(−s D) (R|_{w̄ → z̄}).  Enfin les (C_j)_{r-2j} se lisent sur H_r en triant
   par degré (les degrés r−2, r−4, … sont différents).  On obtient ainsi les jets de C_j
   en x_0, pas seulement leur valeur.  Deux contrôles automatiques (wiki, Remarque 3.3) : le
   membre de droite doit être un polynôme en (z, w̄) seulement, et H_r ne doit contenir que
   ces degrés.
   Attention : dans ce fichier, s désigne s_i = 2/a_i (notation du Lemme 3.1 du wiki), et
   non la variable s = π^{-1/2} du modèle interne ; dans le modèle interne a_i = 2, donc s_i = 1.
"""

from math import factorial
import flint
from . import matrices as mx


def parties_en_t(Mi, F, R):
    """
    Matrice de polynômes contenant t -> [F_0, …, F_R] (coefficients de t^k, sans t).
    Appliqué à F(tZ) = Σ_k t^k F_k(Z), cela donne les parties homogènes F_k de F.
    """
    kt, q = Mi.position["t"], len(F)                       # position de la variable t
    res = [mx.mat_zero(Mi, q) for _ in range(R + 1)]     # « _ » : variable de boucle inutilisée
    for k in range(q):
        for l in range(q):
            for e, c in F[k][l].to_dict().items():
                if e[kt] > R:
                    continue
                e2 = list(e)
                e2[kt] = 0                                  # on enlève t^{e[kt]} du monôme …
                res[e[kt]][k][l] = res[e[kt]][k][l] + Mi.ctx.from_dict({tuple(e2): c})
    return res


def Q_toeplitz(Mi, J, fk, R):
    """
    [Q_0(f), …, Q_R(f)] avec Q_r = Σ_{a+b+k=r} K[J_a, f_k J_b]   (wiki, Toeplitz, (T.3)).
    J : [J_0, …, J_R] ; fk : [f_0, …, f_R] (matrices).  On regroupe d'abord les produits
    f_k J_b de même ordre m = k + b, puis Q_r = Σ_a K[J_a, (fJ)_{r-a}].
    En particulier b_{r,f}(x_0) = Q_{2r}(f)(0,0).
    """
    q = len(J[0])
    # fJ[m] = Σ_{k+b=m} f_k J_b  (le symbole multiplie la PREMIÈRE variable de J_b)
    # f_k ne dépend que de (z, z̄) : le produit des polynômes f_k(Z)·J_b(Z, Z') est bien
    # le polynôme (Z, Z') ↦ f_k(Z) J_b(Z, Z') de (T.3).  Les matrices nulles sont sautées
    # (simple gain de temps).
    fJ = []
    for m in range(R + 1):
        S = mx.mat_zero(Mi, q)
        for k in range(m + 1):
            if not mx.mat_est_nulle(fk[k]) and not mx.mat_est_nulle(J[m - k]):
                S = mx.mat_add(Mi, S, mx.mat_mul(Mi, fk[k], J[m - k]))
        fJ.append(S)
    Q = []
    for r in range(R + 1):
        S = mx.mat_zero(Mi, q)
        for a in range(r + 1):
            if not mx.mat_est_nulle(J[a]) and not mx.mat_est_nulle(fJ[r - a]):
                S = mx.mat_add(Mi, S, mx.composer_mat(Mi, J[a], fJ[r - a]))
        Q.append(S)
    return Q


def Q_composition(Mi, Qf, Qg, R):
    """
    [Q_0(f,g), …, Q_R(f,g)] avec Q_r(f,g) = Σ_{a+b=r} K[Q_a(f), Q_b(g)]  (wiki, Toeplitz,
    Corollaire 2.2) : noyau de T_{f,p} T_{g,p}.  En particulier b_{r,f,g}(x_0) = Q_{2r}(f,g)(0,0).
    """
    q = len(Qf[0])
    res = []
    for r in range(R + 1):
        S = mx.mat_zero(Mi, q)
        for a in range(r + 1):
            if not mx.mat_est_nulle(Qf[a]) and not mx.mat_est_nulle(Qg[r - a]):
                S = mx.mat_add(Mi, S, mx.composer_mat(Mi, Qf[a], Qg[r - a]))
        res.append(S)
    return res


# ---------------------------------------------------------------------------
#  Inversion de h ↦ K[1, h] et tri par degré
# ---------------------------------------------------------------------------

def inverse_modele(Mi, R):
    """
    Le polynôme h(z, z̄) tel que K[1, h] = R (R : polynôme en z, w̄ seulement).
    h = exp(−Σ_i s_i ∂_{z_i} ∂_{z̄_i}) (R avec w̄ -> z̄),  s_i = 2/a_i  (= exp(−s D) avec
    D = Σ_i ∂_{z_i} ∂_{z̄_i} quand tous les a_i sont égaux)
    (wiki, Toeplitz, Lemme 3.1 ; ici R est un polynôme, pas l'ordre R des autres fonctions).
    """
    n = Mi.n
    # R ne doit dépendre ni de z̄ ni de w (sinon ce n'est pas un K[1, h]).
    # Ordre des exposants : e[:n] -> z, e[n:2n] -> z̄, e[2n:3n] -> w, e[3n:4n] -> w̄, e[4n:] -> le reste.
    d = R.to_dict()
    if any(any(e[n:3 * n]) for e in d):
        raise AssertionError("the remainder is not of the form K[1, h]: computation error")
    # w̄_i -> z̄_i : les exposants de w̄ passent à la place de ceux de z̄, et ceux de w, w̄ valent 0
    h = Mi.ctx.from_dict({e[:n] + e[3 * n:4 * n] + (0,) * (2 * n) + e[4 * n:]: c for e, c in d.items()})
    s = [Mi.normaliser(Mi.inv_a[i] * 2) for i in range(n)]          # s_i = 2/a_i (= 1 dans le modèle interne)
    # exp(−s D) = Π_i exp(−s_i ∂_i ∂_ī)  (les D_i commutent) ; séries finies sur des polynômes :
    # exp(−s_i ∂_i∂_ī) h = Σ_k (−s_i)^k/k! (∂_i∂_ī)^k h, et (∂_i∂_ī)^k h = 0 dès que k dépasse le degré.
    for i in range(n):
        res, terme, k = h, h, 0          # à chaque tour : terme = (∂_i∂_ī)^k h
        while True:
            k += 1
            terme = terme.derivative(i).derivative(n + i)
            if terme.is_zero():
                break
            res = res + Mi.normaliser(terme * (-s[i]) ** k) * flint.fmpq(1, factorial(k))
        h = Mi.normaliser(res)
    return h


def partie_de_degre(Mi, p, m):
    """Partie homogène de degré m en (z, z̄) du polynôme p."""
    n = Mi.n
    return Mi.ctx.from_dict({e: c for e, c in p.to_dict().items() if sum(e[:2 * n]) == m})


def degres(Mi, p):
    """Ensemble (type set) des degrés en (z, z̄) des monômes de p."""
    n = Mi.n
    return {sum(e[:2 * n]) for e in p.to_dict()}


# ---------------------------------------------------------------------------
#  Jets des C_j(f, g)
# ---------------------------------------------------------------------------

def jets_produit(Mi, J, fk, gk, R):
    """
    Les jets des coefficients C_j(f,g) du produit T_f T_g = Σ p^{-j} T_{C_j} :
    renvoie un dictionnaire {j: [(C_j)_0, (C_j)_1, …]} (matrices de polynômes en z, z̄),
    avec toutes les parties de degré m telles que 2j + m ≤ R.
    (Coordonnées internes et repère unitaire de E, comme les entrées fk, gk.)

    Méthode : récurrence sur r = 0, 1, …, R (wiki, Toeplitz, Proposition 3.2).  À l'étape r,
    C[j] contient déjà (C_j)_0, …, (C_j)_{r-2j-1} pour j ≥ 1 (et C[0] = [(fg)_0, …, (fg)_R]
    est connu d'avance).  On retranche de Q_r(f,g) tous les termes connus de (★) ; le reste
    vaut K[1, H_r] ; on en tire H_r (inverse_modele), puis (C_j)_{r-2j} = partie de degré
    r − 2j de H_r, qu'on ajoute à la fin de C[j].
    """
    q = len(J[0])
    Qf = Q_toeplitz(Mi, J, fk, R)
    Qg = Q_toeplitz(Mi, J, gk, R)
    Qfg = Q_composition(Mi, Qf, Qg, R)
    # C_0 = f g  (produit des fonctions, dans l'ordre) : (C_0)_m = Σ_{k ≤ m} f_k g_{m-k}
    C = {0: []}
    for m in range(R + 1):
        S = mx.mat_zero(Mi, q)
        for k in range(m + 1):
            if not mx.mat_est_nulle(fk[k]) and not mx.mat_est_nulle(gk[m - k]):
                S = mx.mat_add(Mi, S, mx.mat_mul(Mi, fk[k], gk[m - k]))
        C[0].append(S)
    for j in range(1, R // 2 + 1):
        C[j] = []

    for r in range(R + 1):
        reste = Qfg[r]
        for j, jets in C.items():
            # Σ_{a+b+m = r-2j} K[J_a, (C_j)_m J_b], sauf le terme inconnu (a=b=0, m=r-2j, j≥1)
            # Le terme inconnu est exclu automatiquement : pour j ≥ 1, la liste jets = C[j] n'a
            # encore que r − 2j éléments (m = 0, …, r−2j−1), d'où min(len(jets), …).  Pour j = 0,
            # tous les m ≤ r sont connus.  Si r − 2j < 0, la boucle est vide.
            for m in range(min(len(jets), r - 2 * j + 1)):
                cm = jets[m]
                if mx.mat_est_nulle(cm):
                    continue
                for a in range(r - 2 * j - m + 1):
                    b = r - 2 * j - m - a
                    if mx.mat_est_nulle(J[a]) or mx.mat_est_nulle(J[b]):
                        continue
                    reste = mx.mat_sub(Mi, reste, mx.composer_mat(Mi, J[a], mx.mat_mul(Mi, cm, J[b])))
        # reste = K[1, H_r] (case par case) ; H_r = Σ_{j≥1} (C_j)_{r-2j}
        H = [[inverse_modele(Mi, x) for x in l] for l in reste]
        # Contrôle (Remarque 3.3) : H_r n'a que des parties de degrés r−2, r−4, … ≥ 0.
        # attendus est un ensemble (set) ; « A <= B » teste l'inclusion A ⊂ B, « A - B » est A \ B.
        attendus = {r - 2 * j for j in range(1, r // 2 + 1)}
        for l in H:
            for x in l:
                if not degres(Mi, x) <= attendus:
                    raise AssertionError(f"order {r}: unexpected degrees {degres(Mi, x) - attendus}")
        for j in range(1, r // 2 + 1):
            C[j].append([[partie_de_degre(Mi, x, r - 2 * j) for x in l] for l in H])
    return C
