"""
recurrence.py — couche 2 : calcul des F_r = J_r · P  (Ma–Marinescu §4.1.7).

Le fichier contient DEUX méthodes, qui donnent les mêmes J_r (tests/tests_mutualisation.py) :
  * la méthode « mutualisée » (calculer_tous_J), utilisée par défaut : c'est la
    Proposition 6.1 de wiki/Mathematiques.md, formules (M.8)–(M.9) ;
  * l'ancienne méthode « par mots » (calculer_J_mots), développement direct de
    (4.1.89)–(4.1.91), de coût exponentiel en r, conservée comme référence.
Les deux reçoivent les O_r sous la forme d'un dictionnaire {r: Operateur}
(voir operateurs.py) et renvoient des polynômes J_r (F_r = J_r P).
Ce fichier ne connaît pas la géométrie : les O_r viennent de geometrie.py, fibre.py,
ou sont donnés à la main (tests).

Rappel mathématique (ancienne méthode)
--------------------------------------
L_t = L + Σ_{r≥1} t^r O_r.   On note  G(λ) = P/λ + (λ - L)^{-1} P^⊥.
La récurrence (4.1.89) équivaut à la série de Neumann

    f_r(λ) = Σ_{j_1+…+j_s = r}  G O_{j_1} G O_{j_2} … O_{j_s} G ,

et F_r = (1/2iπ) ∮ f_r(λ) dλ  (4.1.91) = résidu en λ = 0.

On développe chaque G en « P/λ » ou « R(λ) = (λ-L)^{-1}P^⊥ ».  Près de 0,
    R(λ) = - Σ_{m≥0} λ^m L^{-(m+1)} P^⊥     (holomorphe en λ).
Un mot contenant k facteurs P/λ (k ≥ 1) et q facteurs R a pour résidu le
coefficient de λ^{k-1} du produit des R, c'est-à-dire
    (-1)^q Σ_{m_1+…+m_q = k-1}  (mot où le i-ème R devient L^{-(m_i+1)}P^⊥).
Les mots sans P (k = 0) sont holomorphes : résidu nul.

Évaluation d'un mot en noyau
----------------------------
Un mot a la forme  S_0 P S_1 P … P S_k  (S_i : produits de O_j et de L^{-m}P^⊥).
  * S_0 P      : on applique S_0 au noyau P ;
  * P S_i P    : on applique S_i au noyau P puis on projette (α = 0) ;
  * P S_k      : c'est l'adjoint de  S_k^* P ;
et on compose les morceaux avec K[·,·] (fonction composer).
(Comme P∘P = P, le mot est bien le produit (S_0 P)(P S_1 P)…(P S_k).)
"""

from itertools import product
from . import noyau as nx
from .operateurs import appliquer, Operateur


def compositions(r):
    """
    Toutes les listes d'entiers ≥ 1 de somme r (ex. r=3 : [3], [1,2], [2,1], [1,1,1]) :
    ce sont les suites (j_1, …, j_s) de la série de Neumann ci-dessus.
    C'est un GÉNÉRATEUR (mot-clé yield, wiki/Notions-de-Python.md, §10) : il fournit
    les listes une par une à la boucle « for … in compositions(r) ».  Récursivité : on
    choisit le premier terme, puis toutes les compositions du reste r - premier.
    """
    if r == 0:
        yield []
        return
    for premier in range(1, r + 1):
        for suite in compositions(r - premier):
            yield [premier] + suite


def repartitions(total, q):
    """
    Toutes les façons d'écrire total = m_1 + … + m_q avec m_i ≥ 0 (générateur de tuples
    (m_1, …, m_q)) : ce sont les (m_i) de la formule des résidus ci-dessus.
    """
    if q == 0:
        if total == 0:
            yield ()
        return
    for m in range(total + 1):
        for suite in repartitions(total - m, q - 1):
            yield (m,) + suite


def mots_Fr(r, O):
    """
    Liste des couples (signe, mot) dont la somme donne F_r.
    O : dictionnaire {j: Operateur} des O_j NON NULS (les O_j absents valent 0).
    Un mot est une liste de lettres : ('O', j), ('P',), ('R', m) pour L^{-m}P^⊥.
    (Ces lettres sont propres à ce fichier : ce ne sont pas celles d'operateurs.py.)

    Boucles : comp = (j_1, …, j_s) parcourt les compositions de r ; `choix` (produit
    cartésien, itertools.product) dit, pour chacun des s+1 facteurs G, s'il devient
    P/λ (« P ») ou R(λ) (« R ») ; k = nombre de « P », q = nombre de « R » ; enfin
    ms = (m_1, …, m_q) parcourt les répartitions de k-1, et le i-ème R devient
    ('R', m_i + 1), c.-à-d. L^{-(m_i+1)}P^⊥.  Le signe est (-1)^q.
    Exemple (r = 1) : le mot [('P',), ('O', 1), ('R', 1)] avec le signe -1 représente
    -P O_1 L^{-1}P^⊥.
    """
    resultat = []
    for comp in compositions(r):
        if any(j not in O for j in comp):
            continue                                  # un O_j nul annule le mot
        s = len(comp)
        for choix in product(("P", "R"), repeat=s + 1):   # chaque G devient P/λ ou R
            k = choix.count("P")
            q = s + 1 - k
            if k == 0:
                continue
            for ms in repartitions(k - 1, q):
                mot, iR = [], 0
                for pos, g in enumerate(choix):
                    if g == "P":
                        mot.append(("P",))
                    else:
                        mot.append(("R", ms[iR] + 1))
                        iR += 1
                    if pos < s:
                        mot.append(("O", comp[pos]))
                resultat.append(((-1) ** q, mot))
    return resultat


def _appliquer_segment(M, segment, O, K):
    """
    Applique un segment (sans P) au noyau K (forme normale), de droite à gauche.
    lettre[0] est le type de la lettre ('O' ou 'R'), lettre[1] son indice j ou son exposant m.
    """
    for lettre in reversed(segment):
        if lettre[0] == "O":
            K = appliquer(M, O[lettre[1]], K)
        else:                                          # ('R', m) : m fois L^{-1}P^⊥
            for _ in range(lettre[1]):
                K = nx.inverse_L_perp(M, K)
        if not K:
            return {}
    return K


def noyau_du_mot(M, mot, O, O_adj):
    """
    Renvoie le polynôme J tel que (noyau du mot) = J · P.
    O_adj : dictionnaire {j: O_j^*} des adjoints formels (pour le dernier segment).
    Plan : on coupe le mot aux lettres P en k+1 segments S_0, …, S_k, on calcule le
    polynôme de chaque morceau (S_0 P, P S_i P, P S_k ; voir le début du fichier) avec
    developper, puis on compose les morceaux de gauche à droite avec composer (K[·,·]).
    Dès qu'un morceau est nul, le mot entier est nul.
    """
    # Découpage aux P
    segments, courant = [], []
    for lettre in mot:
        if lettre[0] == "P":
            segments.append(courant)
            courant = []
        else:
            courant.append(lettre)
    segments.append(courant)            # k P  =>  k+1 segments

    morceaux = []
    # S_0 P
    K = _appliquer_segment(M, segments[0], O, nx.noyau_P(M))
    if not K:
        return M.zero
    morceaux.append(nx.developper(M, K))
    # P S_i P
    for S in segments[1:-1]:
        K = nx.projection_PN(M, _appliquer_segment(M, S, O, nx.noyau_P(M)))
        if not K:
            return M.zero
        morceaux.append(nx.developper(M, K))
    # P S_k  =  (S_k^* P)^*.  Si S_k = A_1 … A_m, alors S_k^* = A_m^* … A_1^* : on renverse
    # le segment et on utilise les O_j^* (les L^{-m}P^⊥ sont autoadjoints).
    S_adj = list(reversed(segments[-1]))
    K = _appliquer_segment(M, S_adj, O_adj, nx.noyau_P(M))
    if not K:
        return M.zero
    morceaux.append(nx.adjoint_poly(M, nx.developper(M, K)))

    # Composition des morceaux : J_0 ∘ J_1 ∘ … (le tout multiplié par P)
    J = morceaux[0]
    for Jm in morceaux[1:]:
        J = nx.composer(M, J, Jm)
        if J.is_zero():
            break
    return J


def _en_operateurs(O):
    """
    Un O_j donné comme simple nombre/polynôme devient « multiplication par ce nombre ».
    Renvoie un nouveau dictionnaire {j: Operateur} (compréhension de dictionnaire).
    """
    return {j: Operateur._en_operateur(Oj) for j, Oj in O.items()}


def calculer_J_mots(M, r, O):
    """
    ANCIENNE MÉTHODE (développement en mots + résidus), conservée comme référence.
    J_r (polynôme en z, z̄, w, w̄ et coefficients) avec F_r = J_r · P.
    Coût exponentiel en r (Remarque 6.2 du wiki : 3 116 termes pour F_6).
    J_r = Σ signe · (polynôme du mot), sur la liste fournie par mots_Fr.
    """
    O = _en_operateurs(O)
    O_adj = {j: Oj.adjoint(M) for j, Oj in O.items()}
    J = M.zero
    for signe, mot in mots_Fr(r, O):
        J = J + signe * noyau_du_mot(M, mot, O, O_adj)
    return M.normaliser(J)


# ---------------------------------------------------------------------------
#  NOUVELLE MÉTHODE : construction du sous-espace propre (Rayleigh–Schrödinger)
# ---------------------------------------------------------------------------
#
#  On cherche W(t) = P + Σ_{r≥1} t^r W_r, qui envoie Im P sur le sous-espace
#  spectral de L_t près de 0 :
#        L_t W = W Λ,   Λ = P Λ P,   normalisation  P W_r = 0 (r ≥ 1).
#  En identifiant les puissances de t (L_t = L + Σ t^j O_j, L P = 0) :
#        Λ_r = P Σ_{j=1}^{r} O_j W_{r-j}
#        W_r = L^{-1} P^⊥ ( Σ_{j=1}^{r-1} W_{r-j} Λ_j  -  Σ_{j=1}^{r} O_j W_{r-j} )
#  Le projecteur orthogonal sur Im W est  Π = W (W^*W)^{-1} W^* :
#        N_r = Σ_{a+b=r} W_a^* W_b                  (W^*W = P + Σ t^r N_r)
#        S_0 = P,  S_r = - Σ_{j=1}^{r} N_j S_{r-j}   ((W^*W)^{-1} = Σ t^r S_r)
#        F_r = Π_r = Σ_{a+b+c=r} W_a S_b W_c^*.
#  Ce sont les formules (M.8)–(M.9) de la Proposition 6.1 de wiki/Mathematiques.md
#  (démontrée), où Π = W S W^* est noté Q.
#  Tous ces objets sont des noyaux J·P : W_r est gardé à la fois en forme normale
#  (pour appliquer O_j et L^{-1}P^⊥) et sous forme de polynôme J (pour composer).
#  Un produit d'opérateurs A∘B de noyaux J_A P et J_B P est calculé par
#  composer(M, J_A, J_B) = K[J_A, J_B] ; l'adjoint par adjoint_poly.


def calculer_tous_J(M, R, O):
    """
    Renvoie la liste [J_0, J_1, …, J_R] avec F_r = J_r · P, en une seule passe.
    O : dictionnaire {j: Operateur} (les O_j nuls peuvent être omis).

    Correspondance noms du code ↔ objets mathématiques (listes indexées par r) :
      NF[r]   forme normale {α: G_α} de W_r          JW[r]  polynôme J de W_r = J·P
      JL[r]   polynôme de Λ_r (Λ_r = P Λ_r, donc sa forme normale est {0: JL[r]})
      JWs[a]  polynôme de W_a^*                      N[r], S[r]  polynômes de N_r, S_r
      T[m]    polynôme de T_m = Σ_{a+b=m} W_a S_b    résultat : J_r = polynôme de F_r.
    W_0 = N_0 = S_0 = P ont pour polynôme 1 (M.un) ; Λ_0 = 0 (M.zero).

    Constructions Python utilisées :
      * lambda : « comp = lambda F, G: … » définit une petite fonction comp(F, G) en une
        ligne (wiki/Notions-de-Python.md, §9) ;
      * sum((… for a in range(…) if …), M.zero) : somme des termes produits par la
        parenthèse intérieure (expression génératrice), avec le filtre « if » qui saute
        les produits dont un facteur est nul (simple économie de calcul) ; on part de
        M.zero pour que le résultat soit un polynôme même si la somme est vide ;
      * [ … for r in range(…)] : liste construite par compréhension.
    La version matricielle matrices.calculer_tous_J_mat suit exactement les mêmes étapes :
    toute modification de l'une doit être reportée dans l'autre.
    """
    O = _en_operateurs(O)
    comp = lambda F, G: nx.composer(M, F, G)

    # --- 1. Le sous-espace : W_r (forme normale NF et polynôme JW) et Λ_r ---
    NF = [nx.noyau_P(M)]            # NF[r] : forme normale de W_r
    JW = [M.un]                     # JW[r] : polynôme J de W_r = J·P   (W_0 = P : J = 1)
    JL = [M.zero]                   # JL[r] : polynôme de Λ_r            (Λ_0 = 0)
    for r in range(1, R + 1):
        # A = Σ_j O_j W_{r-j}   (forme normale)
        A = {}
        for j in range(1, r + 1):
            if j in O and NF[r - j]:
                A = nx.additionner(M, A, appliquer(M, O[j], NF[r - j]))
        # Λ_r = P A  : composante α = 0 de A (proj.get renvoie M.zero si elle est absente)
        proj = nx.projection_PN(M, A)
        JL.append(proj.get((0,) * M.n, M.zero))
        # X = Σ_{j=1}^{r-1} W_{r-j} Λ_j  -  A
        # (le terme j = r, W_0 Λ_r = Λ_r, est omis : il est dans Im P et L^{-1}P^⊥ l'annule).
        # Les produits W_{r-j} Λ_j sont calculés comme polynômes (comp), puis la somme est
        # remise en forme normale pour pouvoir lui appliquer L^{-1}P^⊥.
        WL = M.zero
        for j in range(1, r):
            if not JL[j].is_zero() and not JW[r - j].is_zero():
                WL = WL + comp(JW[r - j], JL[j])
        X = nx.additionner(M, nx.forme_normale(M, M.normaliser(WL)), nx.multiplier_coef(M, A, -1))
        # W_r = L^{-1} P^⊥ X
        NF.append(nx.inverse_L_perp(M, X))
        JW.append(nx.developper(M, NF[r]))

    JWs = [nx.adjoint_poly(M, J) for J in JW]           # W_a^*

    # --- 2. N_r = Σ_{a+b=r} W_a^* W_b  et  S = (W^*W)^{-1} ---
    N = [M.un] + [M.normaliser(sum((comp(JWs[a], JW[r - a]) for a in range(r + 1)
                                    if not JWs[a].is_zero() and not JW[r - a].is_zero()), M.zero))
                  for r in range(1, R + 1)]
    S = [M.un]
    for r in range(1, R + 1):
        S.append(M.normaliser(-sum((comp(N[j], S[r - j]) for j in range(1, r + 1)
                                    if not N[j].is_zero() and not S[r - j].is_zero()), M.zero)))

    # --- 3. Π_r = Σ_{m+c=r} T_m W_c^*,  avec  T_m = Σ_{a+b=m} W_a S_b ---
    # (regroupement de la triple somme Σ_{a+b+c=r} W_a S_b W_c^* : on calcule une fois
    #  pour toutes les T_m, puis chaque Π_r ne demande que r+1 compositions)
    T = [M.normaliser(sum((comp(JW[a], S[m - a]) for a in range(m + 1)
                           if not JW[a].is_zero() and not S[m - a].is_zero()), M.zero))
         for m in range(R + 1)]
    return [M.normaliser(sum((comp(T[m], JWs[r - m]) for m in range(r + 1)
                              if not T[m].is_zero() and not JWs[r - m].is_zero()), M.zero))
            for r in range(R + 1)]


def calculer_J(M, r, O, methode="mutualisee"):
    """
    J_r avec F_r = J_r · P.
    methode = "mutualisee" (par défaut, rapide) ou "mots" (ancienne méthode, référence).
    (Avec "mutualisee", on calcule J_0, …, J_r et on ne garde que le dernier : pour
    plusieurs ordres, appeler plutôt calculer_tous_J une seule fois.)
    """
    if methode == "mots":
        return calculer_J_mots(M, r, O)
    return calculer_tous_J(M, r, O)[r]


def coefficient_bergman(M, r, O, methode="mutualisee"):
    """
    b_r = F_{2r}(0,0) = J_{2r}(0,0) · P(0,0)   (4.1.97).
    Version générale (O_r quelconques, a_i quelconques) ; pour un potentiel de Kähler,
    utiliser geometrie.coefficient_bergman_kahler (où P(0,0) = 1).
    """
    return M.normaliser(nx.valeur_en_zero(M, calculer_J(M, 2 * r, O, methode)) * M.P00())
