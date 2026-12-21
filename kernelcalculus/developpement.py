"""
developpement.py — point d'entrée principal : une variété kählérienne en un point,
avec éventuellement un fibré E, et tous les coefficients qu'on peut en tirer.

Utilisation
-----------
    from kernelcalculus import modele_kahler, DeveloppementKahler
    M = modele_kahler(1)
    z, zb = M.z[0], M.zb[0]
    X = DeveloppementKahler(M, psi)                  # φ = π|z|² + ψ ;  E trivial
    X.bergman(2)                                     # b_2(x_0)
    X.toeplitz(f, 1)                                 # b_{1,f}(x_0)
    X.composition(f, g, 1)                           # b_{1,f,g}(x_0)
    X.produit(f, g, 1)                               # C_1(f,g)(x_0)
    X.produit(f, g, 1, degre=2)                      # jet de C_1(f,g) en x_0, jusqu'au degré 2

    X = DeveloppementKahler(M, psi, HE=[[h11, h12], [h21, h22]])   # fibré E de rang 2

Conventions : celles de geometrie.py (ω = (i/2π)∂∂̄φ, volume ω^n/n!, coordonnées
holomorphes centrées en x_0, φ = π|z|² + ψ, ψ = O(|z|³)).  Pour E : matrice de Gram
H_E(z) = (h^E(e_l, e_k))_{kl} dans un repère holomorphe, avec H_E(x_0) = I.  Les symboles
f, g sont des polynômes en z, z̄ (développements de Taylor en x_0) ; pour E non trivial,
des matrices q×q de polynômes, écrites dans le repère holomorphe de E.
Les résultats sont des polynômes en pi, ipi et paramètres (des matrices si E est non
trivial) ; les jets de C_j sont des polynômes en z, z̄, dans le repère holomorphe de E.

Tout est calculé une seule fois : les J_r (le noyau de Bergman) sont gardés en mémoire
et réutilisés par toutes les méthodes.

Ce que fait chaque méthode publique (formules : wiki, Mathématiques (M.12), Fibré E, Toeplitz) :
    bergman(k)          b_k(x_0)       = J_{2k}(0,0)
    toeplitz(f, k)      b_{k,f}(x_0)   = Q_{2k}(f)(0,0)               (Toeplitz, (T.3))
    composition(f,g,k)  b_{k,f,g}(x_0) = Q_{2k}(f,g)(0,0)             (Toeplitz, Corollaire 2.2)
    produit(f,g,k,d)    jet de degré d de C_k(f,g) en x_0              (Toeplitz, Proposition 3.2)
Le calcul lui-même est fait dans le modèle interne (coordonnées u = √π z, a = 2, variables
t, s = π^{-1/2}, r = 1/s : wiki, Architecture, « Modèle utilisateur et modèle interne ») et,
pour E non trivial, dans le repère unitaire e·A(tZ) de E (A = H_E^{-1/2}, voir fibre.py) ;
les résultats sont ramenés au modèle utilisateur (pi, ipi) et au repère holomorphe.

Notions de Python (wiki, Notions de Python) : classe, objet, self, méthode, cache
(« Classes et objets ») ; *symboles (« Fonctions dans des fonctions, lambda »).
"""

from . import noyau as nx
from . import matrices as mx
from .geometrie import (_vers_interne, _depuis_interne, _besoin_r, _traduire, operateurs_kahler, tronquer,
                        verifier_donnee, verifier_ordre, verifier_potentiel)
from .recurrence import calculer_tous_J
from .fibre import operateurs_fibre, avec_t
from .toeplitz import parties_en_t, Q_toeplitz, Q_composition, jets_produit


class DeveloppementKahler:
    """
    Une variété kählérienne en un point x_0 (et éventuellement un fibré E), et les coefficients
    qu'on peut en tirer.

        X = DeveloppementKahler(M, psi)            # M = modele_kahler(n, ...), φ = π|z|² + ψ
        X = DeveloppementKahler(M, psi, HE=H)      # avec un fibré E (matrice de Gram H, H(x_0) = I)
        X.bergman(k)                  # b_k(x_0)
        X.toeplitz(f, k)              # b_{k,f}(x_0)
        X.composition(f, g, k)        # b_{k,f,g}(x_0)
        X.produit(f, g, k, degre=d)   # C_k(f,g) développé en x_0 jusqu'au degré d

    Les méthodes dont le nom commence par « _ » sont internes (elles ne sont pas destinées à
    l'utilisateur).  Voir aussi help(DeveloppementKahler.produit), etc.

    Données gardées dans l'objet (« attributs », self.xxx) :
        M, psi, q, HE        le modèle et les données de l'utilisateur (q = rang de E ;
                             HE = None si E est trivial) ;
        Mi, psi_u, HE_u      les mêmes, traduits dans le modèle interne ;
        _R, _J, _A           le cache : avec R = self._R, _J = [J_0, …, J_R] (matrices q×q),
                             et pour E non trivial _A = (A(tZ), A(tZ)^{-1}) tronqués à t^R ;
                             _R = -1 si rien n'est encore calculé.
    """

    def __init__(self, M, psi, HE=None):
        self.M = M
        self.psi = verifier_potentiel(M, psi)
        self.q = 1 if HE is None else len(HE)
        self.HE = None if HE is None else self._matrice_carree(HE, "h^E")
        self._interne(forcer_r=False)

    # -- contrôle des entrées ----------------------------------------------------
    def _en_poly(self, x, nom="data"):
        """Accepte un polynôme du modèle M, ou un nombre exact -> polynôme constant (voir verifier_donnee)."""
        return verifier_donnee(self.M, x, nom)

    def _matrice_carree(self, A, nom):
        """Contrôle que A est une liste de q listes de q éléments ; convertit chaque élément en polynôme."""
        q = self.q
        if not isinstance(A, list) or len(A) != q or any(not isinstance(l, list) or len(l) != q for l in A):
            raise ValueError(f"{nom} must be a {q}×{q} matrix (list of {q} lists of {q} entries)")
        return [[self._en_poly(x) for x in l] for l in A]

    def _en_matrice(self, f):
        """Symbole -> matrice q×q.  Un symbole scalaire f est compris comme f·Id_E."""
        if isinstance(f, list):
            return self._matrice_carree(f, "the symbol")
        p = self._en_poly(f)
        return [[p if i == j else self.M.zero for j in range(self.q)] for i in range(self.q)]

    def _preparer(self, *symboles):
        """
        Met les symboles sous forme de matrices, et choisit le modèle interne AVANT tout calcul :
        si un symbole contient des puissances de π qui obligent à utiliser r = s^{-1}, on
        reconstruit le modèle interne (et on vide le cache des J_r).
        « *symboles » : la méthode accepte un nombre quelconque de symboles, rangés dans le
        tuple symboles ; elle renvoie la liste des matrices correspondantes, dans le même ordre.
        """
        mats = [self._en_matrice(f) for f in symboles]
        # toutes les cases de toutes les matrices, en une seule liste (compréhension imbriquée)
        polys = [x for F in mats for l in F for x in l]
        if _besoin_r(self.M, polys) and not self.Mi.paires:
            self._interne(forcer_r=True)
        return mats

    # -- modèle interne et cache ---------------------------------------------------
    def _interne(self, forcer_r):
        """
        (Re)construit le modèle interne Mi et y traduit ψ et H_E ; vide le cache.
        forcer_r = True : le modèle interne contient la variable r = 1/s même si ψ et H_E
        n'en ont pas besoin (cas où un symbole en a besoin, voir _preparer).
        """
        # _vers_interne traduit une LISTE de polynômes : on aplatit la matrice H_E (ligne par
        # ligne, q² éléments), puis on la redécoupe en q lignes de q éléments (tranches k*q:(k+1)*q).
        HE_liste = [x for l in self.HE for x in l] if self.HE is not None else []
        self.Mi, self.psi_u, HE_u = _vers_interne(self.M, self.psi, HE_liste, forcer_r=forcer_r)
        q = self.q
        self.HE_u = [HE_u[k * q:(k + 1) * q] for k in range(q)] if self.HE is not None else None
        self._R = -1
        self._J = None
        self._A = None

    def _J_jusqua(self, R):
        """
        Les J_0..J_R (matrices q×q) ; recalculés seulement si R dépasse le cache.
        (F_r = J_r P, avec les O_r de geometrie.py si E est trivial, de fibre.py sinon ;
        récurrence de la Proposition 6.1 du wiki, Mathématiques.)
        """
        if R > self._R:
            Mi = self.Mi
            if self.HE is None:
                O = operateurs_kahler(Mi, self.psi_u, R)
                # cas scalaire : chaque J_r (polynôme) est rangé comme matrice 1×1 [[J_r]],
                # pour que la suite du calcul soit la même que pour E non trivial
                self._J = [[[J]] for J in calculer_tous_J(Mi, R, O)]
                self._A = None
            else:
                O, (A, Ainv) = operateurs_fibre(Mi, self.psi_u, self.HE_u, R)
                self._J = mx.calculer_tous_J_mat(Mi, R, O, self.q)
                self._A = (A, Ainv)
            self._R = R
        return self._J[:R + 1]                     # tranche : les R + 1 premiers éléments

    # -- conversions ---------------------------------------------------------------
    def _sortie(self, A):
        """Résultat renvoyé à l'utilisateur : le polynôme lui-même si E est trivial (matrice 1×1), la matrice sinon."""
        return A[0][0] if self.HE is None else A

    def _symbole_interne(self, F, R):
        """
        Symbole (matrice q×q, déjà passée par _preparer) -> [f_0, …, f_R] : parties homogènes
        de F(tZ), dans les coordonnées internes et le repère unitaire de E.

        Changement de repère : si F agit sur les composantes f dans le repère holomorphe et
        f = A u (u : composantes dans le repère unitaire e·A), alors F agit sur u par
        A^{-1} F A.  On calcule donc A(tZ)^{-1} F(tZ) A(tZ) (séries en t tronquées à t^R),
        puis on sépare les puissances de t (parties_en_t).  En x_0, A = I : la valeur F(x_0)
        est inchangée.
        """
        Mi = self.Mi
        # Traduction de chaque case dans le modèle interne (_traduire ; _preparer a déjà choisi
        # un Mi qui contient r = 1/s si F en a besoin), puis avec_t : F(Z) -> F(tZ).
        Ft = [[avec_t(Mi, _traduire(self.M, Mi, x), R) for x in l] for l in F]
        if self.HE is not None:
            # (_J_jusqua calcule au passage self._A = (A, A^{-1}) jusqu'à l'ordre t^R au moins)
            self._J_jusqua(R)
            A, Ainv = self._A
            A = [[tronquer(Mi, x, R) for x in l] for l in A]
            Ainv = [[tronquer(Mi, x, R) for x in l] for l in Ainv]
            Ft = mx.mat_mul_tronque(Mi, mx.mat_mul(Mi, Ainv, Ft), A, R)
        return parties_en_t(Mi, Ft, R)

    def _valeur(self, A):
        """
        Matrice de polynômes J(Z, Z') du modèle interne -> matrice des valeurs J(0,0), traduites
        dans le modèle utilisateur (s = π^{-1/2} redevient pi, ipi).
        """
        return [[_depuis_interne(self.M, self.Mi, nx.valeur_en_zero(self.Mi, x)) for x in l] for l in A]

    def _jet(self, p, avec_w=False):
        """
        Polynôme en (z, z̄) du modèle interne (coordonnées u = √π z) -> modèle utilisateur.
        avec_w=True : polynôme en (z, z̄, w, w̄) (noyau hors de la diagonale, J_r ou Q_r) ;
        w = √π w' de même, donc le degré compte aussi les exposants de w, w̄.
        La traduction est celle de geometrie._depuis_interne, en gardant les variables
        z, z̄ (nz = 2n) ou z, z̄, w, w̄ (nz = 4n).
        """
        n = self.M.n
        nz = 4 * n if avec_w else 2 * n                  # variables gardées : z, z̄ (et w, w̄)
        return self.M.normaliser(_depuis_interne(self.M, self.Mi, p, nz))

    # -- coefficients --------------------------------------------------------------
    def bergman(self, k):
        """
        b_k(x_0) (matrice q×q si E est non trivial).
        b_k(x_0) = J_{2k}(0,0) (wiki, Mathématiques (M.12) ; Fibré E, Remarque 2.3), écrit dans
        le repère e(x_0) de E (orthonormé, puisque H_E(x_0) = I).
        """
        k = verifier_ordre(k)
        J = self._J_jusqua(2 * k)
        return self._sortie(self._valeur(J[2 * k]))

    def toeplitz(self, f, k):
        """
        b_{k,f}(x_0) :  T_{f,p}(x_0, x_0) = Σ_k b_{k,f} p^{n-k}.
        Calcul : b_{k,f}(x_0) = Q_{2k}(f)(0,0) (wiki, Toeplitz, Proposition 2.1) ; il faut
        f_0, …, f_{2k} et J_0, …, J_{2k}.
        """
        k = verifier_ordre(k)
        R = 2 * k
        (F,) = self._preparer(f)                   # « déballage » de la liste à un élément [F]
        fk = self._symbole_interne(F, R)
        J = self._J_jusqua(R)
        return self._sortie(self._valeur(Q_toeplitz(self.Mi, J, fk, R)[R]))

    def composition(self, f, g, k):
        """
        b_{k,f,g}(x_0) :  (T_{f,p} T_{g,p})(x_0, x_0) = Σ_k b_{k,f,g} p^{n-k}.
        Calcul : b_{k,f,g}(x_0) = Q_{2k}(f,g)(0,0) (wiki, Toeplitz, Corollaire 2.2).
        """
        k = verifier_ordre(k)
        R = 2 * k
        F, G = self._preparer(f, g)
        fk, gk = self._symbole_interne(F, R), self._symbole_interne(G, R)
        J = self._J_jusqua(R)
        Qf, Qg = Q_toeplitz(self.Mi, J, fk, R), Q_toeplitz(self.Mi, J, gk, R)
        return self._sortie(self._valeur(Q_composition(self.Mi, Qf, Qg, R)[R]))

    def produit(self, f, g, k, degre=0):
        """
        C_k(f,g) : T_{f,p} T_{g,p} = Σ_k p^{-k} T_{C_k(f,g),p}.
        degre = 0 : la valeur en x_0 ;  degre = d : le développement de Taylor de C_k(f,g)
        en x_0 jusqu'au degré d (polynôme en z, z̄).

        Calcul (wiki, Toeplitz, Proposition 3.2) : la partie de degré m de C_k est obtenue à
        l'ordre r = 2k + m de la récurrence de toeplitz.jets_produit ; il faut donc aller
        jusqu'à R = 2k + degre.  Les jets sont obtenus dans le repère unitaire de E, puis
        ramenés au repère holomorphe (pour degre = 0 c'est inutile, car A(x_0) = I).
        """
        k = verifier_ordre(k)
        degre = verifier_ordre(degre)
        R = 2 * k + degre
        F, G = self._preparer(f, g)
        fk, gk = self._symbole_interne(F, R), self._symbole_interne(G, R)
        J = self._J_jusqua(R)
        # jets = [(C_k)_0, …, (C_k)_degre] : parties homogènes de C_k (matrices, coordonnées internes)
        jets = jets_produit(self.Mi, J, fk, gk, R)[k][:degre + 1]
        Mi, q = self.Mi, self.q
        if self.HE is not None and degre > 0:
            # repère unitaire -> repère holomorphe :  C_hol = A C A^{-1}  (inverse de _symbole_interne)
            # On reforme la série C(tZ) = Σ_m t^m (C_k)_m, on la conjugue par A(tZ) (tronqué à
            # t^degre), puis on sépare de nouveau les parties homogènes.
            # (« for X in self._A » parcourt le couple (A, A^{-1}), déballé dans A, Ainv.)
            A, Ainv = [[[tronquer(Mi, x, degre) for x in l] for l in X] for X in self._A]
            # (avec_t donne t^m à la partie homogène cm = (C_k)_m, de degré m.)
            serie = mx.mat_zero(Mi, q)
            for cm in jets:
                serie = mx.mat_add(Mi, serie, [[avec_t(Mi, x, degre) for x in l] for l in cm])
            serie = mx.mat_mul_tronque(Mi, mx.mat_mul(Mi, A, serie), Ainv, degre)
            jets = parties_en_t(Mi, serie, degre)
        # Somme des parties homogènes, chacune traduite dans le modèle utilisateur (_jet)
        total = [[self.M.zero for _ in range(q)] for _ in range(q)]
        for cm in jets:
            total = [[self.M.normaliser(total[a][b] + self._jet(cm[a][b])) for b in range(q)] for a in range(q)]
        return self._sortie(total)

    # -- noyaux rescalés (hors de la diagonale) ---------------------------------------------
    def bergman_rescale(self, R):
        """
        [J_0, …, J_R] : polynômes en (z, z̄, w, w̄) tels que, au voisinage de x_0,
            p^{-n} κ^{1/2}(Z/√p) P_p(Z/√p, Z'/√p) κ^{1/2}(Z'/√p) = Σ_{r ≤ R} J_r(Z,Z') P(Z,Z') p^{-r/2} + O(p^{-(R+1)/2}),
        avec w = z' (seconde variable), P(Z,Z') = exp(−π/2 Σ_i (|z_i|² + |w_i|² − 2 z_i w̄_i)) le noyau du
        modèle et κ la densité du volume par rapport à la mesure de Lebesgue (wiki, Toeplitz,
        Hypothèse 2.0 ; Mathématiques, (M.12) : b_k = J_{2k}(0,0)).  Repère unitaire de E si E est donné.
        Repère de L : le repère unitaire e^{pφ°/2} e°^p, où φ° = π|z|² + ψ privé de sa partie
        pluriharmonique (les termes pluriharmoniques de ψ sont ignorés) ; les valeurs sur la diagonale
        et les C_k n'en dépendent pas, le noyau hors de la diagonale si (wiki, Toeplitz, §2).
        """
        R = verifier_ordre(R)
        J = self._J_jusqua(R)
        return [self._sortie([[self._jet(x, avec_w=True) for x in l] for l in A]) for A in J]

    def toeplitz_rescale(self, f, R):
        """
        [Q_0(f), …, Q_R(f)] : même développement pour le noyau de T_{f,p} (wiki, Toeplitz,
        Proposition 2.1, Q_r(f) = Σ_{a+b+k=r} K[J_a, f_k J_b]) ; b_{k,f} = Q_{2k}(f)(0,0) et Q_r(1) = J_r.
        Utilise f jusqu'au degré R.
        """
        R = verifier_ordre(R)
        (F,) = self._preparer(f)
        fk = self._symbole_interne(F, R)
        J = self._J_jusqua(R)
        return [self._sortie([[self._jet(x, avec_w=True) for x in l] for l in A]) for A in Q_toeplitz(self.Mi, J, fk, R)]
