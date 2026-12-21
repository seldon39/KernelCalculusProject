"""
noyau.py — couches 0 et 1 du « kernel calculus » de Ma–Marinescu.

Objet mathématique manipulé
---------------------------
Un NOYAU est une fonction de (Z, Z') ∈ R^{2n} × R^{2n} de la forme

        Σ_α  b^α ( G_α · P(Z, Z') )                              (forme normale)

  * z = (z_1..z_n) : coordonnées complexes de Z ;  w = (w_1..w_n) : celles de Z' ;
  * P : noyau de Bergman du modèle (Ma–Marinescu (4.1.84)) ;
  * b_i = -2 ∂/∂z_i + (a_i/2) z̄_i  agit sur la variable Z ;
  * α ∈ N^n multi-indice,  b^α = b_1^{α_1} ... b_n^{α_n} ;
  * chaque G_α est un polynôme SANS z̄, c.-à-d. G_α ∈ C[z, w, w̄].
C'est l'écriture (M.4) de wiki/Mathematiques.md : existence = Lemme 7.1.1 du livre,
unicité = Proposition 4.2 du wiki (l'unicité n'est pas énoncée dans le livre).

Représentation informatique
---------------------------
Un noyau est un dictionnaire Python  { α : G_α }  (clés absentes = 0) :
  * α est un tuple d'entiers, par ex. (0,) ou (2, 1) ; α[i] est l'exposant de b_{i+1}
    (Python numérote à partir de 0 : l'indice i du code correspond à l'indice
    mathématique i+1, partout dans le programme) ;
  * G_α est un polynôme python-flint (coefficients rationnels exacts).
La gaussienne P n'est jamais stockée : elle est sous-entendue.
Exemples :  {(0,): 1}  est P ;  {(1,): 1/a_1, (0,): w̄_1}  est z̄_1 P  (règle (R2)).
Le dictionnaire vide {} est le noyau nul.

Variables des polynômes (dans cet ordre) :
    z_1..z_n, zb_1..zb_n, w_1..w_n, wb_1..wb_n,   pi, ipi,   paramètres...
  * zb = z̄, wb = w̄ ;
  * pi et ipi représentent π et 1/π (on simplifie pi·ipi = 1 à chaque étape) ;
  * les « paramètres » sont des symboles libres choisis par l'utilisateur
    (par ex. une composante de courbure 'K0').
En interne, python-flint représente un polynôme comme un dictionnaire
{ tuple d'exposants : coefficient } (méthodes p.to_dict() et ctx.from_dict(...)).
Le tuple d'exposants e a une case par variable, dans l'ordre ci-dessus ; d'où les
tranches (sous-tuples) qui reviennent dans tout le fichier :
    e[0:n]     exposants de z        e[n:2n]    exposants de z̄
    e[2n:3n]   exposants de w        e[3n:4n]   exposants de w̄
    e[4n]      exposant de pi        e[4n+1]    exposant de ipi
    e[4n+2:]   exposants des paramètres.
Exemple (n = 1, sans paramètre) : 3 z_1² w̄_1 π  ↔  {(2, 0, 0, 1, 1, 0): 3}.
(Tranches, tuples, dictionnaires, python-flint : voir wiki/Notions-de-Python.md.)

Règles utilisées (Lemme 3.2 de wiki/Mathematiques.md, démontré ; vérifié en plus par
calcul symbolique pour n = 1) :
  (R0) [b_i, b_j^+] = -2 a_i δ_ij
  (R1) b_i^+ (G P) = 0         si G ne contient pas z̄
  (R2) z̄_i P = (1/a_i) b_i P + w̄_i P
  (R3) [g, b_j] = 2 ∂g/∂z_j ; en particulier z_i b_i = b_i z_i + 2, et z̄_i
       commute avec tous les b_j
"""

import operator
from math import comb, factorial

import flint


class Modele:
    """
    Données du modèle en un point : dimension n, valeurs propres a_1..a_n de
    la courbure, et symboles libres.

    Paramètres
    ----------
    n          : dimension complexe.
    a          : liste des a_i.  Chaque a_i est un entier, ou un couple (p, q)
                 pour le rationnel p/q.
    avec_pi    : si True, la valeur propre réelle est a_i · π  (ex. cas Kähler :
                 a = [2], avec_pi=True  donne  a_1 = 2π).
    parametres : liste de noms de symboles libres, par ex. ['c'].
    inverses   : liste de couples (x, y) de noms de paramètres avec x·y = 1
                 (la simplification est faite par normaliser, comme pour pi·ipi).
    conjugues  : liste de couples (x, y) de noms de paramètres complexes conjugués
                 l'un de l'autre (y = x̄). Les paramètres absents de cette liste
                 sont réels.
    avec_i     : si True, ajoute le paramètre 'I' (le nombre i), avec I² = -1.

    Une « classe » est un moule à objets (wiki/Notions-de-Python.md, §7) :
    M = Modele(n=2, a=[1, (5, 3)]) exécute __init__ ci-dessous, et « self » y désigne
    l'objet M en construction.  Attributs principaux de M (« M.x ») :
      M.n, M.nvars        dimension n et nombre total de variables ;
      M.ctx               le « contexte » flint (liste des variables + ordre des monômes) ;
                          tous les polynômes d'un même calcul doivent en provenir ;
      M.z, M.zb, M.w, M.wb  les variables z_i, z̄_i, w_i, w̄_i (tuples de n polynômes) ;
      M.pi, M.ipi         les variables pi, ipi ;  M.par['c'] : le paramètre 'c' ;
      M.zero, M.un        les polynômes constants 0 et 1 ;
      M.c                 les coefficients rationnels c_i (a_i = c_i, ou c_i·π) ;
      M.a, M.inv_a        a_i et 1/a_i, comme polynômes (contenant pi / ipi si avec_pi) ;
      M.position          position de chaque variable (par son nom) dans les tuples d'exposants ;
      M.paires            positions (i, j) des couples de variables inverses (x·y = 1) ;
      M.perm_conj, M.pos_I, M.complexe   données pour conjuguer les coefficients.
    """

    def __init__(self, n=1, a=None, avec_pi=False, parametres=(), inverses=(),
                 conjugues=(), avec_i=False):
        # operator.index : un entier de Python, même si n vient de Sage (Integer) ou de flint
        self.n = n = operator.index(n)
        if isinstance(parametres, str):
            raise TypeError(f"parameters must be a LIST of names, e.g. parameters=[{parametres!r}] (with brackets)")
        if a is None:
            a = [1] * n
        # Coefficient rationnel c_i de a_i  (a_i = c_i, ou a_i = c_i·π si avec_pi).
        # flint.fmpq(*x) « déballe » le couple x = (p, q) : c'est flint.fmpq(p, q) = p/q.
        self.c = [flint.fmpq(*x) if isinstance(x, tuple) else flint.fmpq(x) for x in a]
        self.avec_pi = avec_pi
        self.parametres = list(parametres) + (["I"] if avec_i and "I" not in parametres else [])

        # Noms des variables, dans l'ordre fixé (f"z{i+1}" fabrique la chaîne "z1", "z2"…).
        noms = ([f"z{i+1}" for i in range(n)] + [f"zb{i+1}" for i in range(n)]
                + [f"w{i+1}" for i in range(n)] + [f"wb{i+1}" for i in range(n)]
                + ["pi", "ipi"] + self.parametres)
        # {x for … } construit un ENSEMBLE (pas de répétition) : les noms présents deux fois.
        doublons = sorted({x for x in noms if noms.count(x) > 1})
        if doublons:
            raise ValueError(f"parameter names already used by the program, or repeated: {doublons}; choose other names")
        self.nvars = len(noms)
        self.ctx = flint.fmpq_mpoly_ctx.get(noms, "lex")   # « contexte » : variables + ordre
        g = self.ctx.gens()                                 # les variables, comme polynômes
        # Tranches de g selon l'ordre des noms ci-dessus (g[0:n] = (z_1, …, z_n), etc.).
        self.z, self.zb = g[0:n], g[n:2 * n]
        self.w, self.wb = g[2 * n:3 * n], g[3 * n:4 * n]
        self.pi, self.ipi = g[4 * n], g[4 * n + 1]
        self.par = {nom: g[4 * n + 2 + k] for k, nom in enumerate(self.parametres)}
        self.zero = self.ctx.from_dict({})
        self.un = self.constante(1)

        # self.position : position de chaque variable dans les tuples d'exposants, par son nom ;
        # par exemple position["pi"] = 4n, position["t"] = 4n + 2 dans un modèle kählérien.
        # Les autres fichiers l'utilisent plutôt que d'écrire 4 * n + 2, etc.
        self.position = position = {nom: k for k, nom in enumerate(noms)}
        # Couples de positions (i, j) de variables inverses l'une de l'autre.
        # (Une ligne terminée par « \ » continue sur la ligne suivante.)
        self.paires = ([(position["pi"], position["ipi"])] if avec_pi else []) + \
                      [(position[x], position[y]) for (x, y) in inverses]
        # Conjugaison des coefficients : permutation des positions des paramètres
        # conjugués, et signe (-1)^(exposant de I).  perm_conj est la liste
        # [0, 1, …, nvars-1] dans laquelle on échange les positions de x et de y pour
        # chaque couple (x, y) de `conjugues` (voir conj_coefficients).
        self.conjugues = list(conjugues)
        self.perm_conj = list(range(self.nvars))
        for (x, y) in conjugues:
            self.perm_conj[position[x]], self.perm_conj[position[y]] = position[y], position[x]
        self.pos_I = position.get("I")                 # position de I, ou None s'il n'y en a pas
        self.complexe = bool(conjugues) or self.pos_I is not None   # coefficients non réels possibles ?

        # a_i et 1/a_i sous forme de polynômes (exacts).
        if avec_pi:
            self.a = [ci * self.pi for ci in self.c]
            self.inv_a = [self.ipi * (1 / ci) for ci in self.c]
        else:
            self.a = [self.constante(ci) for ci in self.c]
            self.inv_a = [self.constante(1 / ci) for ci in self.c]

    # -- petits outils ------------------------------------------------------
    def constante(self, c):
        """Le polynôme constant c."""
        return self.ctx.from_dict({(0,) * self.nvars: c})

    def normaliser(self, p):
        """
        Remplace x·y par 1 dans chaque monôme, pour chaque couple de variables
        inverses (pi·ipi si avec_pi=True, et les couples de `inverses`), et
        remplace I² par -1 si le paramètre I existe.
        Sans couple déclaré ni I (cas le plus fréquent), ne fait rien et ne coûte rien.

        « Normaliser » a ici un sens purement algébrique : écrire chaque monôme sous une
        forme réduite unique, pour que deux polynômes égaux (par ex. pi·ipi et 1)
        soient aussi égaux pour flint (comparaison ==, test is_zero()).
        Méthode, monôme par monôme (e = tuple d'exposants, c = coefficient) :
          * pour un couple (i, j) : on retranche m = min(e[i], e[j]) aux deux exposants
            (pi^3 ipi^1 devient pi^2) ;
          * pour I : I^k = (-1)^{k//2} I^{k mod 2}  (// : quotient entier, % : reste).
        Les monômes devenus égaux sont additionnés, les coefficients nuls supprimés.
        """
        kI = self.pos_I
        if not self.paires and kI is None:
            return p
        # Test rapide, sans parcourir les monômes : p.degrees() donne, pour chaque variable, son
        # plus grand exposant dans p (calculé par flint).  Si, pour chaque couple, l'une des deux
        # variables est absente de p, et si I n'apparaît qu'à la puissance ≤ 1, aucun monôme ne
        # peut être simplifié.  C'est de loin le cas le plus fréquent (mesuré : tous les appels du
        # calcul de b_4 sur ℂP³), et ce test évite de recopier p dans un dictionnaire.
        deg = p.degrees()
        if all(min(deg[i], deg[j]) == 0 for (i, j) in self.paires) and (kI is None or deg[kI] < 2):
            return p
        d = p.to_dict()
        # Test monôme par monôme : y a-t-il au moins un monôme contenant à la fois x et y, ou I² ?
        # (« for e in d » parcourt les clés du dictionnaire, ici les tuples d'exposants.)
        if not any(e[i] and e[j] for e in d for (i, j) in self.paires) and \
                not (kI is not None and any(e[kI] >= 2 for e in d)):      # rien à simplifier
            return p
        res = {}
        for e, c in d.items():
            e2 = list(e)                                 # un tuple n'est pas modifiable : on copie en liste
            for (i, j) in self.paires:
                m = min(e2[i], e2[j])
                e2[i] -= m
                e2[j] -= m
            if kI is not None and e2[kI] >= 2:           # I² = -1
                if (e2[kI] // 2) % 2:
                    c = -c
                e2[kI] %= 2
            e2 = tuple(e2)
            res[e2] = res.get(e2, 0) + c
        return self.ctx.from_dict({e: c for e, c in res.items() if c != 0})

    def conj_coefficients(self, p):
        """
        Conjugue les COEFFICIENTS de p (paramètres conjugués échangés, I -> -I),
        sans toucher aux variables z, z̄, w, w̄. Identité si tout est réel.
        (Les nombres rationnels, pi et ipi sont réels.)
        Pour un monôme d'exposants e, le nouvel exposant en position k est l'ancien
        exposant en position perm_conj[k] : comme perm_conj échange les positions de x et
        de y = x̄, cela remplace x par x̄ et x̄ par x.  Si l'exposant de I est impair, le
        coefficient change de signe (conj(I) = -I).
        Pour conjuguer AUSSI les variables : conjuguer (z ↔ z̄) et adjoint_poly (noyau adjoint).
        """
        if not self.complexe:
            return p
        kI, perm = self.pos_I, self.perm_conj
        res = {}
        for e, c in p.to_dict().items():
            e2 = tuple(e[perm[k]] for k in range(self.nvars))
            if kI is not None and e[kI] % 2:
                c = -c
            res[e2] = res.get(e2, 0) + c
        return self.ctx.from_dict(res)

    def conjuguer(self, p):
        """
        Conjugué complexe de p vu comme fonction de z : on échange les exposants de z et de z̄
        dans chaque monôme (z^a z̄^b ↦ z^b z̄^a ; e[n:2n] + e[:n] + e[2n:] est une concaténation
        de tuples), puis on conjugue les coefficients (conj_coefficients).  Les exposants de
        w, w̄ ne sont pas touchés.  p est réel si conjuguer(p) = p (après normaliser).
        (Le noyau adjoint, qui échange en plus Z et Z', est adjoint_poly.)
        """
        n = self.n
        return self.conj_coefficients(self.ctx.from_dict(
            {e[n:2 * n] + e[:n] + e[2 * n:]: c for e, c in p.to_dict().items()}))

    def P00(self):
        """
        Valeur P(0,0) = Π a_i / (2π), comme polynôme (pi, ipi)  (d'après (M.3)).
        Calcul : (Π_i a_i) · (ipi/2)^n, puis simplification pi·ipi = 1.
        Dans le cas kählérien (a_i = 2π) on trouve 1.
        """
        v = self.un
        for ai in self.a:
            v = v * ai
        return self.normaliser(v * (self.ipi * flint.fmpq(1, 2)) ** self.n)

    # noms anglais (kernelcalculus.english) : M.normalize(p), M.constant(c), M.one
    normalize = normaliser
    constant = constante
    conjugate_coefficients = conj_coefficients

    @property
    def one(self):
        return self.un


# ---------------------------------------------------------------------------
#  Outils sur les dictionnaires {α: G}
# ---------------------------------------------------------------------------

def _ajouter(M, noyau, alpha, G):
    """
    Ajoute G à la composante α (en place), en simplifiant pi·ipi et en supprimant les zéros.
    « En place » : le dictionnaire `noyau` reçu est modifié directement, rien n'est
    renvoyé.  C'est l'outil de base de toutes les fonctions qui construisent un noyau :
    il garantit qu'aucune clé ne porte un polynôme nul (représentation creuse).
    """
    G = M.normaliser(G)
    if G.is_zero():
        return
    s = noyau[alpha] + G if alpha in noyau else G
    if s.is_zero():
        noyau.pop(alpha, None)
    else:
        noyau[alpha] = s


def _decaler(alpha, i, k):
    """Le multi-indice α + k·e_i  (k peut valoir -1 : α - e_i).  Renvoie un nouveau tuple."""
    l = list(alpha)
    l[i] += k
    return tuple(l)


def noyau_P(M):
    """Le noyau P lui-même :  {(0,…,0): 1}."""
    return {(0,) * M.n: M.un}


def additionner(M, *noyaux):
    """
    Somme de plusieurs noyaux.
    L'étoile de « *noyaux » permet d'appeler la fonction avec un nombre quelconque de
    noyaux : additionner(M, K1, K2, K3) ; dans la fonction, `noyaux` est le tuple (K1, K2, K3).
    Les noyaux reçus ne sont pas modifiés (on construit un nouveau dictionnaire).
    """
    res = {}
    for K in noyaux:
        for al, G in K.items():
            _ajouter(M, res, al, G)
    return res


def multiplier_coef(M, noyau, c):
    """
    Multiplie un noyau par un coefficient c (nombre ou polynôme en pi, paramètres…) :
    Σ b^α(G_α P) ↦ Σ b^α(c G_α P).
    Attention : ce n'est correct que si c ne contient ni z ni z̄ (c commute alors avec
    les b_i, et c·G_α reste sans z̄) ; c peut contenir w, w̄, pi, ipi, paramètres.
    Pour multiplier par z_i ou z̄_i, utiliser multiplier_z / multiplier_zb.
    """
    res = {}
    for al, G in noyau.items():
        _ajouter(M, res, al, G * c)
    return res


# ---------------------------------------------------------------------------
#  Couche 0 : actions élémentaires sur un noyau en forme normale
#  (Remarque 4.4 de wiki/Mathematiques.md).  Chaque fonction reçoit un noyau
#  {α: G_α} et renvoie le noyau transformé, sans modifier celui qu'elle reçoit.
#  Toutes ont la même forme d'appel (M, noyau, i) : c'est ce qui permet à
#  operateurs.py de les ranger dans une table et de les appeler indifféremment.
# ---------------------------------------------------------------------------

def appliquer_b(M, noyau, i):
    """
    b_i · Σ b^α(G_α P) = Σ b^{α+e_i}(G_α P)   (les b_j commutent entre eux).
    Il suffit d'augmenter α_i de 1 dans chaque clé ; les G_α sont inchangés.
    (M n'est pas utilisé : il est là pour que toutes les actions s'appellent de la même façon.)
    La ligne de code est une « compréhension de dictionnaire » : elle construit
    {nouvelle clé : valeur} pour chaque couple (α, G) du noyau (wiki/Notions-de-Python.md, §6).
    """
    return {_decaler(al, i, 1): G for al, G in noyau.items()}


def appliquer_bplus(M, noyau, i):
    """
    b_i^+ · b^α (G P) = 2 a_i α_i · b^{α-e_i}(G P).
    Preuve : (R0) donne b_i^+ b_i^m = b_i^m b_i^+ + 2 a_i m b_i^{m-1}, puis (R1).
    Les composantes avec α_i = 0 disparaissent (b_i^+ (G P) = 0).
    """
    res = {}
    for al, G in noyau.items():
        m = al[i]
        if m > 0:
            _ajouter(M, res, _decaler(al, i, -1), G * M.a[i] * (2 * m))
    return res


def multiplier_z(M, noyau, i):
    """
    z_i · b^α (G P) = b^α (z_i G P) + 2 α_i b^{α-e_i}(G P).
    Preuve : (R3) donne z_i b_i^m = b_i^m z_i + 2 m b_i^{m-1}, et z_i commute avec b_j (j ≠ i).
    Dans le code : la composante α reçoit z_i·G (ligne 1), et si α_i = m > 0 la
    composante α - e_i reçoit 2m·G (ligne 2).
    """
    res = {}
    for al, G in noyau.items():
        _ajouter(M, res, al, G * M.z[i])
        m = al[i]
        if m > 0:
            _ajouter(M, res, _decaler(al, i, -1), G * (2 * m))
    return res


def multiplier_zb(M, noyau, i):
    """
    z̄_i · b^α (G P) = (1/a_i) b^{α+e_i}(G P) + b^α( ((2/a_i) ∂G/∂z_i + w̄_i G) P ).
    Preuve : z̄_i commute avec les b_j ; (R2) ; puis G b_i = b_i G + 2 ∂G/∂z_i.
    C'est la formule (M.5) de wiki/Mathematiques.md, appliquée sous b^α.
    Dans le code : la composante α + e_i reçoit G/a_i, la composante α reçoit
    (2/a_i) ∂G/∂z_i + w̄_i G.  G.derivative(k) est la dérivée partielle de G par rapport
    à la k-ième variable du contexte ; z_1..z_n sont les n premières variables, donc z_i est
    la variable numéro i.
    """
    res = {}
    for al, G in noyau.items():
        _ajouter(M, res, _decaler(al, i, 1), G * M.inv_a[i])
        dG = G.derivative(i)                       # ∂G/∂z_i  (z_i : variable numéro i)
        _ajouter(M, res, al, dG * M.inv_a[i] * 2 + G * M.wb[i])
    return res


def multiplier_monome(M, noyau, e):
    """
    Multiplication par le monôme z^a z̄^b, où e = (a_1..a_n, b_1..b_n).
    Les multiplications commutent entre elles : on applique simplement a_i fois
    multiplier_z et b_i fois multiplier_zb.
    (Ici « a » et « b » sont des multi-indices d'exposants : ne pas confondre avec les
    valeurs propres a_i du modèle ni avec les opérateurs b_i.  Le 3e argument porte le nom
    « e » et non « i » parce que c'est un tuple, mais il occupe la même place que le i
    des autres actions.)
    """
    n = M.n
    for i in range(n):
        for _ in range(e[i]):
            noyau = multiplier_z(M, noyau, i)
        for _ in range(e[n + i]):
            noyau = multiplier_zb(M, noyau, i)
    return noyau


# ---------------------------------------------------------------------------
#  Mise en forme normale de h(Z, Z') · P
# ---------------------------------------------------------------------------

def forme_normale(M, h):
    """
    Forme normale de h · P (h polynôme quelconque) : renvoie le dictionnaire {α: G_α}
    de (M.4).  C'est la preuve d'existence de la Proposition 4.2 (wiki/Mathematiques.md).
    On écrit h = Σ_q z̄^q h_q (h_q sans z̄) ; h_q P est déjà normal ({0: h_q}) ;
    on le multiplie q_i fois par z̄_i avec multiplier_zb.

    Étape 1 : `groupes` est un dictionnaire { q : {exposants: coefficient} } qui range
    les monômes de h selon leur puissance q de z̄ (tranche e[n:2n] du tuple d'exposants) ;
    `reste` est le même monôme où l'on a mis à 0 les exposants de z̄.
    groupes.setdefault(q, {}) crée groupes[q] = {} si la clé q n'existe pas encore.
    Étape 2 : pour chaque q, on fabrique h_q (M.ctx.from_dict), on part du noyau {0: h_q}
    et on applique multiplier_zb ; on additionne les résultats.
    """
    n = M.n
    groupes = {}
    for exps, c in h.to_dict().items():
        q = exps[n:2 * n]                                  # puissances de z̄
        reste = exps[:n] + (0,) * n + exps[2 * n:]         # le même monôme sans z̄
        groupes.setdefault(q, {})
        groupes[q][reste] = groupes[q].get(reste, 0) + c
    res = {}
    for q, termes in groupes.items():
        K = {(0,) * n: M.ctx.from_dict(termes)}
        for i in range(n):
            for _ in range(q[i]):
                K = multiplier_zb(M, K, i)
        for al, G in K.items():
            _ajouter(M, res, al, G)
    return res


def developper(M, noyau):
    """
    Opération inverse : Σ b^α(G_α P) = J·P ; renvoie le polynôme J.
    On utilise  b_i(J P) = ( -2 ∂J/∂z_i + a_i (z̄_i - w̄_i) J ) P,
    conséquence de b_i P = a_i (z̄_i - w̄_i) P  (cf. (7.1.7) du livre ; (4.1.108) pour
    a_i = 2π ; preuve de (R2) dans wiki/Mathematiques.md).
    Dans le code : pour chaque composante (α, G), on part de T = G et on applique α_i
    fois la formule ci-dessus pour chaque i (T ↦ polynôme de b_i(T P)) ; J est la somme
    des T obtenus.  Le résultat contient en général z̄ : ce n'est plus une forme normale,
    c'est le polynôme J_r de F_r = J_r P, prêt à être composé (composer) ou évalué.
    """
    J = M.zero
    for al, G in noyau.items():
        T = G
        for i in range(M.n):
            for _ in range(al[i]):
                # T.derivative(i) = ∂T/∂z_i  (z_i est la variable numéro i)
                T = M.normaliser(T.derivative(i) * (-2) + T * M.a[i] * (M.zb[i] - M.wb[i]))
        J = J + T
    return M.normaliser(J)


# ---------------------------------------------------------------------------
#  Couche 1 : projections, adjoint, composition
# ---------------------------------------------------------------------------

def projection_PN(M, noyau):
    """
    P ∘ (noyau) : garde la composante α = 0 (Ma–Marinescu (7.1.4) ; Corollaire 4.3 du wiki,
    P∘(FP) = G_0 P).  Renvoie {0: G_0}, ou {} si cette composante est nulle.
    """
    zero = (0,) * M.n
    return {zero: noyau[zero]} if zero in noyau else {}


def inverse_L_perp(M, noyau):
    """
    L^{-1} P^⊥ : b^α(G P) est vecteur propre de L = Σ b_i b_i^+ pour la valeur
    propre 2<α, a> ; on divise par elle et on supprime α = 0.
    C'est la seconde formule de (M.6) (Corollaire 4.3 de wiki/Mathematiques.md).
    Dans le code, a_i = c_i (ou c_i·π si M.avec_pi) : on calcule s = <α, c> en rationnel,
    puis 1/(2<α,a>) = 1/(2s) (multiplié par ipi si avec_pi).
    « any(al) » est vrai dès qu'un α_i est non nul, c.-à-d. α ≠ 0.
    sum((… for i in …), flint.fmpq(0)) additionne les termes en partant du rationnel 0.
    """
    res = {}
    for al, G in noyau.items():
        if any(al):
            s = sum((M.c[i] * al[i] for i in range(M.n)), flint.fmpq(0))   # <α, c>
            inv = (M.ipi if M.avec_pi else M.un) * (1 / (2 * s))            # 1 / (2<α,a>)
            _ajouter(M, res, al, G * inv)
    return res


def adjoint_poly(M, J):
    """
    Noyau adjoint : (J P)^*(Z, Z') = conj( J(Z', Z) ) P(Z, Z').
    Le monôme z^a z̄^b w^c w̄^d devient z^d z̄^c w^b w̄^a, et les coefficients sont
    conjugués (paramètres conjugués échangés, I -> -I ; pi est réel).
    (On a utilisé conj(P(Z', Z)) = P(Z, Z') : P est autoadjoint.  Échanger Z et Z' donne
    w^a w̄^b z^c z̄^d, puis conjuguer donne z^d z̄^c w^b w̄^a.)
    Dans le code, A, B, C, D sont les tranches d'exposants de z, z̄, w, w̄, et le nouveau
    tuple est la concaténation D + C + B + A suivie des exposants inchangés de pi, ipi et
    des paramètres (« + » sur des tuples = mise bout à bout).
    """
    n = M.n
    res = {}
    for e, c in J.to_dict().items():
        A, B, C, D = e[0:n], e[n:2 * n], e[2 * n:3 * n], e[3 * n:4 * n]
        res[D + C + B + A + e[4 * n:]] = c
    return M.conj_coefficients(M.ctx.from_dict(res))


def _centre(M, h):
    """
    Polynôme H tel que  P ∘ (z^h P) ∘ … = H · P,  c.-à-d. la composante α = 0 de la
    forme normale de (monôme z^a z̄^b) · P, où h = (a_1..a_n, b_1..b_n).
    Autrement dit  P ∘ (z^a z̄^b P) = H · P : c'est le « H » de (M.7) quand f_2 g_1 est
    le monôme z^a z̄^b.
    Le résultat ne dépend que du modèle et de h : on le garde dans un cache attaché
    au modèle (M._cache_centre), partagé par tous les appels à composer.

    Cache (ou « mémoïsation ») : un dictionnaire { h : H } des résultats déjà calculés ;
    on ne calcule H qu'au premier appel avec ce h, ensuite on le relit.
    M.__dict__ est le dictionnaire des attributs de l'objet M ;
    M.__dict__.setdefault("_cache_centre", {}) renvoie M._cache_centre en le créant
    (vide) s'il n'existe pas encore.
    """
    cache = M.__dict__.setdefault("_cache_centre", {})
    if h not in cache:
        cache[h] = _centre_wick(M, h)
    return cache[h]


def _centre_forme_normale(M, h):
    """
    Même résultat que _centre, calculé par la forme normale (sert de contrôle, dans
    tests/tests_couche1.py).  Le tuple d'exposants du monôme est h complété par des 0
    (pour w, w̄, pi, ipi et les paramètres).
    """
    hp = M.ctx.from_dict({h + (0,) * (M.nvars - 2 * M.n): 1})
    return projection_PN(M, forme_normale(M, hp)).get((0,) * M.n, M.zero)


def _centre_wick(M, h):
    """
    Formule fermée (formule de Wick pour la gaussienne complexe), pour h = (p_1..p_n, q_1..q_n)
    (exposants : à ne pas confondre avec les valeurs propres a_i du modèle) :
        P ∘ (z^p z̄^q P) = Π_i  Σ_{k=0}^{min(p_i,q_i)}  C(p_i,k) C(q_i,k) k! (2/a_i)^k
                                   z_i^{p_i-k}  w̄_i^{q_i-k}   ·  P.
    Justification : P∘(hP)(Z,Z') = ∫ P(Z,U) h(U) P(U,Z') dU, et la mesure
    P(Z,U)P(U,Z')dU / P(Z,Z') est une gaussienne complexe en u de « moyennes »
    E[u_i] = z_i, E[ū_i] = w̄_i et de covariance E[(u_i - z_i)(ū_i - w̄_i)] = 2/a_i.
    Le développement du binôme donne la formule (ici  2/a_i = M.inv_a[i]·2).
    Vérification sur un cas : p = q = 1 (n = 1) donne z w̄ + 2/a, c'est-à-dire
    K[w̄, z] = z w̄ + 2/a  (Exemple 5.2 du wiki, (7.1.11) du livre).
    La formule est contrôlée contre _centre_forme_normale dans tests/tests_couche1.py.

    Dans le code : `res` est le produit sur i des facteurs ; pour chaque i, `facteur`
    est la somme sur k, et `sk` vaut (2/a_i)^k (mis à jour en le multipliant par s à
    chaque tour).  comb(p, k) est le coefficient binomial C(p, k), factorial(k) = k!
    (fonctions du module standard `math`, importées en tête du fichier).
    """
    n = M.n
    res = M.un
    for i in range(n):
        p, q = h[i], h[n + i]                          # exposants de z_i et de z̄_i
        s = M.normaliser(M.inv_a[i] * 2)               # 2/a_i  (contient ipi si a_i = c·π)
        facteur = M.zero
        sk = M.un
        for k in range(min(p, q) + 1):
            if k:
                sk = M.normaliser(sk * s)
            facteur = facteur + sk * (comb(p, k) * comb(q, k) * factorial(k)) \
                * M.z[i] ** (p - k) * M.wb[i] ** (q - k)
        res = M.normaliser(res * facteur)
    return res


def composer(M, F, G):
    """
    K[F, G] :  (FP) ∘ (GP) = K[F, G] · P   (Ma–Marinescu (7.1.6)).

    L'opérateur de noyau f1(Z) f2(Z') P(Z,Z') est « multiplier par f2, projeter,
    multiplier par f1 ». En écrivant F = Σ f1 f2 et G = Σ g1 g2 :
        (FP)∘(GP) = Σ f1 · [P ∘ (f2 g1) ∘ P] · g2,
    et le crochet central ne dépend que du monôme f2·g1 (fonction _centre).

    Pour aller vite, on REGROUPE :
      * les monômes de F selon leur partie en Z'  (exposants de w, w̄) :
            F = Σ_{e2} Fg[e2](Z, coefficients) · w^{e2}
      * les monômes de G selon leur partie en Z   (exposants de z, z̄) :
            G = Σ_{e1} z^{e1} · Gg[e1](Z', coefficients)
    Alors  K[F,G] = Σ_{e2, e1} Fg[e2] · centre(e2 + e1) · Gg[e1] :
    une seule multiplication flint (en C) par couple de groupes, au lieu d'une
    par couple de monômes.

    Lien avec (M.7) : pour f_2 = w^c w̄^d (monôme de F en Z') et g_1 = z^a z̄^b
    (monôme de G en Z), le produit f_2 g_1, vu comme fonction de la variable
    d'intégration, est le monôme z^{a+c} z̄^{b+d} ; son tuple d'exposants (taille 2n,
    ordre « z puis z̄ ») est la somme terme à terme des tuples e2 = (c, d) et e1 = (a, b).
    C'est ce que calcule  tuple(x + y for x, y in zip(e2, e1))  (zip parcourt les deux
    tuples en parallèle).
    Clés des regroupements :
      * Fg : clé = exposants (w, w̄) du monôme de F (tranche e[2n:4n]) ; valeur = la
        partie restante (z, z̄, pi, ipi, paramètres), les exposants de w, w̄ étant remis à 0 ;
      * Gg : clé = exposants (z, z̄) du monôme de G (tranche e[0:2n]) ; valeur = la
        partie restante (w, w̄, pi, ipi, paramètres), les exposants de z, z̄ étant remis à 0.
    (Fg.setdefault(cle, {})[…] = c crée le sous-dictionnaire au besoin puis y range le monôme.)
    """
    n = M.n
    zeros2n = (0,) * (2 * n)
    # Regroupement de F selon la partie en (w, w̄)
    Fg = {}
    for e, c in F.to_dict().items():
        cle = e[2 * n:4 * n]
        Fg.setdefault(cle, {})[e[:2 * n] + zeros2n + e[4 * n:]] = c
    # Regroupement de G selon la partie en (z, z̄)
    Gg = {}
    for e, c in G.to_dict().items():
        cle = e[:2 * n]
        Gg.setdefault(cle, {})[zeros2n + e[2 * n:]] = c
    # Chaque sous-dictionnaire {exposants: coefficient} devient un polynôme flint.
    Fg = {k: M.ctx.from_dict(d) for k, d in Fg.items()}
    Gg = {k: M.ctx.from_dict(d) for k, d in Gg.items()}
    res = M.zero
    for e2, f in Fg.items():
        somme = M.zero                          # Σ_{e1} centre(e2 + e1) · Gg[e1]
        for e1, g in Gg.items():
            # (H n'est jamais nul : le terme k = 0 de la formule de Wick est le monôme z^p w̄^q.)
            H = _centre(M, tuple(x + y for x, y in zip(e2, e1)))
            somme = somme + H * g
        if not somme.is_zero():
            res = res + f * somme
    return M.normaliser(res)


def valeur_en_zero(M, J):
    """
    J(0, 0) : on garde les monômes sans z, z̄, w, w̄ (reste : pi, ipi, paramètres).
    « not any(e[:4n]) » est vrai si les 4n premiers exposants (z, z̄, w, w̄) sont nuls.
    Le résultat est encore un polynôme du contexte M (constant en Z, Z').
    """
    n = M.n
    return M.ctx.from_dict({e: c for e, c in J.to_dict().items() if not any(e[:4 * n])})
