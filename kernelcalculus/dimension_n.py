"""
dimension_n.py — EXPÉRIMENTAL : formules générales, en dimension n quelconque, des coefficients
b_k du noyau de Bergman, b_{k,f} des opérateurs de Toeplitz et C_k(f,g) de leur produit (E trivial,
cas kählérien), écrites avec la courbure, dans les notations de Ma–Marinescu.

    from kernelcalculus.dimension_n import bergman_general, toeplitz_general, toeplitz_product_general
    bergman_general(2)           # Jupyter : b_2 = 1/π² (−Δr^X/48 + |R^{TX}|²/96 − |Ric_ω|²/24 + (r^X)²/128)
    toeplitz_general(1)          # b_{1,f} = 1/π (r^X f/8 − Δf/4)
    toeplitz_product_general(1)  # C_1(f,g) = −(1/2π) ⟨∂f, ∂̄g⟩_ω
    bergman_general(3).evaluate(X)   # valeur sur une variété X (module evaluation.py)

Ce module n'utilise PAS le calcul de Ma–Marinescu du reste du paquet : celui-ci sert de contrôle
indépendant (tests/tests_dimension_n.py, qui compare aussi avec Engliš, Lu, Ma–Marinescu et ℂPⁿ).
Temps : b_5 ~2 s, b_{5,f} ~4 s, b_6 ~1 min.

Méthode
-------
1. Graphes (H. Xu, CMP 314 (2012), arXiv:1103.3060 ; LMP 101 (2012), arXiv:1103.4175).
   En K-coordonnées (wiki, Formules universelles, (U.1)), un invariant est une contraction
   complète des dérivées Φ_{p,q} = ∂^p ∂̄^q φ(0) (p, q ≥ 2) et, pour Toeplitz, des dérivées
   ∂^p ∂̄^q f(0) : c'est un graphe orienté (un sommet par facteur ; une arête u → v contracte un
   indice holomorphe de u avec un indice antiholomorphe de v).  Xu démontre
        b_k = Σ_G z(G) G,   z(G) = −det(A − I)/|Aut G| si G est fortement connexe,
   z multiplicatif sur les composantes connexes (divisé par les permutations des composantes
   identiques), z = 0 si une composante n'est pas fortement connexe ; et pour la transformée de
   Berezin  Q_j f = Σ_Γ det(A(Γ⁻) − I)/|Aut Γ| Γ  (graphes pointés fortement connexes), d'où
        b_{k,f} = Σ_j b_{k−j} Q_j f      (T_{f,p}(x,x) = P_p(x,x) · (I_p f)(x)).
   Pour le produit T_{f,p} T_{g,p} = Σ_k p^{−k} T_{C_k(f,g),p}, formule de Gammelgaard sous la forme
   de Xu (arXiv:1204.2259, Théorème 1.1) : C_k = Σ_{Γ ∈ G_BT(k)} (−1)^{|E|}/|Aut Γ| D_Γ(f, g).
   Ici b_k est celui du paquet (normalisation de Lu, ω = (i/2π) ∂∂̄φ, volume ω^n/n!).

2. Passage à la courbure.  Un invariant de courbure est une contraction complète des tenseurs
        T_{p,q} = R_{i j̄ k l̄ ; m_1 … m_{p−2} n̄_1 … n̄_{q−2}}   (dérivées holomorphes d'abord)
   et f_{; m_1 … m_p n̄_1 … n̄_q}.  T est symétrique en ses p indices holomorphes (Bianchi, et
   [∇_m, ∇_m'] = 0), en (j̄, l̄) et en (n̄_1 … n̄_{q−2}) : trois « ports » H, A, D.  On calcule la
   valeur de T au centre des K-coordonnées comme combinaison de graphes ouverts en Φ (les
   « pattes » libres sont les indices de T), par récurrence sur les dérivées covariantes :
   tous les champs (g^{-1}, Γ, R, ∇…R) sont représentés par leurs jets au centre (règle de
   Leibniz), ce qui évite de développer des expressions gigantesques.
   Chaque graphe G donne un invariant de courbure I(G) (même graphe, sommets Φ remplacés par T) ;
   I(G) = (−1)^{|V|} G + (graphes à plus de sommets) : le changement de base est triangulaire.
   Exception : un sommet seul dont toutes les arêtes sont des boucles devient Δ^a ρ (ou Δ^a f).
   Tout ce calcul est fait dans la normalisation de Lu (g = ∂∂̄φ, ρ, Δ = g^{j̄i}∂_i∂_j̄, repère
   unitaire de g) ; le passage aux notations de Ma–Marinescu n'intervient qu'à l'affichage.

3. Affichage (style 'MM') : une seule notation, celle de Ma–Marinescu (arXiv:1009.4405, §0, §3).
   Notation intrinsèque quand elle existe chez eux : r^X, Δ (Laplacien positif), |R^{TX}|²,
   |Ric_ω|², appariements ⟨α, β⟩_ω des formes ∂u, ∂̄u, ∂∂̄u, D^{1,0}∂u, D^{0,1}∂̄u, Ric_ω,
   ∂f ∧ ∂̄g.  Sinon, composantes en x_0 dans leurs coordonnées (g^{TX}(∂_i, ∂_j̄) = δ_ij/2,
   Ric_{i j̄} = 2 R_{i j̄ k k̄}, r^X = 8 R_{i ī k k̄}, comme dans leur (0.9)).  Avec g = 2π g^{TX}
   (wiki, Conventions), un invariant de poids 2j vaut (2π)^{−j} fois son analogue écrit avec
   g^{TX}, d'où le facteur 1/π^k.  On retrouve mot pour mot b_2 (0.8), b_{1,f}, b_{2,f}
   ((0.13)–(0.14)), C_1, C_2 ((0.20)–(0.21)).

Structures de données
---------------------
Un « graphe ouvert » : sommets de type 'P' (dérivée de φ) ou 'F' (dérivée de f), matrice
d'adjacence, pattes libres rangées par port (nombre de pattes de chaque port à chaque sommet),
et « traversées » (port sortant, port entrant) : un δ qui relie directement deux pattes libres.
Un port est symétrique : l'expression représente le tenseur symétrisé sur les pattes du port.
Une expression est un dictionnaire {forme canonique du graphe : coefficient fmpq}.
"""

import re
from functools import lru_cache
from itertools import permutations, product
from math import factorial
import flint
from flint import fmpq

# Ports dont les pattes sont des indices holomorphes covariants (ou antiholomorphes
# contravariants) : elles se contractent avec une patte d'un port « entrant ».
#   d / db : dérivées partielles ∂ / ∂̄ des jets ; ho / hi : indices de g^{-1} ;
#   ma, s : Γ^s_{ma} ; nb, sb : Γ̄^{s̄}_{n̄ b̄} (nD, nA : ses deux pattes séparées) ;
#   lb, lo : indice de ∂g contracté avec g^{-1} dans Γ, Γ̄ ; pb, mo : idem dans R ;
#   H, A, D : ports de T ; x, y : Laplacien.
_SORTANTS = {"d", "ho", "ma", "H", "sb", "lo", "mo", "x"}


def _nom_port(p):
    """Nom de base d'un port (les ports préfixés sont des tuples (i, nom))."""
    return p[-1] if isinstance(p, tuple) else p


# ======================================================================================
# 1. Graphes ouverts : structure, forme canonique, opérations élémentaires
# ======================================================================================

class Graphe:
    """Graphe ouvert modifiable (voir l'en-tête du fichier)."""
    __slots__ = ("types", "adj", "pattes", "trav")

    def __init__(self, types, adj, pattes, trav):
        self.types = types        # liste de 'P' / 'F'
        self.adj = adj            # liste de listes : adj[u][v] = nombre d'arêtes u → v
        self.pattes = pattes      # dict port -> liste (nombre de pattes au sommet v)
        self.trav = trav          # liste de couples (port sortant, port entrant)

    def copie(self):
        return Graphe(list(self.types), [list(l) for l in self.adj],
                      {p: list(l) for p, l in self.pattes.items()}, list(self.trav))


def _cle(g):
    """
    Forme canonique (hashable) d'un graphe : minimum, sur les renumérotations des sommets qui
    respectent une signature locale, du tuple (types, adjacence, pattes, traversées).
    """
    n = len(g.types)
    ports = sorted((p for p, l in g.pattes.items() if any(l)), key=str)
    trav = tuple(sorted(g.trav, key=str))
    if n == 0:
        return ((), (), (), trav)
    adj = g.adj
    sig = [(g.types[v], adj[v][v], sum(adj[v]), sum(adj[u][v] for u in range(n)),
            tuple(g.pattes[p][v] for p in ports)) for v in range(n)]
    # raffinement : signatures des voisins (sortants et entrants)
    sig2 = [(sig[v],
             tuple(sorted((adj[v][w], sig[w]) for w in range(n) if w != v and adj[v][w])),
             tuple(sorted((adj[w][v], sig[w]) for w in range(n) if w != v and adj[w][v])))
            for v in range(n)]
    ordre = sorted(range(n), key=lambda v: sig2[v])
    classes, prec = [], None
    for v in ordre:
        if sig2[v] != prec:
            classes.append([])
            prec = sig2[v]
        classes[-1].append(v)
    types = tuple(g.types[v] for v in ordre)
    meilleur = None
    for choix in product(*[permutations(c) for c in classes]):
        perm = [v for c in choix for v in c]
        a = tuple(tuple(adj[x][y] for y in perm) for x in perm)
        if meilleur is not None and a > meilleur[1]:
            continue
        pat = tuple((p, tuple(g.pattes[p][x] for x in perm)) for p in ports)
        cand = (types, a, pat, trav)
        if meilleur is None or cand < meilleur:
            meilleur = cand
    return meilleur


@lru_cache(maxsize=1 << 16)
def _decoder(cle):
    """Forme canonique -> Graphe (à copier avant de le modifier).
    Cache borné : décoder est peu coûteux, et pour b_6 il y aurait plus de deux millions de clés
    (environ 4 Go si on les gardait toutes)."""
    types, adj, pattes, trav = cle
    return Graphe(list(types), [list(l) for l in adj], {p: list(l) for p, l in pattes},
                  list(trav))


VIDE = _cle(Graphe([], [], {}, []))


def _union(g1, g2):
    """Réunion disjointe (les ports de même nom fusionnent)."""
    n1, n2 = len(g1.types), len(g2.types)
    adj = [l + [0] * n2 for l in g1.adj] + [[0] * n1 + l for l in g2.adj]
    pattes = {}
    for p in set(g1.pattes) | set(g2.pattes):
        pattes[p] = g1.pattes.get(p, [0] * n1) + g2.pattes.get(p, [0] * n2)
    return Graphe(g1.types + g2.types, adj, pattes, g1.trav + g2.trav)


def _choix_pattes(g, P, sortant):
    """Les pattes du port P : (('v', sommet) ou ('t', indice de traversée), multiplicité)."""
    res = [(("v", v), c) for v, c in enumerate(g.pattes.get(P, ())) if c]
    k = 0 if sortant else 1
    res += [(("t", i), 1) for i, t in enumerate(g.trav) if t[k] == P]
    return res


def _contracter(g, P, Q):
    """
    Contracte UNE patte du port sortant P avec UNE patte du port entrant Q.  Les ports étant
    symétrisés, on fait la moyenne sur le choix des pattes : liste de (poids, graphe).
    """
    cP, cQ = _choix_pattes(g, P, True), _choix_pattes(g, Q, False)
    sP, sQ = sum(c for _, c in cP), sum(c for _, c in cQ)
    if sP == 0 or sQ == 0:
        raise ValueError(f"contraction impossible: port {P} or {Q} is empty")
    n, res = len(g.types), []
    for (a, ca) in cP:
        for (b, cb) in cQ:
            h = g.copie()
            if a[0] == "v" and b[0] == "v":                 # arête a → b
                h.pattes[P][a[1]] -= 1
                h.pattes[Q][b[1]] -= 1
                h.adj[a[1]][b[1]] += 1
            elif a[0] == "v":                               # δ : l'autre bout part de a
                po, _ = g.trav[b[1]]
                h.pattes[P][a[1]] -= 1
                h.pattes.setdefault(po, [0] * n)[a[1]] += 1
                del h.trav[b[1]]
            elif b[0] == "v":                               # δ : l'autre bout arrive en b
                _, pi = g.trav[a[1]]
                h.pattes[Q][b[1]] -= 1
                h.pattes.setdefault(pi, [0] * n)[b[1]] += 1
                del h.trav[a[1]]
            else:                                           # deux δ bout à bout
                if a[1] == b[1]:
                    raise ValueError("closed loop δ_ii = n: not supported")
                _, pi = g.trav[a[1]]
                po, _ = g.trav[b[1]]
                for i in sorted((a[1], b[1]), reverse=True):
                    del h.trav[i]
                h.trav.append((po, pi))
            res.append((fmpq(ca * cb, sP * sQ), h))
    return res


def _deplacer(g, P, Q):
    """Fait passer UNE patte (moyenne sur le choix) du port P au port Q, de même sens."""
    sortant = _nom_port(P) in _SORTANTS
    choix = _choix_pattes(g, P, sortant)
    s = sum(c for _, c in choix)
    n, res = len(g.types), []
    for (a, c) in choix:
        h = g.copie()
        if a[0] == "v":
            h.pattes[P][a[1]] -= 1
            h.pattes.setdefault(Q, [0] * n)[a[1]] += 1
        else:
            po, pi = g.trav[a[1]]
            h.trav[a[1]] = (Q, pi) if sortant else (po, Q)
        res.append((fmpq(c, s), h))
    return res


def _renommer(g, f):
    """Renomme les ports (f : fonction port -> port) ; les ports de même nouveau nom fusionnent."""
    n = len(g.types)
    pattes = {}
    for p, l in g.pattes.items():
        q = f(p)
        if q in pattes:
            pattes[q] = [x + y for x, y in zip(pattes[q], l)]
        else:
            pattes[q] = list(l)
    g.pattes = pattes
    g.trav = [(f(a), f(b)) for a, b in g.trav]
    return g


# --- expressions : {clé : fmpq} -------------------------------------------------------

def _ajouter(E, cle, c):
    v = E.get(cle, 0) + c
    if v == 0:
        E.pop(cle, None)
    else:
        E[cle] = v


def _e_somme(*termes):
    """Σ c_i E_i pour des couples (c_i, E_i)."""
    R = {}
    for c, E in termes:
        for k, v in E.items():
            _ajouter(R, k, c * v)
    return R


def _e_produit(E, F):
    R = {}
    for k1, c1 in E.items():
        g1 = _decoder(k1)
        for k2, c2 in F.items():
            _ajouter(R, _cle(_union(g1, _decoder(k2))), c1 * c2)
    return R


def _e_contracter(E, P, Q):
    R = {}
    for k, c in E.items():
        for w, h in _contracter(_decoder(k), P, Q):
            _ajouter(R, _cle(h), c * w)
    return R


def _e_deplacer(E, P, Q):
    R = {}
    for k, c in E.items():
        for w, h in _deplacer(_decoder(k), P, Q):
            _ajouter(R, _cle(h), c * w)
    return R


def _e_renommer(E, f):
    R = {}
    for k, c in E.items():
        _ajouter(R, _cle(_renommer(_decoder(k).copie(), f)), c)
    return R


def _sommet(type_, ports):
    """Expression formée d'un seul sommet portant les pattes {port: nombre}."""
    pattes = {p: [c] for p, c in ports.items() if c}
    return {_cle(Graphe([type_], [[0]], pattes, [])): fmpq(1)}


def _phi(sortants, entrants):
    """Sommet Φ_{p,q} = ∂^p ∂̄^q φ(0) : nul en K-coordonnées si p < 2 ou q < 2."""
    if sum(sortants.values()) < 2 or sum(entrants.values()) < 2:
        return {}
    return _sommet("P", {**sortants, **entrants})


# ======================================================================================
# 2. Jets au centre des K-coordonnées
# ======================================================================================

def _compositions(total, m, mini=0):
    """Les m-uplets d'entiers ≥ mini de somme total."""
    if m == 0:
        if total == 0:
            yield ()
        return
    for x in range(mini, total - mini * (m - 1) + 1):
        for reste in _compositions(total - x, m - 1, mini):
            yield (x,) + reste


def _multinomial(total, parts):
    r = factorial(total)
    for x in parts:
        r //= factorial(x)
    return r


def _leibniz(facteurs, b, c, contractions, renommage):
    """
    Jet (b dérivées ∂, c dérivées ∂̄, ports 'd' et 'db') du produit des champs « facteurs »
    (fonctions (b_i, c_i) -> jet du facteur i), avec les contractions indiquées entre leurs
    ports, puis renommage des ports restants.  Règle de Leibniz : les dérivées se répartissent
    entre les facteurs (coefficients multinomiaux ; ports d, db symétrisés).
    Ports des facteurs : (i, nom) ; d et db sont communs.
    """
    m = len(facteurs)

    def prefixe(i):
        return lambda p: p if p in ("d", "db") else (i, p)

    R = {}
    for bs in _compositions(b, m):
        for cs in _compositions(c, m):
            exprs = []
            for i, f in enumerate(facteurs):
                E = f(bs[i], cs[i])
                if not E:
                    break
                exprs.append(_e_renommer(E, prefixe(i)))
            else:
                P = exprs[0]
                for E in exprs[1:]:
                    P = _e_produit(P, E)
                for (p, q) in contractions:
                    P = _e_contracter(P, p, q)
                P = _e_renommer(P, lambda p: renommage.get(p, p))
                coef = _multinomial(b, bs) * _multinomial(c, cs)
                for k, v in P.items():
                    _ajouter(R, k, coef * v)
    return R


@lru_cache(maxsize=None)
def _jet_h(b, c):
    """
    Jets de l'inverse g^{-1} (ports 'ho' : indice antiholomorphe contravariant, sortant ;
    'hi' : indice holomorphe contravariant, entrant).  g = I + G, G(0) = 0, donc
    g^{-1} = Σ_k (−G)^k : chaînes de k sommets Φ (chaque facteur G reçoit ≥ 1 dérivée ∂ et ∂̄).
    """
    if b == 0 and c == 0:
        return {_cle(Graphe([], [], {}, [("ho", "hi")])): fmpq(1)}
    R = {}
    for k in range(1, min(b, c) + 1):
        for bs in _compositions(b, k, 1):
            for cs in _compositions(c, k, 1):
                adj = [[0] * k for _ in range(k)]
                for i in range(k - 1):
                    adj[i + 1][i] = 1
                pattes = {"d": list(bs), "db": list(cs),
                          "ho": [1] + [0] * (k - 1), "hi": [0] * (k - 1) + [1]}
                coef = (-1) ** k * _multinomial(b, bs) * _multinomial(c, cs)
                _ajouter(R, _cle(Graphe(["P"] * k, adj, pattes, [])), fmpq(coef))
    return R


@lru_cache(maxsize=None)
def _jet_gamma(b, c):
    """Γ^s_{m a} = g^{s l̄} ∂_m g_{a l̄} : ports 'ma' (sortant, 2 pattes), 's' (entrant)."""
    return _leibniz([_jet_h, lambda bb, cc: _phi({"ma": 2, "d": bb}, {"lb": 1, "db": cc})],
                    b, c, [((0, "ho"), (1, "lb"))], {(0, "hi"): "s", (1, "ma"): "ma"})


@lru_cache(maxsize=None)
def _jet_gammab(b, c):
    """Γ̄^{s̄}_{n̄ b̄} = g^{l s̄} ∂_{n̄} g_{l b̄} : ports 'nb' (entrant, 2 pattes), 'sb' (sortant)."""
    return _leibniz([_jet_h, lambda bb, cc: _phi({"lo": 1, "d": bb}, {"nb": 2, "db": cc})],
                    b, c, [((1, "lo"), (0, "hi"))], {(0, "ho"): "sb", (1, "nb"): "nb"})


@lru_cache(maxsize=None)
def _jet_R(b, c):
    """R_{i j̄ k l̄} = −∂_k ∂_l̄ g_{i j̄} + g^{m p̄} ∂_k g_{i p̄} ∂_l̄ g_{m j̄} : ports H (i, k), A (j̄, l̄)."""
    t1 = _phi({"H": 2, "d": b}, {"A": 2, "db": c})
    t2 = _leibniz([lambda bb, cc: _phi({"H": 2, "d": bb}, {"pb": 1, "db": cc}),
                   _jet_h,
                   lambda bb, cc: _phi({"mo": 1, "d": bb}, {"A": 2, "db": cc})],
                  b, c, [((1, "ho"), (0, "pb")), ((2, "mo"), (1, "hi"))],
                  {(0, "H"): "H", (2, "A"): "A"})
    return _e_somme((-1, t1), (1, t2))


def _scinder_nb(E):
    """Γ̄ : une patte du port nb devient n̄ (port nD), l'autre b̄ (port nA)."""
    return _e_renommer(_e_deplacer(E, "nb", "nD"), lambda p: "nA" if p == "nb" else p)


@lru_cache(maxsize=None)
def _jet_T(jh, ja, b, c):
    """
    Jets de T = ∇̄^{ja} ∇^{jh} R (dérivées holomorphes d'abord), ports H, A, D.
    ∇_m T = ∂_m T − Σ_a Γ^s_{m a} T_{…s…}  (somme sur les jh + 1 indices holomorphes) ;
    ∇_n̄ T = ∂_n̄ T − Σ_b̄ Γ̄^{s̄}_{n̄ b̄} T_{…s̄…}  (sur les 2 indices de A et les ja − 1 de D).
    """
    if ja == 0:
        if jh == 0:
            return _jet_R(b, c)
        prec = lambda bb, cc: _jet_T(jh - 1, 0, bb, cc)
        t1 = _e_deplacer(prec(b + 1, c), "d", "H")
        t2 = _leibniz([_jet_gamma, prec], b, c, [((1, "H"), (0, "s"))],
                      {(0, "ma"): "H", (1, "H"): "H", (1, "A"): "A"})
        return _e_somme((1, t1), (-(jh + 1), t2))
    prec = lambda bb, cc: _jet_T(jh, ja - 1, bb, cc)
    t1 = _e_deplacer(prec(b, c + 1), "db", "D")
    ren = {(0, "nD"): "D", (0, "nA"): "A", (0, "nb"): "D",
           (1, "H"): "H", (1, "A"): "A", (1, "D"): "D"}
    t2 = _leibniz([lambda bb, cc: _scinder_nb(_jet_gammab(bb, cc)), prec], b, c,
                  [((0, "sb"), (1, "A"))], ren)
    termes = [(1, t1), (-2, t2)]
    if ja >= 2:
        t3 = _leibniz([_jet_gammab, prec], b, c, [((0, "sb"), (1, "D"))], ren)
        termes.append((-(ja - 1), t3))
    return _e_somme(*termes)


@lru_cache(maxsize=None)
def _jet_F(jh, ja, b, c, type_="F"):
    """
    Jets de ∇̄^{ja} ∇^{jh} f (f fonction ; ports H, D) ; même récurrence que _jet_T.
    type_ : 'F' pour f, 'G' pour le second symbole g (produit de Toeplitz).
    """
    if jh == 0 and ja == 0:
        return _sommet(type_, {"d": b, "db": c})
    if ja == 0:
        prec = lambda bb, cc: _jet_F(jh - 1, 0, bb, cc, type_)
        termes = [(1, _e_deplacer(prec(b + 1, c), "d", "H"))]
        if jh >= 2:
            termes.append((-(jh - 1), _leibniz([_jet_gamma, prec], b, c, [((1, "H"), (0, "s"))],
                                               {(0, "ma"): "H", (1, "H"): "H"})))
        return _e_somme(*termes)
    prec = lambda bb, cc: _jet_F(jh, ja - 1, bb, cc, type_)
    termes = [(1, _e_deplacer(prec(b, c + 1), "db", "D"))]
    if ja >= 2:
        termes.append((-(ja - 1), _leibniz([_jet_gammab, prec], b, c, [((0, "sb"), (1, "D"))],
                                           {(0, "nb"): "D", (1, "D"): "D", (1, "H"): "H"})))
    return _e_somme(*termes)


@lru_cache(maxsize=None)
def _jet_rho(b, c):
    """ρ = g^{i j̄} g^{k l̄} R_{i j̄ k l̄} (courbure scalaire de Lu)."""
    return _leibniz([_jet_R, _jet_h, _jet_h], b, c,
                    [((0, "H"), (1, "hi")), ((1, "ho"), (0, "A")),
                     ((0, "H"), (2, "hi")), ((2, "ho"), (0, "A"))], {})


@lru_cache(maxsize=None)
def _jet_laplacien(S, a, b, c):
    """Jets de Δ^a S, Δ = g^{j̄ i} ∂_i ∂_j̄ (Lu), S = 'rho' ou 'f'."""
    if a == 0:
        return _jet_rho(b, c) if S == "rho" else _sommet("F", {"d": b, "db": c})

    def interieur(bb, cc):
        E = _jet_laplacien(S, a - 1, bb + 1, cc + 1)
        return _e_deplacer(_e_deplacer(E, "d", "x"), "db", "y")
    return _leibniz([_jet_h, interieur], b, c, [((1, "x"), (0, "hi")), ((0, "ho"), (1, "y"))], {})


# ======================================================================================
# 3. Graphes stables fortement connexes et formules de Xu
# ======================================================================================

def _partitions_dec(total, m, mini):
    """m-uplets décroissants d'entiers ≥ mini de somme total."""
    def rec(total, m, maxi):
        if m == 0:
            if total == 0:
                yield ()
            return
        for x in range(min(maxi, total - mini * (m - 1)), mini - 1, -1):
            for reste in rec(total - x, m - 1, x):
                yield (x,) + reste
    return rec(total, m, total)


def _matrices(lignes, colonnes):
    """Matrices d'entiers ≥ 0 de sommes de lignes et de colonnes données."""
    n = len(lignes)

    def remplir_ligne(j, reste, cols, ligne):
        if j == n - 1:
            if reste <= cols[j]:
                yield ligne + [reste]
            return
        for x in range(min(reste, cols[j]) + 1):
            yield from remplir_ligne(j + 1, reste - x, cols, ligne + [x])

    def rec(i, cols):
        if i == n:
            if not any(cols):
                yield []
            return
        for ligne in remplir_ligne(0, lignes[i], cols, []):
            nouv = [c - x for c, x in zip(cols, ligne)]
            for suite in rec(i + 1, nouv):
                yield [ligne] + suite
    return rec(0, list(colonnes))


def _fortement_connexe(adj):
    n = len(adj)
    for sens in (0, 1):
        vus, pile = {0}, [0]
        while pile:
            u = pile.pop()
            for v in range(n):
                if (adj[u][v] if sens == 0 else adj[v][u]) and v not in vus:
                    vus.add(v)
                    pile.append(v)
        if len(vus) < n:
            return False
    return True


@lru_cache(maxsize=None)
def graphes_fortement_connexes(j, pointe=False):
    """
    Graphes stables fortement connexes de poids j = |E| − |V| (formes canoniques).
    pointe=True : graphes pointés (un sommet 'F' de degrés quelconques, non compté dans |V|).
    Nombres : 51 pour j = 4 (Xu, CMP 2012, annexe B) ; pointés : 1, 1, 2, 9, 61, 538 pour
    j = 0…5 (Xu, LMP 2012, table 1 ; les tests vérifient j ≤ 4).
    """
    res = set()
    for V in range(0 if pointe else 1, j + 1):
        E = j + V
        if not pointe:
            for sorties in _partitions_dec(E, V, 2):
                for entrees in _compositions(E, V, 2):
                    for A in _matrices(sorties, entrees):
                        if _fortement_connexe(A):
                            res.add(_cle(Graphe(["P"] * V, A, {}, [])))
            continue
        for pf in range(E + 1):
            for qf in range(E + 1):
                for sorties in _partitions_dec(E - pf, V, 2):
                    for entrees in _compositions(E - qf, V, 2):
                        for A in _matrices((pf,) + sorties, (qf,) + entrees):
                            if _fortement_connexe(A):
                                res.add(_cle(Graphe(["F"] + ["P"] * V, A, {}, [])))
    return tuple(sorted(res))


def _automorphismes(cle):
    """|Aut G| = Π A_ij! × #{permutations σ (respectant les types) avec A_σ = A}."""
    types, adj, _, _ = cle
    n = len(types)
    nb = 0
    for perm in permutations(range(n)):
        if all(types[perm[i]] == types[i] for i in range(n)) and \
                all(adj[perm[i]][perm[j]] == adj[i][j] for i in range(n) for j in range(n)):
            nb += 1
    for l in adj:
        for x in l:
            nb *= factorial(x)
    return nb


def _det_A_moins_I(adj, garder):
    m = len(garder)
    if m == 0:
        return 1
    M = flint.fmpz_mat([[adj[i][j] - (1 if i == j else 0) for j in garder] for i in garder])
    return int(M.det())


def _z_xu(cle):
    """z(G) = −det(A − I)/|Aut G| (G fermé fortement connexe)."""
    adj = cle[1]
    return fmpq(-_det_A_moins_I(adj, range(len(adj))), _automorphismes(cle))


def _q_xu(cle):
    """Q_Γ = det(A(Γ⁻) − I)/|Aut Γ| (Γ pointé fortement connexe, Γ⁻ = Γ privé de f)."""
    types, adj = cle[0], cle[1]
    garder = [i for i, t in enumerate(types) if t != "F"]
    return fmpq(_det_A_moins_I(adj, garder), _automorphismes(cle))


@lru_cache(maxsize=None)
def bergman_graphes(k):
    """
    b_k (normalisation de Lu) comme polynôme en les graphes connexes :
    {tuple trié de formes canoniques (composantes connexes) : coefficient}.  b_0 = 1.
    """
    if k == 0:
        return {(): fmpq(1)}
    items = [(w, G, _z_xu(G)) for w in range(1, k + 1) for G in graphes_fortement_connexes(w)]
    R = {}

    def rec(debut, reste, choisis):
        if reste == 0:
            coef = fmpq(1)
            for i in choisis:
                coef *= items[i][2]
            for i in set(choisis):
                coef /= factorial(choisis.count(i))
            _ajouter(R, tuple(sorted(items[i][1] for i in choisis)), coef)
            return
        for i in range(debut, len(items)):
            if items[i][0] <= reste:
                rec(i, reste - items[i][0], choisis + [i])
    rec(0, k, [])
    return R


@lru_cache(maxsize=None)
def toeplitz_graphes(k):
    """
    b_{k,f} = Σ_j b_{k−j} Q_j f :  {(graphe pointé, tuple de graphes fermés) : coefficient}.
    """
    R = {}
    for j in range(k + 1):
        for Gam in graphes_fortement_connexes(j, pointe=True):
            q = _q_xu(Gam)
            if q == 0:
                continue
            for mono, c in bergman_graphes(k - j).items():
                _ajouter(R, (Gam, mono), q * c)
    return R


def _composantes_fortes(adj, garder):
    """Composantes fortement connexes du sous-graphe induit sur les sommets « garder »."""
    def atteints(u):
        vus, pile = {u}, [u]
        while pile:
            x = pile.pop()
            for y in garder:
                if adj[x][y] and y not in vus:
                    vus.add(y)
                    pile.append(y)
        return vus
    acc = {u: atteints(u) for u in garder}
    comps, vus = [], set()
    for u in garder:
        if u not in vus:
            comp = [v for v in garder if v in acc[u] and u in acc[v]]
            comps.append(comp)
            vus.update(comp)
    return comps


def _est_bt(cle):
    """
    Γ ∈ G_BT (Xu, arXiv:1204.2259, (23)) : chaque composante fortement connexe de Γ⁻ est un
    sommet sans boucle, un sommet à une boucle, ou un cycle simple (arêtes simples).
    """
    types, adj = cle[0], cle[1]
    garder = [i for i, t in enumerate(types) if t != "F"]
    for comp in _composantes_fortes(adj, garder):
        if len(comp) == 1:
            if adj[comp[0]][comp[0]] > 1:
                return False
        elif any(adj[v][v] or sum(adj[v][w] for w in comp) != 1 or sum(adj[w][v] for w in comp) != 1
                 for v in comp):
            return False
    return True


@lru_cache(maxsize=None)
def graphes_bt(k):
    """Les graphes de G_BT(k) (Xu, arXiv:1204.2259, table 1 : 1, 1, 2, 6, 24, 112, 620 pour k = 0…6 ;
    les tests vérifient k ≤ 5)."""
    return tuple(G for G in graphes_fortement_connexes(k, pointe=True) if _est_bt(G))


def _scinder_f(cle):
    """
    D_Γ(f, g) : le sommet f de Γ est remplacé par deux sommets, F (qui garde les arêtes
    sortantes : dérivées holomorphes de f) et G (les arêtes entrantes : dérivées
    antiholomorphes de g) ; une boucle de f devient une arête F → G.
    """
    types, adj = cle[0], cle[1]
    n, i = len(types), cle[0].index("F")
    A = [list(l) + [0] for l in adj] + [[0] * (n + 1)]
    for u in range(n):
        A[u][n] += A[u][i]
        A[u][i] = 0
    return _cle(Graphe(list(types) + ["G"], A, {}, []))


@lru_cache(maxsize=None)
def produit_graphes(k):
    """
    C_k(f, g) (normalisation de Lu) en graphes, par la formule de Gammelgaard–Xu
    (arXiv:1204.2259, Théorème 1.1) :  C_k = Σ_{Γ ∈ G_BT(k)} (−1)^{|E|}/|Aut Γ| D_Γ(f, g).
    {graphe à sommets F et G : coefficient}.
    """
    R = {}
    for Gam in graphes_bt(k):
        nE = sum(map(sum, Gam[1]))
        _ajouter(R, _scinder_f(Gam), fmpq((-1) ** nE, _automorphismes(Gam)))
    return R


# ======================================================================================
# 4. Base de courbure et changement de base
# ======================================================================================

def _affectation(types, adj):
    """
    Pour chaque sommet P, les arêtes entrantes qui vont dans le port A (indices j̄, l̄ de R) :
    les boucles d'abord (elles donnent Ric ou ρ), puis par numéro de source ; les autres vont
    dans D.  Renvoie {(u, w): [nA, nD]}.
    """
    n = len(types)
    aff = {}
    for w in range(n):
        sources = sorted((u for u in range(n) for _ in range(adj[u][w])), key=lambda u: (u != w, u))
        nA = 2 if types[w] == "P" else 0
        for i, u in enumerate(sources):
            aff.setdefault((u, w), [0, 0])[0 if i < nA else 1] += 1
    return aff


def _laplacien_special(types, adj):
    """('rho', a) ou ('f', a) si le graphe est un sommet seul dont toutes les arêtes sont des boucles."""
    if len(types) != 1:
        return None
    a = adj[0][0]
    if types[0] == "P":
        return ("rho", a - 2)
    return ("f", a) if types[0] == "F" else None


@lru_cache(maxsize=None)
def _invariant(cle):
    """
    L'invariant de courbure I(G) associé au graphe connexe G, écrit en graphes de Φ (et f).
    """
    types, adj, _, _ = cle
    special = _laplacien_special(types, adj)
    if special is not None and special[1] >= 2:
        return dict(_jet_laplacien(special[0], special[1], 0, 0))
    return developper_invariant(types, adj, _affectation(types, adj))


def developper_invariant(types, adj, aff):
    """
    Contraction complète des T_{p,q} (sommets 'P') et des dérivées covariantes de f (sommet
    'F') le long des arêtes de adj, en graphes de Φ.  aff = {(u, w): [nA, nD]} : parmi les
    arêtes u → w, nA arrivent dans le port A (indices j̄, l̄ de R) et nD dans D (dérivées).
    """
    n = len(types)
    E = {VIDE: fmpq(1)}
    for v in range(n):
        p, q = sum(adj[v]), sum(adj[u][v] for u in range(n))
        jet = _jet_T(p - 2, q - 2, 0, 0) if types[v] == "P" else _jet_F(p, q, 0, 0, types[v])
        E = _e_produit(E, _e_renommer(jet, lambda port, v=v: (v, port)))
        for (u, w), (nA, nD) in aff.items():
            if max(u, w) != v:
                continue
            for _ in range(nA):
                E = _e_contracter(E, (u, "H"), (w, "A"))
            for _ in range(nD):
                E = _e_contracter(E, (u, "H"), (w, "D"))
    return E


@lru_cache(maxsize=None)
def _inverse(cle):
    """
    Le graphe G comme combinaison d'invariants de courbure {G' : coefficient} (G' indexe I(G')).
    I(G) = ε G + Σ m_{G'} G' (G' a plus de sommets), donc G = (I(G) − Σ m_{G'} G')/ε.
    """
    I = _invariant(cle)
    eps = I.get(cle)
    nv = len(cle[0])
    if eps is None or abs(eps) != 1:
        raise ArithmeticError("the change of basis is not triangular")
    R = {cle: 1 / eps}
    for G2, m in I.items():
        if G2 == cle:
            continue
        if len(G2[0]) <= nv:
            raise ArithmeticError("the change of basis is not triangular")
        for J, d in _inverse(G2).items():
            _ajouter(R, J, -m * d / eps)
    return R


def _produit_inverses(cles):
    """Π_i (G_i en invariants) : {tuple trié d'invariants : coefficient}."""
    R = {(): fmpq(1)}
    for G in cles:
        inv = _inverse(G)
        R2 = {}
        for mono, c in R.items():
            for J, d in inv.items():
                _ajouter(R2, tuple(sorted(mono + (J,))), c * d)
        R = R2
    return R


def bergman_invariants(k):
    """b_k (Lu) : {tuple trié d'invariants (graphes connexes) : coefficient}."""
    R = {}
    for mono, c in bergman_graphes(k).items():
        for m2, d in _produit_inverses(mono).items():
            _ajouter(R, m2, c * d)
    return R


def toeplitz_invariants(k):
    """b_{k,f} (Lu) : {(invariant pointé, tuple d'invariants fermés) : coefficient}."""
    R = {}
    for (Gam, mono), c in toeplitz_graphes(k).items():
        fermes = _produit_inverses(mono)
        for J, d in _inverse(Gam).items():
            for m2, e in fermes.items():
                _ajouter(R, (J, m2), c * d * e)
    return R


def produit_invariants(k):
    """C_k(f, g) (Lu) : {(invariant à sommets f et g, ()) : coefficient}."""
    R = {}
    for G, c in produit_graphes(k).items():
        for J, d in _inverse(G).items():
            _ajouter(R, (J, ()), c * d)
    return R


# ======================================================================================
# 5. Affichage
# ======================================================================================

_LETTRES = "ijklmpqstuvwabcdeghxyz"


def _indices(holo, anti):
    """Indices covariants : holomorphes puis \\bar{…}."""
    return " ".join(holo) + (" " if holo and anti else "") + " ".join(r"\bar " + x for x in anti)


def _rendu_invariant(cle, compteur, style):
    """
    (facteur, e, LaTeX, nom_simple) : l'invariant I(G) (calculé dans un repère unitaire de g,
    normalisation de Lu ; le facteur (2π)^{−j} qui le relie au même invariant écrit avec g^{TX},
    dans un repère unitaire de g^{TX}, est appliqué dans _formule) vaut facteur · (√−1)^e · (2π)^{−j} · [expression LaTeX], où l'expression
    est écrite dans le style 'MM' (Ma–Marinescu) ; avec style='Lu', l'expression est I(G)
    lui-même (facteur 1, e = 0).  compteur : liste [n] des lettres déjà utilisées dans le monôme.
    nom_simple : True si l'expression n'a pas d'indices (elle peut être élevée à une puissance).
    """
    if style == "MM":
        return _rendu_mm(cle, compteur)
    fac, tex, simple = _rendu_unitaire(cle, compteur, "Lu")
    return fac, 0, tex, simple


def _lettres_et_ports(types, adj, aff, compteur):
    """Une lettre par arête ; pour chaque sommet : lettres H (sortantes), A, D, et boucles de A."""
    n = len(types)
    H, A, D, bouclesA = ([[] for _ in range(n)] for _ in range(4))
    for u in range(n):
        for w in range(n):
            nA, nD = aff.get((u, w), (0, 0))
            for t in range(adj[u][w]):
                x = _LETTRES[compteur[0] % len(_LETTRES)]
                compteur[0] += 1
                H[u].append(x)
                if t < nA:
                    A[w].append(x)
                    if u == w:
                        bouclesA[w].append(x)
                else:
                    D[w].append(x)
    return H, A, D, bouclesA


def _rendu_unitaire(cle, compteur, style):
    """
    Écriture avec indices dans un repère unitaire (style 'Lu' : ρ, Ric, R de g = ∂∂̄φ), ou dans
    les coordonnées de Ma–Marinescu (style 'MM', voir _rendu_mm) : (facteur, LaTeX, nom_simple).
    """
    MM = style == "MM"
    types, adj, _, _ = cle
    n = len(types)
    special = _laplacien_special(types, adj)
    r = r"r^X" if MM else r"\rho"
    if special is not None:
        S, a = special
        base = r if S == "rho" else "f"
        nom = (r"\Delta " if a == 1 else rf"\Delta^{{{a}}} " if a > 1 else "") + base
        if not MM:
            return fmpq(1), nom, True
        return fmpq(-1, 2) ** a * (fmpq(1, 2) if S == "rho" else 1), nom, True
    if types == ("P", "P") and adj == ((0, 2), (2, 0)):
        return fmpq(1), (r"|R^{TX}|^2" if MM else r"|R|^2"), True
    if types == ("P", "P") and adj == ((1, 1), (1, 1)):
        return fmpq(1), (r"|\mathrm{Ric}_\omega|^2" if MM else r"|\mathrm{Ric}|^2"), True
    aff = _affectation(types, adj)
    H, A, D, bouclesA = _lettres_et_ports(types, adj, aff, compteur)
    facteur, morceaux = fmpq(1), []
    for v in sorted(range(n), key=lambda v: "PFG".index(types[v])):     # f, g en dernier
        if types[v] in "FG":
            ind = _indices(H[v], D[v])
            nom = types[v].lower()
            morceaux.append(nom + "_{;" + ind + "}" if ind else nom)
            continue
        h = [x for x in H[v] if x not in bouclesA[v]]
        a = [x for x in A[v] if x not in bouclesA[v]]
        if len(bouclesA[v]) == 2:      # R_{iīkk̄} : ρ de Lu, = r^X/2 dans un repère unitaire de g^{TX}
            if MM:
                facteur *= fmpq(1, 2)
            ind = _indices(h, D[v])
            morceaux.append(r + ("_{;" + ind + "}" if ind else ""))
        elif len(bouclesA[v]) == 1:                    # Ric_{i j̄ ; …}
            der = _indices(h[1:], D[v])
            morceaux.append(r"\mathrm{Ric}_{" + _indices(h[:1], a) + (";" + der if der else "") + "}")
        else:
            der = _indices(h[2:], D[v])
            base = f"{h[0]} \\bar {a[0]} {h[1]} \\bar {a[1]}"
            morceaux.append("R_{" + base + (";" + der if der else "") + "}")
    if MM:
        # repère unitaire de g^{TX} (w_i = √2 ∂_i en x_0) -> coordonnées de Ma–Marinescu : chaque
        # lettre (deux indices contractés) donne un facteur 2
        lettres = sum(len(l) for l in H) - sum(len(l) for l in bouclesA)
        facteur *= 2 ** lettres
    return facteur, " ".join(morceaux), False


# Formes intrinsèques (notations de Ma–Marinescu, arXiv:1009.4405, §0) d'une fonction u, selon le
# nombre (a, b) de dérivées holomorphes et antiholomorphes : u_{;i} = ∂u, u_{;ī} = ∂̄u,
# u_{;i j̄} = ∂∂̄u, u_{;i j} = D^{1,0}∂u, u_{;ī j̄} = D^{0,1}∂̄u.
_FORMES = {(1, 0): r"\partial {u}", (0, 1): r"\bar\partial {u}", (1, 1): r"\partial\bar\partial {u}",
           (2, 0): r"D^{{1,0}}\partial {u}", (0, 2): r"D^{{0,1}}\bar\partial {u}"}


def _forme(types, adj, aff, v):
    """
    Le sommet v comme forme intrinsèque : dict (a, b, tex, fac, e, ordre) ou None.
    Valeur du sommet dans un repère unitaire de g^{TX} = fac · (√−1)^{−e} × (forme) : Ric_{i j̄}
    est la forme Ric_ω = √−1 Ric_{i j̄} dz_i ∧ dz̄_j (e = 1) ; le sommet R_{iīkk̄} vaut r^X/2.
    """
    n = len(types)
    p, q = sum(adj[v]), sum(adj[u][v] for u in range(n))
    nA, nD = aff.get((v, v), (0, 0))
    if types[v] == "P":
        if nA == 2 and nD == 0 and (p - 2, q - 2) in _FORMES:
            return dict(a=p - 2, b=q - 2, tex=_FORMES[(p - 2, q - 2)].format(u="r^X"),
                        fac=fmpq(1, 2), e=0, ordre=1)
        if nA == 1 and nD == 0 and p == 2 and q == 2:
            return dict(a=1, b=1, tex=r"\mathrm{Ric}_\omega", fac=fmpq(1), e=1, ordre=0)
        return None
    if adj[v][v] == 0 and (p, q) in _FORMES:
        return dict(a=p, b=q, tex=_FORMES[(p, q)].format(u=types[v].lower()), fac=fmpq(1), e=0,
                    ordre="PFG".index(types[v]) + 1)
    return None


def _appariement(types, adj):
    """
    L'invariant comme appariement ⟨α, β⟩_ω de Ma–Marinescu (forme bilinéaire complexe induite
    par g^{TX} ; en x_0, ⟨dz_i, dz̄_j⟩ = 2δ_ij, d'où ⟨dz_l∧dz̄_m, dz_k∧dz̄_q⟩ = −4 δ_lq δ_mk et
    ⟨dz_k⊗dz_l, dz̄_m⊗dz̄_q⟩ = 4 δ_km δ_lq), si c'en est un : (facteur, e, LaTeX) ou None.
    Formes reconnues : ∂u, ∂̄u, ∂∂̄u, D^{1,0}∂u, D^{0,1}∂̄u (u = r^X, f, g), Ric_ω, ∂u ∧ ∂̄v.
    """
    n = len(types)
    if n not in (2, 3):
        return None
    aff = _affectation(types, adj)
    formes = [_forme(types, adj, aff, v) for v in range(n)]
    if any(F is None for F in formes):
        return None
    hors_diag = lambda u, w: adj[u][w] if u != w else 0
    if n == 2:
        X, Y = formes
        if not (hors_diag(0, 1) == X["a"] == Y["b"] and hors_diag(1, 0) == Y["a"] == X["b"]):
            return None
        if (X["a"], X["b"]) == (1, 1):
            # unitaire Σ α_{l m̄} β_{m l̄} = −⟨α, β⟩ pour des (1,1)-formes α = α_{l m̄} dz_l ∧ dz̄_m
            signe = -1
        elif (X["a"], X["b"]) in ((1, 0), (0, 1), (2, 0), (0, 2)):
            signe = 1                     # ⟨∂u, ∂̄v⟩, ⟨D^{1,0}∂u, D^{0,1}∂̄v⟩ : unitaire = ⟨ , ⟩
        else:
            return None
        A, B = sorted(formes, key=lambda F: (-F["a"], F["ordre"]) if signe == 1 else (F["ordre"],))
        fac, e = signe * X["fac"] * Y["fac"], -(X["e"] + Y["e"])
        return fac, e, rf"\langle {A['tex']}, {B['tex']}\rangle_\omega"
    # n == 3 : ⟨α, ∂u ∧ ∂̄v⟩_ω, α une (1,1)-forme, arêtes U → X → V
    try:
        x = next(i for i in range(3) if (formes[i]["a"], formes[i]["b"]) == (1, 1))
        u = next(i for i in range(3) if (formes[i]["a"], formes[i]["b"]) == (1, 0))
        w = next(i for i in range(3) if (formes[i]["a"], formes[i]["b"]) == (0, 1))
    except StopIteration:
        return None
    attendu = {(u, x): 1, (x, w): 1}
    if any(hors_diag(i, j) != attendu.get((i, j), 0) for i in range(3) for j in range(3)):
        return None
    X, U, W = formes[x], formes[u], formes[w]
    fac, e = -X["fac"] * U["fac"] * W["fac"], -X["e"]
    return fac, e, rf"\langle {X['tex']}, {U['tex']}\wedge {W['tex']}\rangle_\omega"


def _rendu_mm(cle, compteur):
    """
    Style 'MM' : notation intrinsèque de Ma–Marinescu quand elle existe (r^X, Δ, |R^{TX}|²,
    |Ric_ω|², appariements ⟨ , ⟩_ω), sinon composantes en x_0 dans les coordonnées de
    Ma–Marinescu (§3 : g^{TX}(∂_i, ∂_j̄) = δ_ij/2, Ric_{i j̄} = 2 R_{i j̄ k k̄}, r^X = 8 R_{i ī k k̄}).
    """
    types, adj, _, _ = cle
    special = _laplacien_special(types, adj)
    if special is not None or (types == ("P", "P") and adj in (((0, 2), (2, 0)), ((1, 1), (1, 1)))):
        fac, tex, simple = _rendu_unitaire(cle, compteur, "MM")
        return fac, 0, tex, simple
    app = _appariement(types, adj)
    if app is not None:
        fac, e, tex = app
        return fac, e, tex, True
    fac, tex, simple = _rendu_unitaire(cle, compteur, "MM")
    return fac, 0, tex, simple


I_TEX = r"\sqrt{-1}\,"


def _coef_latex(c, premier, imaginaire=False):
    """Coefficient rationnel c (fois √−1 si imaginaire) devant un terme (signe compris)."""
    signe = "-" if c < 0 else ("" if premier else "+")
    c = abs(c)
    p, q = int(c.p), int(c.q)
    num = (r"\sqrt{-1}" if p == 1 else rf"{p}\sqrt{{-1}}") if imaginaire else ("" if p == 1 else str(p))
    if q == 1:
        corps = num
    else:
        corps = rf"\frac{{{num or 1}}}{{{q}}}"
    return signe + corps


def _largeur(tex):
    """Largeur affichée approximative d'un morceau de LaTeX (indices comptés 0,6)."""
    indices = re.findall(r"_\{([^{}]*)\}", tex)
    largeur_ind = sum(len(re.sub(r"\\bar|[\s;]", "", x)) for x in indices)
    reste = re.sub(r"_\{[^{}]*\}", "", tex)
    reste = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", lambda m: max(m.group(1), m.group(2), key=len), reste)
    reste = re.sub(r"\\mathrm\{(\w+)\}", r"\1", reste)
    reste = re.sub(r"\\Delta", "D", reste)
    reste = re.sub(r"\\[a-zA-Z]+|[{}^\s,]", "", reste)
    return len(reste) + 0.6 * largeur_ind + 2


try:
    # Dans SageMath, l'affichage enrichi (_rich_repr_ : la formule en plusieurs blocs) n'est utilisé
    # que pour les objets de Sage ; sans Sage, la classe de base est object.
    from sage.structure.sage_object import SageObject as _Base
except ImportError:
    _Base = object


# Au-delà de ce nombre de termes (b_4 en a 57), l'affichage automatique (notebook) ne montre que le début de la
# formule : b_6 (3248 termes, environ 440 000 caractères de LaTeX) fait planter le rendu du notebook.
AFFICHAGE_MAX = 60


class FormuleGenerale(_Base):
    """
    A general formula  name = prefactor × Σ coef · monomial  (English name: GeneralFormula).
    Displayed in LaTeX in Jupyter (Python kernel); in SageMath: show(B) or %display latex;
    everywhere: B.show().  B.latex(): the LaTeX string.  B.evaluate(X, f, g): its value on a
    manifold X.  len(B): the number of terms.  Beyond AFFICHAGE_MAX = 60 terms (b_5, b_6, b_{4,f}…; b_4 has 57),
    the notebook display shows only the first terms: B.show(complete=True) for all of them, or
    B.save("b5.tex") for a LaTeX document with the whole formula.
    Attributes: nom (name), prefacteur (LaTeX prefactor), termes [(fmpq coefficient, LaTeX of
    the monomial)], k (order), style ('MM' or 'Lu').
    French names (still valid): evaluer, afficher.
    """

    def __init__(self, nom, prefacteur, termes, k, style="MM"):
        # int(k) : un entier de Sage (k = 3 tapé dans un notebook) ne se compare pas aux entiers de flint
        self.nom, self.prefacteur, self.termes, self.k, self.style = nom, prefacteur, termes, int(k), style

    def evaluate(self, X, f=None, g=None):
        """
        The value at x_0 of the formula on the manifold X (SageMath: Kahler, CP, Ball…, then f, g
        are Sage expressions; or a KahlerExpansion, then f, g are polynomials of its model).
        The displayed formula is read back term by term, and each term is computed directly
        from the potential of X (module evaluation.py, independent of the method that produced
        the formula): to be compared with X.bergman(k), X.T(f).kernel(k),
        (X.T(f) * X.T(g)).expansion(k).  E trivial; style 'MM' only.
        """
        from .evaluation import evaluer
        return evaluer(self, X, f, g)

    evaluer = evaluate

    def _lignes(self, largeur):
        """Les lignes de la formule (termes regroupés selon leur largeur estimée)."""
        lignes, courante, occupe = [], [], 0
        for i, (c, mono) in enumerate(self.termes):
            imag = mono.startswith(I_TEX)
            mono = mono[len(I_TEX):] if imag else mono
            coef = _coef_latex(c, i == 0, imag)
            if not mono and coef in ("", "-", "+"):      # terme constant de coefficient ±1 (b_0 = 1)
                coef += "1"
            terme = coef + (r"\, " + mono if coef not in ("", "-", "+") and mono else mono)
            l = _largeur(terme)
            if courante and occupe + l > largeur:
                lignes.append(" ".join(courante))
                courante, occupe = [], 0
            courante.append(terme)
            occupe += l
        if courante:
            lignes.append(" ".join(courante))
        return lignes or ["0"]

    def _un_terme(self):
        """b_1 = \frac{1}{8\pi} r^X : un seul terme, le facteur 1/π^k est mis dans le coefficient."""
        c, mono = self.termes[0]
        imag = mono.startswith(I_TEX)
        mono = mono[len(I_TEX):] if imag else mono
        pi = r"\pi" if self.k == 1 else rf"\pi^{{{self.k}}}"
        signe = "-" if c < 0 else ""
        p, q = int(abs(c).p), int(abs(c).q)
        num = (r"\sqrt{-1}" if p == 1 else rf"{p}\sqrt{{-1}}") if imag else str(p)
        return rf"{self.nom} = {signe}\frac{{{num}}}{{{q if q > 1 else ''} {pi}}}\, {mono}"

    def latex(self, width=40, largeur=None):
        """
        The LaTeX string (aligned environment).  Lines are broken when their estimated width
        (in displayed characters, indices counted smaller) exceeds `width` (French: largeur).
        """
        largeur = width if largeur is None else largeur
        if len(self.termes) == 1 and self.prefacteur:
            return self._un_terme()
        lignes = self._lignes(largeur)
        ouv, ferm = (self.prefacteur + r"\Big(", r"\Big)") if self.prefacteur else ("", "")
        if len(lignes) == 1:
            return f"{self.nom} = {ouv}{lignes[0]}{ferm}"
        corps = r" \\ &\qquad ".join(lignes)
        return r"\begin{aligned}" + f"{self.nom} &= {ouv}" + corps + ferm + r"\end{aligned}"

    def latex_blocks(self, width=40, commands=300, max_terms=None):
        """
        The formula cut into several LaTeX formulas, displayed one after the other.  The renderers
        of Jupyter limit the size of one formula (KaTeX, used by VS Code, refuses beyond about
        1000 macro expansions: b_5 has 358 terms); each block has at most `commands` LaTeX
        commands.  max_terms: keep only the first max_terms terms, followed by a line « … (N more
        terms) ».  French name: blocs_latex.
        """
        if len(self.termes) == 1 and self.prefacteur:
            return [self._un_terme()]
        reste = 0
        if max_terms is not None and len(self.termes) > max_terms:
            reste = len(self.termes) - max_terms
            lignes = FormuleGenerale(self.nom, self.prefacteur, self.termes[:max_terms], self.k,
                                     self.style)._lignes(width)
            lignes.append(rf"+ \dots\ \text{{({reste} more terms: .show(complete=True), .latex() or .save(file))}}")
        else:
            lignes = self._lignes(width)
        taille = lambda t: len(re.findall(r"\\[a-zA-Z]+", t))
        groupes, courant, n = [], [], 0
        for l in lignes:
            if courant and n + taille(l) > commands:
                groupes.append(courant)
                courant, n = [], 0
            courant.append(l)
            n += taille(l)
        groupes.append(courant)
        if len(groupes) == 1 and not reste:
            return [self.latex(width)]
        ouv, ferm = (self.prefacteur + r"\Big(", r"\Big)") if self.prefacteur else ("", "")
        blocs = []
        for i, g in enumerate(groupes):
            tete = f"{self.nom} &= {ouv}" if i == 0 else r"&\qquad "
            queue = ferm if i == len(groupes) - 1 else ""
            blocs.append(r"\begin{aligned}" + tete + r" \\ &\qquad ".join(g) + queue + r"\end{aligned}")
        return blocs

    blocs_latex = latex_blocks

    def show(self, complete=False, complet=None):
        """Displays the formula (Jupyter, Python or SageMath kernel), in several blocks if it is long;
        outside Jupyter, prints the LaTeX.  Beyond AFFICHAGE_MAX terms, only the first ones, unless
        complete=True (French: complet) — the notebook may then become very slow."""
        complete = complete if complet is None else complet
        try:
            from IPython.display import display, Math
        except ImportError:
            print(self.latex())
            return
        for b in self.latex_blocks(max_terms=None if complete else AFFICHAGE_MAX):
            display(Math(b))

    afficher = show

    def save(self, fichier):
        """
        Writes the whole formula in a LaTeX document (one term group per line, page breaks
        allowed), to be compiled with pdflatex, xelatex or lualatex.  French name: enregistrer.
        """
        ouv, ferm = (self.prefacteur + r"\Big(", r"\Big)") if self.prefacteur else ("", "")
        if len(self.termes) == 1 and self.prefacteur:
            corps = self._un_terme().replace(" = ", " &= ", 1)
        else:
            corps = f"{self.nom} &= {ouv}" + " \\\\\n  &\\qquad ".join(self._lignes(60)) + ferm
        texte = ("\\documentclass[10pt]{article}\n\\usepackage{amsmath,amssymb}\n"
                 "\\usepackage[margin=1.5cm]{geometry}\n\\allowdisplaybreaks\n\\begin{document}\n"
                 f"% {self.nom}: {len(self.termes)} terms (kernelcalculus.dimension_n, style {self.style})\n"
                 "\\begin{align*}\n" + corps + "\n\\end{align*}\n\\end{document}\n")
        with open(fichier, "w", encoding="utf-8") as sortie:
            sortie.write(texte)

    enregistrer = save

    def _repr_latex_(self):           # Jupyter (noyau Python) : un bloc $$…$$ par morceau
        return "\n".join("$$" + b + "$$" for b in self.latex_blocks(max_terms=AFFICHAGE_MAX))

    def _latex_(self):                # SageMath : latex(B) (la formule entière)
        return self.latex()

    def _rich_repr_(self, display_manager, **kwds):
        """SageMath (notebook) : les blocs de latex_blocks, chacun dans son $$…$$ (une seule formule
        trop longue n'est pas affichée par KaTeX) ; en mode texte (console), le __repr__."""
        from sage.repl.rich_output.output_basic import OutputLatex
        if OutputLatex in display_manager.supported_output():
            return OutputLatex("\n".join("$$" + b + "$$" for b in self.latex_blocks(max_terms=AFFICHAGE_MAX)))
        return None

    def __repr__(self):
        return (f"{self.nom}: {len(self.termes)} term{'' if len(self.termes) == 1 else 's'} "
                "(LaTeX display in Jupyter or with .show(); string: .latex())")

    def __len__(self):
        return len(self.termes)


def _formule(nom, k, monomes, style, avec_f):
    """Assemble la FormuleGenerale à partir de {monôme d'invariants : coefficient (Lu)}."""
    MM = style == "MM"
    termes = {}
    for mono, c in monomes.items():
        if avec_f:
            Jf, fermes = mono
            invs = list(fermes) + [Jf]
        else:
            invs = list(mono)
        compteur, facteur, puiss_i = [0], fmpq(1), 0
        simples, autres, avec_f_ind, nb = {}, [], [], 0
        for J in invs:
            fac, e, tex, simple = _rendu_invariant(J, compteur, style)
            facteur *= fac
            puiss_i += e
            nb += len(J[0])
            if simple:
                simples[tex] = simples.get(tex, 0) + 1
            elif "F" in J[0] or "G" in J[0]:
                avec_f_ind.append(tex)
            else:
                autres.append(tex)
        parts, f_parts = [], []
        # ordre : r^X avant Δr^X avant |R|²… ; le facteur contenant f en dernier
        symbole = lambda t: re.search(r"(?<![a-zA-Z\\])[fg](?![a-zA-Z])", t) is not None
        for tex, e in sorted(simples.items(), key=lambda t: (symbole(t[0]), len(t[0]), t[0])):
            if e > 1:
                tex = (f"({tex})" if (" " in tex.strip() or "^" in tex) else tex) + f"^{{{e}}}"
            (f_parts if symbole(tex) else parts).append(tex)
        latex = r"\, ".join(parts + autres + f_parts + avec_f_ind)
        coef = c * facteur * (fmpq(1, 2 ** k) if MM else 1)
        # (√−1)^e : e pair -> signe ; e impair -> √−1 en tête du monôme
        puiss_i %= 4
        if puiss_i >= 2:
            coef, puiss_i = -coef, puiss_i - 2
        if puiss_i == 1:
            latex = I_TEX + latex
        cle = (nb, latex)
        termes[cle] = termes.get(cle, 0) + coef
    liste = [(c, cle[1]) for cle, c in sorted(termes.items()) if c != 0]
    pref = (r"\frac{1}{\pi}" if k == 1 else rf"\frac{{1}}{{\pi^{{{k}}}}}") if (MM and k > 0) else ""
    return FormuleGenerale(nom, pref, liste, k, style)


# ======================================================================================
# 6. Fonctions publiques
# ======================================================================================

def bergman_general(k, style="MM"):
    """
    General formula of b_k (any dimension n, E trivial) in terms of the curvature.
    style='MM': notation of Ma–Marinescu (intrinsic when it exists: r^X, Δ ≥ 0, |R^{TX}|²,
    |Ric_ω|², ⟨ , ⟩_ω; otherwise components in their coordinates, where g^{TX}(∂_i, ∂_j̄) =
    δ_ij/2, Ric_{i j̄} = 2 R_{i j̄ k k̄}, r^X = 8 R_{i ī k k̄}); style='Lu': notation of Lu (ρ,
    Δ = g^{j̄i}∂_i∂_j̄, unitary frame of g = ∂∂̄φ).  Covariant indices R_{i j̄ k l̄ ; m n̄}
    (holomorphic derivatives first), summation over each pair (x, x̄).  Times: k ≤ 4 at once,
    k = 5 (358 terms) ~2 s, k = 6 (3248 terms) ~1 min.  French name: bergman_generale.
    """
    k = int(k)                     # (entier de Sage, flint… -> int)
    return _formule(f"b_{{{k}}}", k, bergman_invariants(k), style, avec_f=False)


def toeplitz_general(k, style="MM"):
    """
    General formula of b_{k,f}, where T_{f,p}(x,x) = Σ_k b_{k,f} p^{n−k} (same notation as
    bergman_general; f_{;i j̄ …}: covariant derivatives of f).  French name: toeplitz_generale.
    """
    k = int(k)                     # (entier de Sage, flint… -> int)
    return _formule(f"b_{{{k},f}}", k, toeplitz_invariants(k), style, avec_f=True)


def toeplitz_product_general(k, style="MM"):
    """
    General formula of C_k(f, g), where T_{f,p} T_{g,p} = Σ_k p^{−k} T_{C_k(f,g),p} (k ≥ 1; same
    notation as bergman_general): f is only differentiated in holomorphic directions
    (f_{;i j …}), g in antiholomorphic ones (g_{;ī j̄ …}).  French name: produit_toeplitz_general.
    """
    k = int(k)                     # (entier de Sage, flint… -> int)
    return _formule(f"C_{{{k}}}(f,g)", k, produit_invariants(k), style, avec_f=True)


# noms français (comme pour les autres commandes du paquet)
bergman_generale = bergman_general
toeplitz_generale = toeplitz_general
produit_toeplitz_general = toeplitz_product_general
GeneralFormula = FormuleGenerale

__all__ = ["bergman_general", "toeplitz_general", "toeplitz_product_general", "GeneralFormula",
           "bergman_generale", "toeplitz_generale", "produit_toeplitz_general", "FormuleGenerale"]
