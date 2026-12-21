"""
evaluation.py — EXPÉRIMENTAL (avec dimension_n.py) : valeur en x_0 d'une formule générale
AFFICHÉE (notation de Ma–Marinescu) sur une variété donnée.

    from kernelcalculus.sagemath import CP
    from kernelcalculus.dimension_n import bergman_general
    X = CP(2)
    bergman_general(3).evaluate(X)          # = X.bergman(3)[3], calculé autrement

La formule est relue terme à terme (sa chaîne LaTeX), et chaque terme est calculé directement à
partir du potentiel φ = π|z|² + ψ de la variété : métrique h = g^{TX} = (1/2π) ∂∂̄φ, courbure
R_{ij̄kl̄} = −∂_k∂_l̄ h_{ij̄} + h^{pq̄} ∂_k h_{iq̄} ∂_l̄ h_{pj̄} (celle de g^{TX}, pas celle de g = ∂∂̄φ),
dérivées covariantes avec les symboles de Christoffel de g^{TX}.  Rien ne passe par les coordonnées normales ni par les graphes de
dimension_n : ce calcul est indépendant de la méthode qui a produit la formule, et sert à la
vérifier (tests/tests_dimension_n.py, section H).

Conventions de Ma–Marinescu (arXiv:1009.4405, §0 et (3.5)–(3.6)), appliquées à partir de leurs
définitions : en x_0, g^{TX}(∂_i, ∂_j̄) = δ_ij/2 (donc ⟨dz_i, dz̄_j⟩_ω = 2δ_ij) ; ⟨ , ⟩_ω est
l'appariement C-bilinéaire : ⟨dz_l∧dz̄_m, dz_k∧dz̄_q⟩ = −4 δ_lq δ_mk, ⟨dz_k⊗dz_l, dz̄_m⊗dz̄_q⟩ =
4 δ_km δ_lq ; Ric_ω = Ric(J·,·) = √−1 Ric_{lk̄} dz_l ∧ dz̄_k avec Ric_{lk̄} = 2 R_{lk̄qq̄} ;
r^X = 8 R_{l l̄ q q̄} ; |Ric_ω|² = Σ_{a<b} Ric_ω(e_a, e_b)² dans un repère orthonormé réel ;
indices : composantes dans ces coordonnées, sommées avec δ.

Les champs sont des polynômes du modèle M du paquet (variables z, z̄, π, 1/π, paramètres),
tronqués en degré (z, z̄) : seul le jet utile en x_0 est gardé.
"""
import re
from itertools import product
import flint


class GeometrieMM:
    """Courbure de g^{TX} et ses dérivées covariantes, pour φ = π|z|² + psi (modèle M)."""

    def __init__(self, M, psi, symboles, degre):
        """psi, symboles {nom: polynôme} : polynômes de M (en z, z̄) ; degre : troncature en (z, z̄)."""
        self.M, self.n, self.degre = M, M.n, degre
        rn = range(M.n)
        # La construction ci-dessous suppose A(0) = 0, c'est-à-dire ψ sans terme z_i z̄_j de degré ≤ 2
        # (la partie quadratique mixte de φ est π|z|²) ; sinon (g^{TX})^{-1} serait faux.
        n = M.n
        mixtes = [e for e in psi.to_dict() if any(e[:n]) and any(e[n:2 * n]) and sum(e[:2 * n]) <= 2]
        if mixtes:
            raise ValueError("ψ must be O(|z|³) apart from pluriharmonic terms: the quadratic part of φ "
                             "in z, z̄ must be π|z|² (wiki: Computing b_k, “Reducing to the required form”)")
        self.zero = M.zero
        demi = flint.fmpq(1, 2)
        dz, dw = self.dz, self.dw
        # g^{TX} = ½ (I + A), A = (1/π) ∂∂̄ψ ;  (g^{TX})^{-1} = 2 Σ_k (−A)^k
        A = [[self.t(M.ipi * dw(dz(psi, i), j)) for j in rn] for i in rn]
        un = [[M.un if i == j else M.zero for j in rn] for i in rn]
        h = [[un[i][j] * demi + A[i][j] * demi for j in rn] for i in rn]
        hinv = [[un[i][j] * 2 for j in rn] for i in rn]
        puiss = [[un[i][j] * 2 for j in rn] for i in rn]
        for _ in range(degre):
            puiss = [[self.t(-sum((puiss[i][l] * A[l][j] for l in rn), M.zero)) for j in rn] for i in rn]
            hinv = [[hinv[i][j] + puiss[i][j] for j in rn] for i in rn]
        self.hinv = hinv     # Σ_l h[a][l] hinv[l][s] = δ_as  (g^{s l̄} = hinv[l][s])
        self.Gam = {(s, m, a): self.t(sum((hinv[l][s] * dz(h[a][l], m) for l in rn), M.zero))
                    for s in rn for m in rn for a in rn}
        self.Gamb = {(s, m, b): self.t(sum((hinv[s][l] * dw(h[l][b], m) for l in rn), M.zero))
                     for s in rn for m in rn for b in rn}
        self.R = {(i, j, k, l): self.t(-dw(dz(h[i][j], k), l)
                                       + sum((hinv[p][m] * dz(h[i][p], k) * dw(h[m][j], l)
                                              for p in rn for m in rn), M.zero))
                  for i in rn for j in rn for k in rn for l in rn}
        self.symboles = {nom: self.t(p) for nom, p in symboles.items()}
        self._cache = {}

    # -- outils --------------------------------------------------------------------------
    def t(self, p, degre=None):
        """Normalise (π · 1/π = 1, I² = −1) et tronque en degré (z, z̄)."""
        n, d = self.n, self.degre if degre is None else degre
        p = self.M.normaliser(p)
        return self.M.ctx.from_dict({e: c for e, c in p.to_dict().items() if sum(e[:2 * n]) <= d})

    def dz(self, p, i):
        return p.derivative(i)

    def dw(self, p, i):
        return p.derivative(self.n + i)

    def en_0(self, p):
        """Valeur en z = z̄ = 0 (polynôme en π, 1/π et les paramètres)."""
        n = self.n
        return self.M.ctx.from_dict({e: c for e, c in p.to_dict().items() if not any(e[:4 * n])})

    def nabla(self, T, sortes, holo):
        R, n = {}, self.n
        for K, val in T.items():
            for x in range(n):
                v = self.dz(val, x) if holo else self.dw(val, x)
                for pos, s_ in enumerate(sortes):
                    if s_ != ("h" if holo else "a"):
                        continue
                    for s in range(n):
                        K2 = K[:pos] + (s,) + K[pos + 1:]
                        v -= (self.Gam[(s, x, K[pos])] if holo else self.Gamb[(s, x, K[pos])]) * T[K2]
                R[K + (x,)] = self.t(v)
        return R, sortes + ["h" if holo else "a"]

    def tenseur(self, base, mot):
        """base_{…;mot} (base 'R' ou un symbole), mot : suite de 'h'/'a' (dérivées dans cet ordre)."""
        cle = (base, mot)
        if cle not in self._cache:
            if mot == "":
                T, sortes = (self.R, ["h", "a", "h", "a"]) if base == "R" else ({(): self.symboles[base]}, [])
                self._cache[cle] = (T, sortes)
            else:
                T, sortes = self.tenseur(base, mot[:-1])
                self._cache[cle] = self.nabla(T, sortes, mot[-1] == "h")
        return self._cache[cle]

    def laplacien(self, S, degre):
        """Δ S = −2 g^{TX, s l̄} ∂_s ∂_l̄ S (Laplacien positif de Ma–Marinescu), champ jusqu'au degré degre."""
        n, t = self.n, lambda p: self.t(p, degre)
        return t(-2 * sum((t(self.hinv[l][s]) * t(self.dw(self.dz(S, s), l))
                           for s in range(n) for l in range(n)), self.zero))

    def champ_rX(self, degre):
        """r^X = 2 g^{i j̄} g^{k l̄} R_{i j̄ k l̄}, champ jusqu'au degré degre."""
        n, t = self.n, lambda p: self.t(p, degre)
        hi = [[t(x) for x in l] for l in self.hinv]
        return t(2 * sum((t(hi[j][i] * hi[l][k]) * t(self.R[(i, j, k, l)])
                          for i in range(n) for j in range(n) for k in range(n)
                          for l in range(n)), self.zero))


# -- lecture des formules affichées -------------------------------------------------------

_U = r"(r\^X|f|g)"
_MOTIFS = [
    ("i", re.compile(r"\\sqrt\{-1\}")),
    ("puiss", re.compile(r"\(((?:[^()])*)\)\^\{(\d+)\}")),
    ("lap", re.compile(r"\\Delta(?:\^\{(\d+)\})? (r\^X|f|g)\b")),
    ("normR", re.compile(r"\|R\^\{TX\}\|\^2")),
    ("normRic", re.compile(r"\|\\mathrm\{Ric\}_\\omega\|\^2")),
    ("app", re.compile(r"\\langle (.*?)\\rangle_\\omega")),
    ("Ric", re.compile(r"\\mathrm\{Ric\}_\{([^{}]*)\}")),
    ("R", re.compile(r"R_\{([^{}]*)\}")),
    ("rX", re.compile(r"r\^X(?:_\{([^{}]*)\})?")),
    ("sym", re.compile(r"(f|g)(?:_\{([^{}]*)\})?")),
    ("sep", re.compile(r"\s+|\\,")),
]
_FORMES = [
    ("wedge", re.compile(r"\\partial " + _U + r"\\wedge \\bar\\partial " + _U + "$")),
    ("ric", re.compile(r"\\mathrm\{Ric\}_\\omega$")),
    ("ddb", re.compile(r"\\partial\\bar\\partial " + _U + "$")),
    ("d20", re.compile(r"D\^\{1,0\}\\partial " + _U + "$")),
    ("d02", re.compile(r"D\^\{0,1\}\\bar\\partial " + _U + "$")),
    ("d10", re.compile(r"\\partial " + _U + "$")),
    ("d01", re.compile(r"\\bar\\partial " + _U + "$")),
]


def _indices(texte):
    """'i \\bar k j;\\bar m' -> ([(i, False), (k, True), (j, False)], [(m, True)])."""
    propre, _, der = texte.partition(";")
    lire = lambda s: [(b or a, bool(b)) for b, a in re.findall(r"\\bar\s*([a-z])|([a-z])", s)]
    return lire(propre), lire(der)


def _lire(mono):
    """Monôme (LaTeX) -> liste de facteurs (nature, groupes)."""
    pos, facteurs = 0, []
    while pos < len(mono):
        for nom, motif in _MOTIFS:
            m = motif.match(mono, pos)
            if m and m.end() > pos:
                if nom != "sep":
                    facteurs.append((nom, m.groups()))
                pos = m.end()
                break
        else:
            raise ValueError(f"cannot read: {mono[pos:pos + 30]!r}")
    return facteurs


def _somme(G, termes):
    return G.M.normaliser(sum(termes, G.zero))


def _scalaire(G, u, mot):
    """Composantes en 0, dans les coordonnées, de u_{;mot} (u = r^X, f, g)."""
    n = G.n
    if u == "r^X":
        T, _ = G.tenseur("R", mot)
        return {K: 8 * _somme(G, (G.en_0(T[(x, x, y, y) + K]) for x in range(n) for y in range(n)))
                for K in product(range(n), repeat=len(mot))}
    T, _ = G.tenseur(u, mot)
    return {K: G.en_0(T[K]) for K in product(range(n), repeat=len(mot))}


def _ric(G):
    """Ric_{lk̄} = 2 R_{lk̄qq̄} (coordonnées de Ma–Marinescu)."""
    T, _ = G.tenseur("R", "")
    n = G.n
    return {(l, k): 2 * _somme(G, (G.en_0(T[(l, k, q, q)]) for q in range(n)))
            for l in range(n) for k in range(n)}


def _forme(G, texte):
    """Une forme nommée comme chez Ma–Marinescu -> (type, composantes, puissance de √−1)."""
    n = G.n
    for nom, motif in _FORMES:
        m = motif.match(texte.strip())
        if not m:
            continue
        if nom == "wedge":
            a, b = _scalaire(G, m.group(1), "h"), _scalaire(G, m.group(2), "a")
            return "11", {(i, j): G.M.normaliser(a[(i,)] * b[(j,)]) for i in range(n) for j in range(n)}, 0
        if nom == "ric":
            return "11", _ric(G), 1
        mot = {"ddb": "ha", "d20": "hh", "d02": "aa", "d10": "h", "d01": "a"}[nom]
        typ = {"ddb": "11", "d20": "20", "d02": "02", "d10": "10", "d01": "01"}[nom]
        return typ, _scalaire(G, m.group(1), mot), 0
    raise ValueError(f"unknown form: {texte!r}")


def _apparier(G, texte):
    """⟨A, B⟩_ω -> (polynôme, puissance de √−1)."""
    prof, coupe = 0, None
    for i, c in enumerate(texte):
        prof += {"{": 1, "}": -1}.get(c, 0)
        if c == "," and prof == 0:
            coupe = i
    (ta, ca, ea), (tb, cb, eb) = _forme(G, texte[:coupe]), _forme(G, texte[coupe + 1:])
    rn = range(G.n)
    if {ta, tb} == {"10", "01"}:                      # ⟨dz_i, dz̄_j⟩ = 2 δ_ij
        v = 2 * _somme(G, (ca[(i,)] * cb[(i,)] for i in rn))
    elif {ta, tb} == {"20", "02"}:                    # ⟨dz_k⊗dz_l, dz̄_m⊗dz̄_q⟩ = 4 δ_km δ_lq
        v = 4 * _somme(G, (ca[(k, l)] * cb[(k, l)] for k in rn for l in rn))
    elif ta == tb == "11":                            # ⟨dz_l∧dz̄_m, dz_k∧dz̄_q⟩ = −4 δ_lq δ_mk
        v = -4 * _somme(G, (ca[(l, m)] * cb[(m, l)] for l in rn for m in rn))
    else:
        raise ValueError(f"cannot pair {ta} and {tb}")
    return v, ea + eb


def _norme_ric(G):
    """
    |Ric_ω|² = Σ_{a<b} Ric_ω(e_a, e_b)², (e_a) = (∂_{x_1}, …, ∂_{y_1}, …) orthonormé en 0.
    Nombres complexes représentés par des couples (partie réelle, partie imaginaire).
    """
    n, M = G.n, G.M
    ric = _ric(G)
    # (dz(e), dz̄(e)) pour le repère réel : ∂_x -> (1, 1), ∂_y -> (i, −i), en couples (ré, im)
    base = [(l, (1, 0), (1, 0)) for l in range(n)] + [(l, (0, 1), (0, -1)) for l in range(n)]
    mul = lambda a, b: (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
    total_re, total_im = M.zero, M.zero
    for a in range(2 * n):
        for b in range(a + 1, 2 * n):
            re_, im_ = M.zero, M.zero
            for l in range(n):
                for k in range(n):
                    c = (0, 0)
                    if base[a][0] == l and base[b][0] == k:       # dz_l(e_a) dz̄_k(e_b)
                        m = mul(base[a][1], base[b][2])
                        c = (c[0] + m[0], c[1] + m[1])
                    if base[b][0] == l and base[a][0] == k:       # − dz_l(e_b) dz̄_k(e_a)
                        m = mul(base[b][1], base[a][2])
                        c = (c[0] - m[0], c[1] - m[1])
                    c = mul((0, 1), c)                     # facteur √−1 de Ric_ω
                    re_ += c[0] * ric[(l, k)]
                    im_ += c[1] * ric[(l, k)]
            total_re += M.normaliser(re_ * re_ - im_ * im_)
            total_im += M.normaliser(2 * re_ * im_)
    if M.normaliser(total_im) != 0:
        raise ArithmeticError("|Ric_ω|² is not real")
    return M.normaliser(total_re)


def _composantes(G, base, prop, der):
    """(composantes en 0, emplacements) de base_{prop ; der} ; Ric et r^X sont des traces de R."""
    n = G.n
    mot = "".join("a" if b else "h" for _, b in der)
    T, _ = G.tenseur("R" if base in ("R", "Ric", "rX") else base, mot)
    vals = {}
    for K in product(range(n), repeat=len(prop) + len(der)):
        Kp, Kd = K[:len(prop)], K[len(prop):]
        if base == "R":
            vals[K] = G.en_0(T[Kp + Kd])
        elif base == "Ric":          # Ric_{ij̄} = 2 R_{ij̄ x x̄}
            vals[K] = 2 * _somme(G, (G.en_0(T[Kp + (x, x) + Kd]) for x in range(n)))
        elif base == "rX":           # r^X = 8 R_{x x̄ y ȳ}
            vals[K] = 8 * _somme(G, (G.en_0(T[(x, x, y, y) + Kd]) for x in range(n) for y in range(n)))
        else:
            vals[K] = G.en_0(T[Kd])
    return vals, prop + der


def valeur_monome(G, mono):
    """Valeur en 0 d'un monôme affiché par dimension_n : (polynôme de M, puissance de √−1)."""
    M, n = G.M, G.n
    scal, puiss_i = M.un, 0
    tenseurs = []          # (composantes, liste des (lettre, barre) de ses emplacements)
    frais = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for nom, gr in _lire(mono):
        if nom == "i":
            puiss_i += 1
        elif nom == "puiss":
            v, e = valeur_monome(G, gr[0])
            scal = M.normaliser(scal * v ** int(gr[1]))
            puiss_i += e * int(gr[1])
        elif nom == "lap":
            a = int(gr[0] or 1)
            S = G.champ_rX(2 * a) if gr[1] == "r^X" else G.t(G.symboles[gr[1]], 2 * a)
            for i in range(a):
                S = G.laplacien(S, 2 * (a - i - 1))
            scal = M.normaliser(scal * G.en_0(S))
        elif nom == "normR":
            # |R^{TX}|² = Σ |R(w_i, w̄_j, w_k, w̄_l)|² dans un repère unitaire w = √2 ∂ (facteur 16)
            a, b, c, d = next(frais), next(frais), next(frais), next(frais)
            scal = scal * 16
            for prop in ([(a, 0), (b, 1), (c, 0), (d, 1)], [(b, 0), (a, 1), (d, 0), (c, 1)]):
                tenseurs.append(_composantes(G, "R", prop, []))
        elif nom == "normRic":
            scal = M.normaliser(scal * _norme_ric(G))
        elif nom == "app":
            v, e = _apparier(G, gr[0])
            scal = M.normaliser(scal * v)
            puiss_i += e
        elif nom in ("R", "Ric"):
            prop, der = _indices(gr[0])
            tenseurs.append(_composantes(G, nom, prop, der))
        elif nom == "rX":
            prop, der = _indices(gr[0] or ";")
            tenseurs.append(_composantes(G, "rX", prop, der))
        elif nom == "sym":
            prop, der = _indices(gr[1] or ";")
            tenseurs.append(_composantes(G, gr[0], prop, der))
    # contraction dans les coordonnées de Ma–Marinescu : chaque lettre une fois sans barre, une fois avec
    lettres = sorted({x for _, slots in tenseurs for x, _ in slots})
    for x in lettres:
        if sorted(b for _, slots in tenseurs for y, b in slots if y == x) != [False, True]:
            raise ValueError(f"index {x} is not contracted once: {mono}")
    total = M.zero
    for val in product(range(n), repeat=len(lettres)):
        v = dict(zip(lettres, val))
        p = M.un
        for comp, slots in tenseurs:
            p = p * comp[tuple(v[x] for x, _ in slots)]
            if p == 0:
                break
        total += p
    return M.normaliser(scal * M.normaliser(total)), puiss_i


def valeur_formule(G, F):
    """
    Valeur en 0 de la FormuleGenerale F (style 'MM') : polynôme de M (avec le paramètre I si
    la valeur n'est pas réelle ; erreur si M n'a pas de paramètre I).
    """
    M = G.M
    pair, impair = M.zero, M.zero              # Σ (partie sans √−1), Σ (partie en √−1)
    for c, mono in F.termes:
        p, e = valeur_monome(G, mono)
        e %= 4
        terme = (p * c) if e < 2 else (p * (-c))
        if e % 2 == 0:
            pair += terme
        else:
            impair += terme
    facteur = M.ipi ** F.k
    pair, impair = M.normaliser(pair * facteur), M.normaliser(impair * facteur)
    if impair == 0:
        return pair
    if "I" not in M.par:
        raise ValueError("the value is not real and the model has no parameter I")
    return M.normaliser(pair + M.par["I"] * impair)


def evaluer(F, X, f=None, g=None):
    """
    The value at x_0 of the general formula F on the manifold X (used by F.evaluate):
      * X a manifold of the SageMath interface (Kahler, CP, Ball…), f, g Sage expressions ->
        Sage expression;
      * X a KahlerExpansion of the package, f, g polynomials of its model -> polynomial of the
        model (to_sympy to display it).
    E trivial only; F must be in the style 'MM'.
    """
    if getattr(F, "style", "MM") != "MM":
        raise ValueError("evaluate: the formula must be in the style 'MM'")
    if getattr(X, "HE", None) is not None:
        raise NotImplementedError("evaluate: the bundle E must be trivial")
    R = 2 * F.k
    noms = [nom for nom, s in (("f", f), ("g", g)) if s is not None]
    if hasattr(X, "_donnees_locales"):                         # variété de SageMath (Kahler)
        # seulement les jets de φ, f, g (sans lancer le calcul de Ma–Marinescu du paquet)
        M, psi, jets = X._donnees_locales(tuple(s for s in (f, g) if s is not None), R)
        G = GeometrieMM(M, psi, dict(zip(noms, jets)), R + 2)
        return X._en_sage(valeur_formule(G, F))
    if hasattr(X, "psi") and hasattr(X, "_en_poly"):           # KahlerExpansion
        jets = [X._en_poly(s) for s in (f, g) if s is not None]
        return valeur_formule(GeometrieMM(X.M, X.psi, dict(zip(noms, jets)), R + 2), F)
    raise TypeError("evaluate: X must be a manifold of kernelcalculus.sagemath (Kahler, CP, Ball…) "
                    "or a KahlerExpansion")
