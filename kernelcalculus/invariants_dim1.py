"""
invariants_dim1.py — écrire b_k en dimension 1 à l'aide de la courbure scalaire ρ
et de ses dérivées (formules « à la Lu »). Nécessite sympy.

Conventions (celles de Z. Lu, vérifiées dans tests_lu.py) :
    g = ∂∂̄φ  (métrique, ω = (i/2π) g dz∧dz̄),   ρ = -g⁻¹ ∂∂̄ log g,
    Δf = g⁻¹ ∂∂̄ f,   |∂f|² = g⁻¹ ∂f ∂̄f,   Γ = ∂ log g  (symbole de Christoffel),
    ∇²f = ∂∂f - Γ ∂f  (dérivée covariante seconde de type (2,0)),
    |∇²ρ|² = g⁻² ∇²ρ · conj(∇²ρ),   ⟨∂ρ, ∂Δρ⟩ + c.c. = g⁻¹ (∂ρ ∂̄Δρ + ∂̄ρ ∂Δρ).
Avec ces conventions, b_1 = ρ/2.

Méthode
-------
1. En K-coordonnées, φ = |z|² + Σ a_{p q̄} z^p z̄^q (p, q ≥ 2), avec des a_{p q̄} symboliques.
2. On calcule chaque invariant I_j en z = 0 comme polynôme en les a_{p q̄}, par des
   séries tronquées (SymPy) : c'est un calcul INDÉPENDANT du moteur.
3. On écrit b_k (calculé par formel.py) = Σ_j x_j I_j et on identifie les coefficients
   de chaque monôme en a : c'est un système linéaire exact en les x_j.
   S'il n'a pas de solution, la liste d'invariants est incomplète (ou il y a une erreur) :
   le programme le signale.

Contrairement au reste du paquet (python-flint), ce fichier utilise SymPy : `sp.symbols`
crée des symboles, `sp.diff(f, z, zb)` dérive (ici ∂_z ∂_z̄ f), `sp.expand` développe,
`f.subs({z: 0, zb: 0})` évalue en 0, `sp.Poly(expr, z, zb).terms()` donne la liste des
couples ((i, j), coefficient) du polynôme en z, z̄.  Les formules ∂, ∂̄ sont prises au sens
formel : z et zb sont deux variables indépendantes.
"""

import sympy as sp

z, zb = sp.symbols("z zb")                  # deux symboles SymPy, notés z et z̄ dans les formules


# ---------------------------------------------------------------------------
#  Séries tronquées
# ---------------------------------------------------------------------------

def tronquer(expr, D):
    """Garde les termes de degré total ≤ D en (z, zb)."""
    P = sp.Poly(sp.expand(expr), z, zb)
    return sum((c * z**i * zb**j for (i, j), c in P.terms() if i + j <= D), sp.Integer(0))


def log1p_serie(E, D):
    """log(1 + E) tronqué au degré D (E s'annule en 0)."""
    res, puiss = sp.Integer(0), sp.Integer(1)
    for m in range(1, D + 1):
        puiss = tronquer(puiss * E, D)
        if puiss == 0:
            break
        res += sp.Rational((-1) ** (m + 1), m) * puiss
    return tronquer(res, D)


def inverse_serie(E, D):
    """1/(1 + E) tronqué au degré D."""
    res, puiss = sp.Integer(1), sp.Integer(1)
    for _ in range(D):
        puiss = tronquer(-puiss * E, D)
        if puiss == 0:
            break
        res += puiss
    return tronquer(res, D)


# ---------------------------------------------------------------------------
#  Potentiel générique et invariants
# ---------------------------------------------------------------------------

def symboles_a(degre_max):
    """
    Les symboles a_{p q̄} (p, q ≥ 2, p + q ≤ degre_max), nommés comme dans formel.py
    (par ex. a_{2 3̄} s'appelle 'a2_3', comme formel._nom((2,), (3,))) ;
    dictionnaire {(p, q): symbole SymPy}.
    Remarque : les symboles sont ici des symboles SymPy sans hypothèse ; la relation
    a_{q p̄} = conj(a_{p q̄}) n'est pas utilisée (l'identification est faite coefficient
    par coefficient, en traitant tous les a comme indépendants).
    """
    return {(p, q): sp.Symbol(f"a{p}_{q}") for p in range(2, degre_max - 1)
            for q in range(2, degre_max - p + 1)}


def invariants(k):
    """
    Dictionnaire {nom: valeur en 0} des invariants de poids 2k (k = 2, 3, 4),
    en fonction des symboles a_{p q̄}. Renvoie aussi les symboles.
    """
    D = 2 * k + 2                                   # b_k dépend de φ jusqu'au degré 2k + 2
    a = symboles_a(D)
    phi = z * zb + sum(c * z**p * zb**q for (p, q), c in a.items())
    # Budget de degrés : φ est connu jusqu'au degré D, donc g = ∂∂̄φ jusqu'au degré N = D − 2 ;
    # chaque ∂∂̄ supplémentaire fait perdre 2 degrés (ρ : N − 2, Δρ : N − 4, …).  Le second
    # argument d de lap et grad2 est le degré auquel on tronque le résultat.
    N = D - 2                                       # degré utile des séries
    g = tronquer(sp.diff(phi, z, zb), N)            # g = 1 + E
    E = g - 1
    ginv = inverse_serie(E, N)
    logg = log1p_serie(E, N)
    Gam = sp.diff(logg, z)                          # Γ = ∂ log g
    # « lambda » définit une petite fonction sans nom (wiki, Notions de Python) :
    #   lap(f, d)      = Δf = g⁻¹ ∂∂̄f, tronqué au degré d ;
    #   en0(f)         = f(0) ;
    #   grad2(f, h, d) = g⁻¹ ∂f ∂̄h, tronqué au degré d   (grad2(f, f, d) = |∂f|² pour f réel).
    lap = lambda f, d: tronquer(ginv * sp.diff(f, z, zb), d)
    rho = -lap(logg, N - 2)                         # ρ = −g⁻¹ ∂∂̄ log g
    en0 = lambda f: sp.expand(f.subs({z: 0, zb: 0}))
    grad2 = lambda f, h, d: tronquer(ginv * sp.diff(f, z) * sp.diff(h, zb), d)

    I = {}
    if k == 2:
        I["Δρ"] = en0(lap(rho, 0))
        I["ρ²"] = en0(rho) ** 2
    elif k == 3:
        L1 = lap(rho, 2)
        I["Δ²ρ"] = en0(lap(L1, 0))
        I["ρ Δρ"] = en0(rho) * en0(L1)
        I["|∂ρ|²"] = en0(grad2(rho, rho, 0))
        I["ρ³"] = en0(rho) ** 3
    elif k == 4:
        L1 = lap(rho, 4)
        L2 = lap(L1, 2)
        r0, l10 = en0(rho), en0(L1)
        I["Δ³ρ"] = en0(lap(L2, 0))
        I["ρ Δ²ρ"] = r0 * en0(L2)
        I["(Δρ)²"] = l10 ** 2
        I["ρ² Δρ"] = r0 ** 2 * l10
        I["ρ |∂ρ|²"] = r0 * en0(grad2(rho, rho, 0))
        I["⟨∂ρ,∂Δρ⟩+c.c."] = en0(grad2(rho, L1, 0) + grad2(L1, rho, 0))
        H = tronquer(sp.diff(rho, z, 2) - Gam * sp.diff(rho, z), 2)      # ∇²ρ (type (2,0))
        # Hb = ∂̄²ρ − (∂̄ log g) ∂̄ρ : le conjugué de ∇²ρ (ρ et g sont réels)
        Hb = tronquer(sp.diff(rho, zb, 2) - sp.diff(logg, zb) * sp.diff(rho, zb), 2)
        I["|∇²ρ|²"] = en0(H) * en0(Hb)                 # g(0) = 1
        I["ρ⁴"] = r0 ** 4
    else:
        raise NotImplementedError("invariant bases are written for k = 2, 3, 4")
    return I, a


def identifier(k, bk_sympy):
    """
    Cherche x_j (rationnels) tels que b_k = Σ x_j I_j (identité de polynômes en les a).
    bk_sympy : b_k comme expression SymPy en les a (voir formel_vers_sympy).
    Renvoie (solution {nom: x_j}, reste, libres) ; reste = 0 si l'identification est exacte,
    et libres est la liste des inconnues x_j laissées libres par le système (elles sont alors
    prises égales à 0 : les invariants correspondants ne sont pas indépendants).
    Si le système n'a pas de solution, renvoie (None, diff) — un couple, et non un triplet —
    où diff = b_k − Σ x_j I_j (avec les x_j inconnus).
    """
    I, a = invariants(k)
    noms = list(I)                                  # les noms des invariants, dans l'ordre
    x = sp.symbols(f"x0:{len(noms)}")               # les inconnues x0, x1, …, x_{m-1}
    diff = sp.expand(bk_sympy - sum(xi * I[nm] for xi, nm in zip(x, noms)))
    # diff est un polynôme en les a, à coefficients affines en les x : chaque coefficient
    # doit être nul.  « *a.values() » passe les symboles a un par un comme arguments.
    equations = sp.Poly(diff, *a.values()).coeffs()
    sol = sp.solve(equations, x, dict=True)
    if not sol:
        return None, diff
    sol = sol[0]
    libres = [xi for xi in x if xi not in sol]
    valeurs = {nm: sp.nsimplify(sol.get(xi, 0)).subs({l: 0 for l in libres})
               for xi, nm in zip(x, noms)}
    reste = sp.expand(bk_sympy - sum(v * I[nm] for nm, v in valeurs.items()))
    return valeurs, reste, libres


def formel_vers_sympy(M, bk):
    """
    Polynôme flint de formel.py (symboles a..) -> expression SymPy.
    Les paramètres du modèle ('t', puis les a) sont lus à leur position M.position[nom] ;
    c.p, c.q sont le numérateur et le dénominateur du rationnel flint c.
    Les exposants de z, z̄, w, w̄, pi, ipi sont ignorés (b_k n'en dépend pas).
    """
    res = 0
    for e, c in bk.to_dict().items():
        terme = sp.Rational(int(c.p), int(c.q))
        for nom in M.parametres:
            k = M.position[nom]
            if e[k]:
                terme *= sp.Symbol(nom) ** int(e[k])
        res += terme
    return sp.expand(res)
