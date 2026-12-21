"""
symboles.py — écrire un symbole (ou un potentiel) par une FORMULE, au lieu d'un polynôme
(optionnel : nécessite sympy).

Le programme ne travaille qu'avec des polynômes : un symbole f est donné par son développement de
Taylor en x_0 (wiki, Toeplitz, §6, « Degrés nécessaires »).  La fonction jet() calcule ce
développement à partir d'une expression SymPy écrite avec les variables z1, z̄1 = zb1, … :

    import sympy as sp
    from kernelcalculus import modele_kahler, DeveloppementKahler
    from kernelcalculus.symboles import variables_sympy, jet
    M = modele_kahler(1)
    (z,), (zb,) = variables_sympy(M)          # symboles SymPy z1, zb1
    u = sp.pi * z * zb
    f = jet(M, u / (1 + u), 6)                 # ζ = π|z|²/(1 + π|z|²), jusqu'au degré 6
    # f est un polynôme du modèle M, utilisable dans X.toeplitz(f, 3), X.produit(f, f, 2)…

Coefficients acceptés : rationnels, puissances ENTIÈRES de π (positives ou négatives : π^{-k} devient
ipi^k), le nombre i (modèle créé avec avec_i=True), et les paramètres du modèle (par leur nom).
Une puissance non entière de π (√π…) ou une fonction non développée provoque une erreur claire.
Les noms z1, zb1, … sont ceux qu'utilise aussi affichage.en_sympy : un résultat converti par
en_sympy peut donc être redonné à jet().

Python peu courant dans ce fichier :
  * sp.series(e, t, 0, N) : développement de Taylor de e en t = 0 jusqu'à t^{N-1} (plus un terme
    O(t^N), retiré par .removeO()) ;
  * sp.Add.make_args(s) : la liste des termes d'une somme ; sp.Mul.make_args(terme) : la liste des
    facteurs d'un produit ; f.as_base_exp() : le couple (base, exposant) de f = base^exposant.
"""
import flint


def variables_sympy(M):
    """Les symboles SymPy (z1, …, zn) et (zb1, …, zbn) du modèle M, sous forme de deux tuples."""
    import sympy as sp                        # import ici : sympy n'est pas obligatoire
    zs = tuple(sp.Symbol(f"z{i+1}") for i in range(M.n))
    zbs = tuple(sp.Symbol(f"zb{i+1}") for i in range(M.n))
    return zs, zbs


def jet(M, expr, degre):
    """
    Développement de Taylor en 0 de l'expression SymPy expr, jusqu'au degré total 'degre' en
    (z, z̄), sous forme de polynôme du modèle M.
    Méthode : on remplace z_i par t z_i et z̄_i par t z̄_i ; le coefficient de t^d est la partie
    homogène de degré d, donc la série en t jusqu'à t^degre donne le jet cherché.
    """
    import sympy as sp
    zs, zbs = variables_sympy(M)
    t = sp.Symbol("t_jet")
    e = sp.sympify(expr).subs({v: t * v for v in zs + zbs}, simultaneous=True)
    serie = sp.expand(sp.series(e, t, 0, degre + 1).removeO().subs(t, 1))
    res = M.zero
    for terme in sp.Add.make_args(serie):
        if terme == 0:
            continue
        p = M.un
        for facteur in sp.Mul.make_args(terme):
            base, exposant = facteur.as_base_exp()
            if facteur.is_Rational:
                p = p * flint.fmpq(int(facteur.p), int(facteur.q))
            elif facteur == sp.I:
                if "I" not in M.par:
                    raise ValueError("the symbol contains i: create the model with with_i=True")
                p = p * M.par["I"]
            elif not exposant.is_Integer:
                raise ValueError(f"non-integer power in the symbol: {facteur}")
            elif base == sp.pi:
                k = int(exposant)
                p = p * (M.pi**k if k > 0 else M.ipi**(-k))
            elif base in zs:
                p = p * M.z[zs.index(base)]**int(exposant)
            elif base in zbs:
                p = p * M.zb[zbs.index(base)]**int(exposant)
            elif isinstance(base, sp.Symbol) and str(base) in M.par:
                p = p * M.par[str(base)]**int(exposant)
            else:
                raise ValueError(f"unrecognised factor in the symbol: {facteur} "
                                 "(parameter not declared in the model?)")
        res = res + p
    return M.normaliser(res)
