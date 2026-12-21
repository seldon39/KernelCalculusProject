"""
affichage.py — présenter joliment les résultats (optionnel : nécessite sympy).

Les résultats du programme sont des polynômes python-flint écrits avec les
variables  pi  et  ipi (= 1/π). Ces fonctions les convertissent en expressions
SymPy (avec le vrai π) pour les simplifier, les afficher ou les exporter en LaTeX.

    from kernelcalculus.affichage import en_sympy, en_latex
    b2 = coefficient_bergman_kahler(M, psi, 2)
    print(en_sympy(M, b2))     # expression SymPy, ex. 16*f2**2 - 12*f3
    print(en_latex(M, b2))     # chaîne LaTeX, ex. 16 f_{2}^{2} - 12 f_{3}
(Exemple 2 de exemples/exemple.py : ψ = f2 (π|z|²)² + f3 (π|z|²)³.)
"""


def en_sympy(M, p):
    """
    Convertit un résultat (polynôme flint en pi, ipi, paramètres, et éventuellement
    z, z̄, w, w̄) en expression SymPy. Les paramètres gardent leur nom ; la variable
    auxiliaire 't' des modèles kählériens est ignorée.
    Chaque monôme c · pi^a ipi^b · z^… · paramètres^… devient c · π^{a−b} · z^… · paramètres^…
    (le paramètre 'I' devient le nombre i de SymPy), puis l'expression est simplifiée.
    """
    import sympy as sp                       # import ici : sympy n'est pas obligatoire
    if isinstance(p, list):                  # résultat matriciel (fibré E) : matrice SymPy
        # (en_sympy s'appelle elle-même sur chaque case : appel « récursif »)
        return sp.Matrix([[en_sympy(M, x) for x in ligne] for ligne in p])
    n = M.n
    noms_z = ([f"z{i+1}" for i in range(n)] + [f"zb{i+1}" for i in range(n)]
              + [f"w{i+1}" for i in range(n)] + [f"wb{i+1}" for i in range(n)])
    vars_z = sp.symbols(noms_z)
    # la variable interne t (premier paramètre des modèles de modele_kahler) n'est pas affichée
    cache_t = getattr(M, "avec_t", False)   # False si M n'a pas d'attribut avec_t
    # params : couples (position du paramètre dans les tuples d'exposants, symbole SymPy)
    params = [(M.position[nom], sp.Symbol(nom)) for k, nom in enumerate(M.parametres)
              if not (cache_t and k == 0)]
    k_pi, k_ipi = M.position["pi"], M.position["ipi"]
    res = 0
    # c.p, c.q : numérateur et dénominateur du rationnel flint c
    for e, c in p.to_dict().items():
        terme = sp.Rational(int(c.p), int(c.q)) * sp.pi ** (int(e[k_pi]) - int(e[k_ipi]))
        for v, k in zip(vars_z, e[:4 * n]):
            terme *= v ** int(k)
        for k, sym in params:
            terme *= (sp.I if str(sym) == "I" else sym) ** int(e[k])
        res += terme
    return sp.simplify(res)


def en_latex(M, p):
    """Chaîne LaTeX du résultat (via SymPy ; une matrice pour un résultat matriciel)."""
    import sympy as sp
    return sp.latex(en_sympy(M, p))
