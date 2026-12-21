"""
operateurs.py — opérateurs différentiels écrits avec les lettres z, z̄, b, b^+.

Un Operateur est une somme finie de termes  coef · (mot),  où un « mot » est un
produit de lettres élémentaires, lu comme une composition d'opérateurs :

      ('z', i)  : multiplication par z_i
      ('zb', i) : multiplication par z̄_i
      ('b', i)  : l'opérateur b_i
      ('bp', i) : l'opérateur b_i^+
      ('m', e)  : multiplication par le monôme z^a z̄^b, e = (a_1..a_n, b_1..b_n)

Exemple : le mot (('z',0), ('b',0))  représente  z_1 ∘ b_1 : on applique
d'abord b_1, puis on multiplie par z_1 (on lit de DROITE à GAUCHE, comme en maths).

Les indices sont ceux de Python : ('z', 0) est z_1, ('bp', 1) est b_2^+.

Représentation : un dictionnaire { mot (tuple de lettres) : coefficient }.
Le coefficient est un nombre ou un polynôme (en pi, ipi, paramètres) : il
multiplie le résultat et commute avec tout.  Il ne doit donc contenir ni z ni z̄
(une multiplication par une fonction de Z s'écrit avec les lettres 'z', 'zb', 'm').
Exemple : 3 z_1 b_1 - 2  ↔  { (('z',0), ('b',0)) : 3,  () : -2 }
(le mot vide () est l'identité).

Grâce à la « surcharge » des opérateurs Python +, -, *, on peut écrire
    O = (c / 3) * z(0) * z(0) * b(0) * b(0) - 4 * c / 3
comme sur papier.  Surcharge : quand Python rencontre A * B avec A de la classe
Operateur, il appelle la méthode spéciale A.__mul__(B) définie ci-dessous ; de même
+ → __add__, - → __sub__, -A → __neg__.  Quand le nombre est à GAUCHE (3 * O), Python
essaie d'abord (3).__mul__(O), qui ne sait pas faire, puis appelle O.__rmul__(3) (« r » pour
« right », l'opérateur est l'opérande de droite).  Voir wiki/Notions-de-Python.md, §8.

Ce fichier ne fait aucun calcul de noyau lui-même : la fonction `appliquer` traduit
chaque lettre en l'action correspondante de noyau.py (Remarque 4.4 du wiki).
"""

from . import noyau as nx


class Operateur:
    """
    Opérateur différentiel  Σ_mot coef · mot  (voir le début du fichier).
    Seule donnée : self.termes, le dictionnaire { mot : coefficient }.
    Toutes les opérations (+, -, *, adjoint) renvoient un NOUVEL Operateur et ne
    modifient pas ceux qu'elles reçoivent.
    """

    def __init__(self, termes=None):
        # termes : { mot : coefficient } ; le mot vide () est l'identité.
        # « termes or {} » vaut {} si termes est None ; dict(…) fait une copie.
        self.termes = dict(termes or {})

    # --- construction par +, -, * -------------------------------------------
    # @staticmethod : fonction rangée dans la classe, qui n'utilise pas self
    # (on l'appelle Operateur._en_operateur(x)).
    @staticmethod
    def _en_operateur(x):
        """Convertit un nombre/polynôme x en l'opérateur « multiplication par x »."""
        return x if isinstance(x, Operateur) else Operateur({(): x})

    def __add__(self, autre):
        """A + B : on réunit les deux dictionnaires en additionnant les coefficients d'un même mot."""
        autre = Operateur._en_operateur(autre)
        t = dict(self.termes)
        for mot, c in autre.termes.items():
            t[mot] = t[mot] + c if mot in t else c
        return Operateur(t)

    __radd__ = __add__                        # permet  3 + O  en plus de  O + 3

    def __neg__(self):
        return Operateur({m: -c for m, c in self.termes.items()})

    def __sub__(self, autre):
        return self + (-Operateur._en_operateur(autre))

    def __rsub__(self, autre):
        return Operateur._en_operateur(autre) - self

    def __mul__(self, autre):
        """
        Composition : (A * B) agit comme A ∘ B  (B d'abord).
        (Σ c1·m1) ∘ (Σ c2·m2) = Σ (c1·c2) · (m1 m2) : les mots sont mis bout à bout
        (concaténation de tuples) ; les coefficients commutent avec les lettres.
        Aucune simplification n'est faite (z_1 b_1 et b_1 z_1 + 2 restent deux écritures
        différentes du même opérateur) : les règles (R0)–(R3) n'interviennent qu'au moment
        d'appliquer l'opérateur à un noyau.
        """
        autre = Operateur._en_operateur(autre)
        t = {}
        for m1, c1 in self.termes.items():
            for m2, c2 in autre.termes.items():
                mot = m1 + m2                  # concaténation des mots
                t[mot] = t[mot] + c1 * c2 if mot in t else c1 * c2
        return Operateur(t)

    def __rmul__(self, autre):                 # nombre * Operateur
        return Operateur._en_operateur(autre) * self

    # --- adjoint formel ------------------------------------------------------
    def adjoint(self, M=None):
        """
        Adjoint formel pour la mesure de Lebesgue : on renverse le mot et on
        échange z ↔ z̄, b ↔ b^+  (b_i est l'adjoint de b_i^+, cf. (4.1.77)).
        Si le modèle M est donné, les coefficients sont conjugués
        (M.conj_coefficients) ; sinon ils sont supposés réels.
        Justification : (A ∘ B)^* = B^* ∘ A^* (d'où le mot renversé), la multiplication
        par z_i a pour adjoint la multiplication par z̄_i, et (b_i)^* = b_i^+.
        Un coefficient qui n'est pas un polynôme flint (entier, fmpq) est réel : on le
        garde tel quel (hasattr(c, "to_dict") teste si c possède une méthode to_dict,
        c.-à-d. si c'est un polynôme flint).
        La fonction conj est définie à l'intérieur de adjoint (wiki/Notions-de-Python.md, §9) ;
        reversed(mot) parcourt le mot de la fin vers le début.
        """
        echange = {'z': 'zb', 'zb': 'z', 'b': 'bp', 'bp': 'b'}

        def conj(lettre):
            l, i = lettre
            if l == 'm':                     # conj(z^a z̄^b) = z^b z̄^a
                k = len(i) // 2
                return ('m', i[k:] + i[:k])
            return (echange[l], i)

        t = {}
        for mot, c in self.termes.items():
            m2 = tuple(conj(le) for le in reversed(mot))
            if M is not None and hasattr(c, "to_dict"):      # coefficient polynôme : on le conjugue
                c = M.conj_coefficients(c)
            t[m2] = t[m2] + c if m2 in t else c
        return Operateur(t)

    def __repr__(self):
        """
        Texte affiché par print(O) ou dans la console, par ex. « (3)·z1·b1 + (-2)·1 ».
        Les indices sont affichés à partir de 1, comme en mathématiques.
        """
        noms = {'z': 'z', 'zb': 'z̄', 'b': 'b', 'bp': 'b⁺'}

        def ecrire(l, i):
            if l == 'm':
                k = len(i) // 2
                return "·".join([f"z{j+1}^{i[j]}" for j in range(k) if i[j]]
                                + [f"z̄{j+1}^{i[k+j]}" for j in range(k) if i[k+j]]) or "1"
            return f"{noms[l]}{i+1}"

        morceaux = []
        for mot, c in self.termes.items():
            lettres = "·".join(ecrire(l, i) for (l, i) in mot) or "1"
            morceaux.append(f"({c})·{lettres}")
        return " + ".join(morceaux) or "0"


# Les quatre lettres, prêtes à l'emploi : z(0) est z_1, bp(1) est b_2^+, etc.
# (Chaque fonction tient sur une ligne : « def f(i): return … » est autorisé.)
# Le mot (('z', i),) est un tuple contenant UNE lettre : la virgule finale est obligatoire.
def z(i):  return Operateur({(('z', i),): 1})
def zb(i): return Operateur({(('zb', i),): 1})
def b(i):  return Operateur({(('b', i),): 1})
def bp(i): return Operateur({(('bp', i),): 1})
def monome(e): return Operateur({(('m', tuple(e)),): 1})   # z^a z̄^b, e = (a..., b...)


# Table « lettre → fonction de noyau.py qui réalise son action sur une forme normale ».
# Les valeurs du dictionnaire sont des FONCTIONS (sans parenthèses : on ne les appelle
# pas ici) ; _ACTIONS['z'](M, K, i) est donc nx.multiplier_z(M, K, i).
_ACTIONS = {'z': nx.multiplier_z, 'zb': nx.multiplier_zb,
            'b': nx.appliquer_b, 'bp': nx.appliquer_bplus, 'm': nx.multiplier_monome}


def appliquer(M, O, K):
    """
    Applique l'opérateur O au noyau K (forme normale) : pour chaque terme,
    on applique les lettres de DROITE à GAUCHE, puis on multiplie par le coefficient.
    Renvoie la forme normale {α: G_α} du résultat ; K n'est pas modifié.
    Pour une lettre (l, i), l est le type ('z', 'zb', 'b', 'bp', 'm') et i l'indice
    (ou le tuple d'exposants e pour 'm').
    """
    res = {}
    for mot, c in O.termes.items():
        R = K
        for (l, i) in reversed(mot):           # dernière lettre du mot = première appliquée
            R = _ACTIONS[l](M, R, i)
            if not R:                   # noyau nul : inutile de continuer
                break
        # res += c·R, composante par composante, EN PLACE (nx._ajouter modifie res) : écrire
        # res = additionner(res, multiplier_coef(R, c)) recopierait tout res à chaque terme.
        for al, G in R.items():
            nx._ajouter(M, res, al, G * c)
    return res
