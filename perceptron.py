import random
import matplotlib.pyplot as plt
import numpy as np
import copy

motif_A = [[0, 0, 1, 0, 0],
           [0, 1, 0, 1, 0],
           [0, 1, 1, 1, 0],
           [0, 1, 0, 1, 0],
           [0, 1, 0, 1, 0]]

motif_C = [[0, 0, 1, 1, 0],
           [0, 1, 0, 0, 0],
           [0, 1, 0, 0, 0],
           [0, 1, 0, 0, 0],
           [0, 0, 1, 1, 0]]

motifs = [motif_A, motif_C]

def afficher_motifs(motifs, titres=None, figsize=None):
    """
    Affiche un motif ou plusieurs motifs côte à côte, avec un quadrillage
    selon les pixels.

    :param motifs: liste de motifs
    :param titres: liste de titres, un par motif
    :param figsize: taille de la figure
    :return: None
    """
    n = len(motifs)
    if titres is None:
        titres = [f"Motif {i+1}" for i in range(n)]
    if figsize is None:
        figsize = (2 * n, 2.5)

    fig, axes = plt.subplots(1, n, figsize=figsize)
    axes = np.atleast_1d(axes)  # gère le cas n = 1

    for ax, motif, titre in zip(axes, motifs, titres):
        ax.imshow(motif, cmap='gray_r', interpolation='nearest')
        ax.set_title(titre)

        # lignes de séparation sur les bords des pixels
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
        ax.grid(which='minor', color='gray', linewidth=1)

        ax.tick_params(which='both', length=0, labelbottom=False, labelleft=False)

    plt.show()

#afficher_motifs(motifs, ["Motif A", "Motif C"])

def afficher_poids(poids, titre="Poids"):
    """
    Affiche les poids des neurones (A et C) sous forme de heatmap 5x5
    côte à côte, avec la valeur de chaque poids écrite dans sa case.

    :param poids: tableau de forme (2, 5, 5) : poids[0] pour le neurone A,
                  poids[1] pour le neurone C
    :param titre: titre général de la figure (str, par défaut "Poids")
    :return: None
    """
    fig, axes = plt.subplots(1, 2, figsize=(8, 5))
    vmax = max(abs(np.array(poids)).max(), 1e-9)

    for k, ax in enumerate(axes):
        im = ax.imshow(poids[k], cmap='viridis', vmin=-vmax, vmax=vmax, interpolation='nearest')
        ax.set_title(f"Neurone {k} ({'A' if k == 0 else 'C'})")
        ax.set_xticks([])
        ax.set_yticks([])
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{poids[k][i][j]:.2f}",
                        ha='center', va='center', fontsize=9)

    fig.suptitle(titre)
    fig.colorbar(im, ax=axes, shrink=0.8)
    plt.show()

#afficher_poids(poids, "Poids initiaux")

def propagation(motif, poids, theta=1):
    """
    Calcule la sortie du Perceptron pour le motif donné.
    Pour chaque neurone k, on calcule la somme pondérée des pixels du motif,
    on soustrait le seuil theta, puis on applique la fonction de Heaviside :
        - 1, si somme pondérée - theta > 0
        - 0, sinon

    :param motif: tableau 2D de taille 5x5 (pixel noir = 1, pixel blanc = 0)
    :param poids: tableau de forme (2, 5, 5) ; poids[k] contient les poids du neurone k
    :param theta: seuil d'activation, commun aux deux neurones (par défaut : 1)
    :return: liste de deux valeurs [s0, s1], chacune valant 0 ou 1 ([0, 0], [1, 0], [0, 1] ou [1, 1])
    """
    output = [0, 0]
    for k in range(2):
        for i in range(5):
            for j in range(5):
                output[k] += poids[k][i][j] * motif[i][j]
        output[k] -= theta
        output[k] = 1 if output[k] > 0 else 0
    return output

def apprentissage(motif, poids, y_cible, mu_lr):
    """
    Effectue une étape d'apprentissage du Perceptron.
    La sortie du réseau est d'abord calculée avec propagation,
    puis, pour chaque neurone k, les poids sont corrigés selon l'erreur commise.
    Seuls les poids des pixels actifs (motif[i][j] = 1) sont modifiés, et seulement
    si le neurone s'est trompé (erreur non nulle).

    :param motif: tableau 2D de taille 5x5 (pixel noir = 1, pixel blanc = 0)
    :param poids: tableau de forme (2, 5, 5) ; poids[k] contient les poids du neurone k
    :param y_cible: sortie attendue, liste de deux valeurs [c0, c1] valant 0 ou 1
    :param mu_lr: taux d'apprentissage
    :return: la sortie y calculée avant la mise à jour des poids (liste [s0, s1])
    """
    y = propagation(motif, poids, theta=1)
    for k in range(2):
        erreur = y_cible[k] - y[k]
        for i in range(5):
            for j in range(5):
                poids[k][i][j] += mu_lr * erreur * motif[i][j]
    return y

def calcul_erreur(target, output):
    """
    Calcule l'erreur entre la sortie attendue et la sortie obtenue, comme la somme
    des écarts absolus sur les deux neurones de sortie :
        erreur = |target[0] - output[0]| + |target[1] - output[1]|
    Comme les sorties valent 0 ou 1, cela revient à compter le nombre de neurones
    qui se sont trompés.

    :param target: sortie attendue [1, 0] ou [0, 1]
    :param output:  sortie obtenue
    :return: l'erreur, un entier entre 0 (aucune erreur) et 2 (les deux neurones se trompent)
    """
    loss = 0
    for i in range(2):
        loss += abs(target[i] - output[i])
    return loss

# Transformer le training loop en une fonction
# 1. Alterné
# 2. A Puis C

def entrainement_alterne(motifs, poids, learning_rate=0.01, nb_epoques_max=100):
    """
    Entraîne le réseau jusqu'à erreur nulle sur A et C. Les motifs sont présentés
    de façon alternée à chaque époque. L'erreur est calculée pour chaque motif
    et enregistrée dans une liste pour affichage sur un graphe.

    :param motifs: liste de motifs (motifs[0] : lettre A, motifs[1] : lettre C)
    :param poids: tableau de forme (2, 5, 5) ; poids[k] contient les poids du neurone k
    :param learning_rate: taux d'apprentissage (0.01 par défaut)
    :param nb_epoques_max: nombre maximal d'époques ; s'il est atteint, l'entraînement est considéré comme n'ayant pas convergé
    :return: None
    """
    erreurs_A, erreurs_C = [], []
    epoque = 0
    err_A, err_C = 1, 1

    while (err_A != 0 or err_C != 0) and epoque < nb_epoques_max:
        yA = apprentissage(motifs[0], poids, [1, 0], learning_rate)
        yC = apprentissage(motifs[1], poids, [0, 1], learning_rate)

        err_A = calcul_erreur([1, 0], yA)
        err_C = calcul_erreur([0, 1], yC)

        erreurs_A.append(err_A)
        erreurs_C.append(err_C)

        epoque += 1

    if err_A == 0 and err_C == 0:
        print(f"Convergence après {epoque} époques")
    else:
        print("Pas de convergence dans la limite fixée")

    plt.plot(erreurs_A, label="Motif A")
    plt.plot(erreurs_C, label="Motif C")
    plt.xticks(range(epoque))
    plt.xlabel("Époque")
    plt.ylabel("Erreur")
    plt.legend()
    plt.show()


def entrainement_sequentiel(motifs, poids, learning_rate=0.01, nb_epoques_max=100):
    """
    Entraîne le réseau en deux phases successives : présentation de A jusqu'à
    erreur nulle, puis présentation de C jusqu'à erreur nulle. Chaque phase
    s'arrête aussi si `nb_epoques_max` présentations sont atteintes.
    
    :param motifs: liste de motifs
    :param poids: tableau de forme (2, 5, 5) ; poids[k] contient les poids du neurone k
    :param learning_rate: taux d'apprentissage (0.01 par défaut)
    :param nb_epoques_max: nombre maximal d'époques par phase
    :return: None
    """
    erreurs_A, erreurs_C = [], []

    # Phase 1 : apprentissage de A
    err_A = 1
    while err_A != 0 and len(erreurs_A) < nb_epoques_max:
        yA = apprentissage(motifs[0], poids, [1, 0], learning_rate)
        err_A = calcul_erreur([1, 0], yA)
        erreurs_A.append(err_A)

    # Phase 2 : apprentissage de C
    err_C = 1
    while err_C != 0 and len(erreurs_C) < nb_epoques_max:
        yC = apprentissage(motifs[1], poids, [0, 1], learning_rate)
        err_C = calcul_erreur([0, 1], yC)
        erreurs_C.append(err_C)

    print(f"A : {'convergence' if err_A == 0 else 'pas de convergence'} après {len(erreurs_A)} présentations")
    print(f"C : {'convergence' if err_C == 0 else 'pas de convergence'} après {len(erreurs_C)} présentations")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].plot(erreurs_A)
    axes[0].set_title("Phase 1 : motif A")
    axes[1].plot(erreurs_C)
    axes[1].set_title("Phase 2 : motif C")
    for ax in axes:
        ax.set_xlabel("Époque")
        ax.set_ylabel("Erreur")
    plt.tight_layout()
    plt.show()

#entrainer(learning_rate=0.01)
#afficher_poids(poids, "Poids après apprentissage")

def motif_bruite(p, motif, n=1):
    """
    Retourne une liste de n copies bruitées du motif.
    Chaque pixel à 1 passe à 0 avec une probabilité p ; les pixels à 0 restent
    inchangés. Le motif d'entrée n'est pas modifié.

    :param p: probabilité qu'un pixel à 1 soit mis à 0
    :param motif: le motif donné (grille 5x5)
    :param n: le nombre de motifs bruités à générer (1 par défaut)
    :return: une liste de n motifs, chacun avec un bruit différent
    """
    motifs_bruites = []
    for _ in range(n):
        m = copy.deepcopy(motif)
        for i in range(5):
            for j in range(5):
                if m[i][j] == 1 and random.uniform(0, 1) <= p:
                    m[i][j] = 0
        motifs_bruites.append(m)
    return motifs_bruites


def test_generalisation(poids ,motif, p, n, graine=67):
    """
    Bruite n fois le motif avec une probabilité p et passe chaque version
    dans le réseau.
    Affiche la sortie binaire du réseau sur chaque motif bruité.

    :param poids: tableau de forme (2, 5, 5) ; poids[k] contient les poids du neurone k
    :param motif: le motif de départ à bruiter
    :param p: probabilité qu'un pixel à 1 soit mis à 0
    :param n: le nombre de motifs bruités à tester
    :param graine: graine du générateur aléatoire pour reproduire les tests (par défaut 67)
    :return: None
    """
    if graine is not None:
        random.seed(graine)
    motifs_bruites = motif_bruite(p, motif, n)
    afficher_motifs(motifs_bruites, [f"Essai {k+1}" for k in range(n)])
    for m in motifs_bruites:
        print(propagation(m, poids))

#test_generalisation(motif_A, 0.2, 5)
