"""
outils_mini_projet.py  --  Module d'aide pour le mini-projet de Machine Learning (L3CS)

Utilisation :
    from outils_mini_projet import *
    cfg = attribution(SUJET, N)       # SUJET = numéro du sujet choisi (1 à 12), N = votre numéro de liste
    X, y, meta = charger_donnees(cfg["dataset_cle"], dossier="data")
    X, y, info = personnaliser(X, y, seed=N)
    # puis : matrice_couts, decider, bilan, tirer_cas, degrader, expliquer_cas

Vérification de l'installation :  python outils_mini_projet.py --verifier
"""
import sys
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. CATALOGUE  (12 domaines)
# ----------------------------------------------------------------------------
DATASETS = [
    dict(cle="cancer", domaine="Santé - dépistage du cancer du sein", source="sklearn", loader="load_breast_cancer"),
    dict(cle="vin_cultivar", domaine="Agro-chimie - cépage d'origine d'un vin", source="sklearn", loader="load_wine"),
    dict(cle="chiffres", domaine="Vision - chiffres manuscrits (8x8 pixels)", source="sklearn", loader="load_digits"),
    dict(cle="credit_hmeq", domaine="Banque - défaut sur prêt immobilier", source="csv",
         fichier="Bank_of_America_data.csv"),
    dict(cle="airbnb", domaine="Tourisme - logements Airbnb : gamme haute ou basse", source="csv",
         fichier="residence.csv"),
    dict(cle="vin_qualite", domaine="Agroalimentaire - qualité d'un lot de vin", source="csv",
         fichier="orange_juice_quality.csv"),
    dict(cle="pima", domaine="Santé - dépistage du diabète", source="csv", fichier="diabete_pima.csv",
         cible="diabete", valeurs=[0, 1], classes=["non diabétique", "diabétique"],
         zeros_manquants=["glucose", "pression", "epaisseur_peau", "insuline", "imc"]),
    dict(cle="credit_allemand", domaine="Finance - risque de crédit à un particulier", source="csv",
         fichier="credit_allemand.csv", cible="credit_risk", valeurs=[1, 0],
         classes=["bon payeur", "mauvais payeur"]),
    dict(cle="billets", domaine="Sécurité - billets authentiques ou faux", source="csv",
         fichier="billets_banque.csv", cible="faux", valeurs=[0, 1], classes=["authentique", "faux"]),
    dict(cle="sonar", domaine="Défense - mine ou roche d'après un écho sonar", source="csv",
         fichier="sonar.csv", cible="type", valeurs=["R", "M"], classes=["roche", "mine"]),
    dict(cle="survie_cancer", domaine="Oncologie - survie à 5 ans après une opération", source="csv",
         fichier="survie_cancer.csv", cible="survie", valeurs=[1, 2], classes=["survit", "décède"]),
    dict(cle="ionosphere", domaine="Radar - retour ionosphérique exploitable ou non", source="csv",
         fichier="ionosphere.csv", cible="retour", valeurs=["g", "b"], classes=["bon", "mauvais"]),
]


def attribution(sujet, N):
    """sujet : numéro du sujet choisi (1 à 12). N : votre numéro dans la liste de classe.
    N sert de graine : deux étudiants qui ont choisi le même sujet n'auront pas les mêmes données."""
    sujet, N = int(sujet), int(N)
    if not 1 <= sujet <= len(DATASETS):
        raise ValueError(f"le sujet doit être compris entre 1 et {len(DATASETS)}")
    if N < 1:
        raise ValueError("N doit être >= 1")
    d = DATASETS[sujet - 1]
    return dict(sujet=sujet, N=N, seed=N, dataset_cle=d["cle"], domaine=d["domaine"])


# ----------------------------------------------------------------------------
# 2. CHARGEMENT  -> X (DataFrame, brut), y (Series d'entiers), meta
# ----------------------------------------------------------------------------
def _fiche(cle):
    for d in DATASETS:
        if d["cle"] == cle:
            return d
    raise KeyError(f"dataset inconnu : {cle}")


def charger_donnees(cle, dossier="."):
    """Retourne X (DataFrame non prétraité), y (Series d'entiers 0..K-1), meta (dict).
    Les colonnes catégorielles et les valeurs manquantes NATIVES sont conservées :
    c'est à vous de les traiter."""
    import os
    f = _fiche(cle)
    if f["source"] == "sklearn":
        from sklearn import datasets
        b = getattr(datasets, f["loader"])()
        X = pd.DataFrame(b.data, columns=[str(c) for c in b.feature_names])
        y = pd.Series(b.target, name="cible")
        classes = [str(c) for c in b.target_names]

    elif f["source"] == "csv":
        chemin = os.path.join(dossier, f["fichier"])
        if not os.path.exists(chemin):
            chemin = os.path.join(dossier, "data", f["fichier"])
        df = pd.read_csv(chemin)
        if cle == "credit_hmeq":
            y = df["BAD"].astype(int)
            X = df.drop(columns=["BAD"])
            classes = ["rembourse", "defaut"]
        elif cle == "airbnb":
            df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
            # le fichier contient quelques lignes décalées (virgules dans 'name') : on les écarte
            bons = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
            df = df[df["neighbourhood_group"].isin(bons)].copy()
            for c in ["latitude", "longitude", "price", "minimum_nights", "number_of_reviews",
                      "reviews_per_month", "calculated_host_listings_count", "availability_365"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df.dropna(subset=["price"])
            df = df[df["price"] > 0]
            # sous-échantillon pour que le SVM reste rapide (reproductible, identique pour tous)
            df = df.sample(n=4000, random_state=0).reset_index(drop=True)
            y = (df["price"] > df["price"].median()).astype(int)
            X = df[["latitude", "longitude", "minimum_nights", "number_of_reviews",
                    "reviews_per_month", "calculated_host_listings_count",
                    "availability_365", "neighbourhood_group", "room_type"]].copy()
            classes = ["pas cher", "cher"]
        elif cle == "vin_qualite":
            y = (df["quality"] >= 6).astype(int)
            X = df.drop(columns=["quality"])
            classes = ["moyen (<6)", "bon (>=6)"]
        else:
            for c in f.get("zeros_manquants", []):       # un 0 est impossible ici : valeur manquante
                df[c] = df[c].replace(0, np.nan)
            y = df[f["cible"]].map({v: i for i, v in enumerate(f["valeurs"])}).astype(int)
            X = df.drop(columns=[f["cible"]])
            classes = list(f["classes"])
        y = pd.Series(y.values, name="cible")
        X = X.reset_index(drop=True)

    else:
        raise ValueError(f["source"])

    X = X.reset_index(drop=True)
    meta = dict(cle=cle, domaine=f["domaine"], classes=classes,
                n_lignes=len(X), n_colonnes=X.shape[1])
    return X, y, meta


# ----------------------------------------------------------------------------
# 3. PERSONNALISATION  (reproductible : même seed -> mêmes données)
# ----------------------------------------------------------------------------
def personnaliser(X, y, seed, part_lignes=0.8, part_nan=0.08):
    """Rend le jeu de données propre à chaque étudiant (même seed -> mêmes données) :
      1) garde 80 % des lignes, tirées au hasard en conservant les proportions des classes ;
      2) si le jeu a au moins 8 colonnes, retire 20 % des colonnes (tirées au hasard) ;
      3) supprime 8 % des valeurs dans 2 colonnes numériques (valeurs manquantes à traiter).
    Retourne X2, y2, info (ce qui a été fait)."""
    rng = np.random.default_rng(int(seed))
    X = X.reset_index(drop=True).copy()
    y = y.reset_index(drop=True).copy()
    info = dict(seed=int(seed))

    # 1) sous-échantillon stratifié
    garde = []
    for c in np.sort(y.unique()):
        idx = y.index[y == c].to_numpy()
        k = max(2, int(round(part_lignes * len(idx))))
        garde.extend(rng.choice(idx, size=min(k, len(idx)), replace=False))
    garde = np.sort(np.array(garde))
    X = X.loc[garde].reset_index(drop=True)
    y = y.loc[garde].reset_index(drop=True)
    info["lignes_gardees"] = int(len(X))

    # 2) colonnes retirées
    if X.shape[1] >= 8:
        n_ret = max(1, int(round(0.2 * X.shape[1])))
        ret = list(rng.choice(X.columns.to_numpy(), size=n_ret, replace=False))
        X = X.drop(columns=ret)
        info["colonnes_retirees"] = [str(c) for c in ret]
    else:
        info["colonnes_retirees"] = []

    # 3) valeurs manquantes injectées
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cols = list(rng.choice(num, size=min(2, len(num)), replace=False))
    for c in cols:
        X[c] = X[c].astype(float)
        ok = X.index[X[c].notna()].to_numpy()
        k = int(round(part_nan * len(ok)))
        X.loc[rng.choice(ok, size=k, replace=False), c] = np.nan
    info["colonnes_avec_nan_injectes"] = [str(c) for c in cols]
    return X, y, info


# ----------------------------------------------------------------------------
# 3 bis. OUTILS DE DÉCISION  (coûts d'erreur, humain dans la boucle, cas, dérive, explication)
# ----------------------------------------------------------------------------
def matrice_couts(K, classe_grave=None, cout_grave=10.0, cout_normal=2.0):
    """Matrice de coûts C (K x K) : C[vraie classe, classe prédite]. Diagonale = 0.
    - Si classe_grave est None : toute erreur coûte cout_normal.
    - Sinon : rater la classe grave (vraie classe = classe_grave, prédite autre) coûte cout_grave,
      toute autre erreur coûte cout_normal.
    Les coûts sont exprimés en unités = coût d'une revue humaine (1 unité)."""
    C = np.full((K, K), float(cout_normal))
    np.fill_diagonal(C, 0.0)
    if classe_grave is not None:
        C[int(classe_grave), :] = float(cout_grave)
        C[int(classe_grave), int(classe_grave)] = 0.0
    return C


def decider(proba, C, cout_revue=1.0):
    """Décision à coût minimal. proba : tableau (n, K) de probabilités.
    Pour chaque dossier : coût attendu si l'on décide la classe j = somme_k proba[k] * C[k, j].
    On retient la classe de coût attendu minimal ; si ce coût dépasse cout_revue, on passe la main
    à un humain. Retourne un tableau d'entiers : la classe décidée, ou -1 = « à revoir par un humain »."""
    proba = np.asarray(proba, dtype=float)
    cout_attendu = proba @ np.asarray(C, dtype=float)          # (n, K)
    meilleure = cout_attendu.argmin(axis=1)
    cout_min = cout_attendu.min(axis=1)
    return np.where(cout_min <= cout_revue, meilleure, -1)


def bilan(y_true, decisions, C, cout_revue=1.0):
    """Bilan d'un jeu de décisions (-1 = revue humaine, supposée toujours juste).
    Retourne un dict : cout_total, cout_moyen, nb_dossiers, nb_revus, part_revus,
    nb_erreurs_auto (erreurs commises sans humain), taux_erreur_auto."""
    y_true = np.asarray(y_true, dtype=int)
    d = np.asarray(decisions, dtype=int)
    revu = d == -1
    cout = np.where(revu, cout_revue, np.asarray(C)[y_true, np.where(revu, 0, d)])
    auto = ~revu
    err = (d != y_true) & auto
    return dict(cout_total=float(cout.sum()), cout_moyen=float(cout.mean()), nb_dossiers=int(len(y_true)),
                nb_revus=int(revu.sum()), part_revus=float(revu.mean()),
                nb_erreurs_auto=int(err.sum()),
                taux_erreur_auto=float(err.sum() / max(1, auto.sum())))


def tirer_cas(X_test, seed, n=3):
    """Tire n dossiers du jeu de test, propres à votre graine (mêmes dossiers à chaque exécution).
    Retourne la liste des POSITIONS (0 .. len(X_test)-1) : utilisez X_test.iloc[pos]."""
    rng = np.random.default_rng(int(seed) + 12345)
    return sorted(int(i) for i in rng.choice(len(X_test), size=n, replace=False))


def degrader(X, intensite, seed):
    """Simule des données de terrain moins propres (capteur déréglé, population différente, saisie
    bruitée) : ajoute à chaque colonne numérique un bruit gaussien d'écart-type
    intensite x (écart-type de la colonne). intensite = 0.2 -> bruit de 20 %."""
    rng = np.random.default_rng(int(seed) + 777)
    X = X.copy()
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            sd = float(np.nanstd(X[c].astype(float)))
            X[c] = X[c].astype(float) + rng.normal(0, intensite * sd, size=len(X))
    return X


def expliquer_cas(pipe_arbre, x_ligne):
    """Explication d'un dossier par un arbre de décision.
    pipe_arbre : Pipeline([("prep", ...), ("modele", DecisionTreeClassifier)]) déjà entraîné.
    x_ligne : une ligne de X (DataFrame d'une ligne, ex. X_test.iloc[[3]]).
    Retourne la liste des conditions traversées, ex. ['num__DEBTINC <= 0.31 (oui)', ...]."""
    prep = pipe_arbre.named_steps["prep"]
    arbre = pipe_arbre.named_steps["modele"]
    z = prep.transform(x_ligne)
    z = z.toarray() if hasattr(z, "toarray") else np.asarray(z)
    noms = prep.get_feature_names_out()
    t = arbre.tree_
    regles = []
    for n in arbre.decision_path(z).indices:
        if t.children_left[n] == t.children_right[n]:      # feuille
            continue
        f, seuil = t.feature[n], t.threshold[n]
        oui = z[0, f] <= seuil
        regles.append(f"{noms[f]} {'<=' if oui else '>'} {seuil:.2f}")
    return regles


# ----------------------------------------------------------------------------
# 4. VÉRIFICATION
# ----------------------------------------------------------------------------
def verifier_datasets(dossier="."):
    ok = 0
    for d in DATASETS:
        try:
            X, y, m = charger_donnees(d["cle"], dossier)
            print(f"OK   {d['cle']:<16} {X.shape}  classes={m['classes']}  effectifs={y.value_counts().sort_index().tolist()}")
            ok += 1
        except Exception as e:
            print(f"ECHEC {d['cle']:<15} {type(e).__name__}: {str(e)[:90]}")
    print(f"\n{ok}/{len(DATASETS)} datasets chargés")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--verifier":
        verifier_datasets(sys.argv[2] if len(sys.argv) > 2 else "data")
    else:
        print(__doc__)
