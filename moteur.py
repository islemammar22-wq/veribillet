"""Même préparation, même modèle et mêmes réglages que le notebook (sujet 9, N = 1)."""
import os
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from outils_mini_projet import charger_donnees, personnaliser, matrice_couts, decider, bilan, degrader

N = 1
VRAI, FAUX = 0, 1
C = matrice_couts(2, FAUX, 20, 2)


def preparation():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])


class Assistant:
    def __init__(self):
        ici = os.path.dirname(os.path.abspath(__file__))
        X, y, _ = charger_donnees("billets", dossier=os.path.join(ici, "data"))
        self.X, self.y, _ = personnaliser(X, y, seed=N)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, stratify=self.y, random_state=N)
        self.prep = preparation().fit(self.X_train)
        self.Z_train = self.prep.transform(self.X_train)
        self.knn = KNeighborsClassifier(5).fit(self.Z_train, self.y_train)
        self.arbre = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=N).fit(
            self.Z_train, self.y_train)
        self.prep_profils = preparation().fit(self.X)
        Z = self.prep_profils.transform(self.X)
        self.pca = PCA(n_components=2).fit(Z)
        self.km = KMeans(n_clusters=3, n_init=10, random_state=N).fit(self.pca.transform(Z))
        self.vrais = self.Z_train[self.y_train.to_numpy() == VRAI]

    def decisions(self, Z):
        return decider(self.knn.predict_proba(Z), C, 1)

    def analyser(self, ligne):
        z = self.prep.transform(ligne)
        return dict(
            z=z[0],
            proba=self.knn.predict_proba(z)[0],
            decision=int(self.decisions(z)[0]),
            profil=int(self.km.predict(self.pca.transform(self.prep_profils.transform(ligne)))[0]),
            avis_arbre=int(self.arbre.predict(z)[0]),
            regles=self.regles(z))

    def regles(self, z):
        """Conditions de l'arbre, dans les unités d'origine."""
        t, sc = self.arbre.tree_, self.prep.named_steps["sc"]
        sortie = []
        for n in self.arbre.decision_path(z).indices:
            if t.children_left[n] == t.children_right[n]:
                continue
            f = t.feature[n]
            seuil = sc.mean_[f] + sc.scale_[f] * t.threshold[n]
            signe = "≤" if z[0, f] <= t.threshold[n] else ">"
            sortie.append(f"{self.X.columns[f]} {signe} {seuil:.2f}")
        return sortie

    def attaquer(self, z):
        """Plus petite retouche trouvée (vers un vrai billet connu) qui fait accepter le billet."""
        t = np.linspace(0, 1, 101)[:, None, None]
        essais = (z + t * (self.vrais - z)[None]).reshape(-1, z.size)
        dist = np.linalg.norm(essais - z, axis=1)
        ok = np.flatnonzero(self.decisions(essais) == VRAI)
        i = ok[np.argmin(dist[ok])]
        return essais[i], float(dist[i])

    def origine(self, z):
        return self.prep.named_steps["sc"].inverse_transform(z[None])[0]

    def bilan_test(self):
        yt, Z = self.y_test, self.prep.transform(self.X_test)
        maj = self.y_train.value_counts().idxmax()
        cas = {"Tout accepter": np.full(len(yt), maj), "Tout à la main": np.full(len(yt), -1),
               "Assistant sans opérateur": decider(self.knn.predict_proba(Z), C, 1e9),
               "Assistant avec opérateur": self.decisions(Z)}
        return {k: bilan(yt, d, C, 1) for k, d in cas.items()}

    def derive(self):
        return {i: bilan(self.y_test, self.decisions(self.prep.transform(degrader(self.X_test, i, N))), C, 1)
                for i in [0, 0.1, 0.3, 0.6]}
