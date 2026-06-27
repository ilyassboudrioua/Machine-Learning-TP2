import pandas as pd
import matplotlib.pyplot as plt

# Exercice 1 : Charger le dataset Titanic

df = pd.read_csv("titanic.csv")

# Question 1.a : Afficher les 5 premières lignes
print("Question 1.a :")
print(df.head())

# Question 1.b : Afficher les dimensions
print("Question 1.b :")
print(df.shape)

# Question 1.c : Afficher les colonnes
print("Question 1.c :")
print(df.columns)

# Question 1.d : Afficher les types des colonnes
print("Question 1.d :")
print(df.dtypes)


# Exercice 2 : Comprendre le DataFrame

# Question 2.a : Variable cible
print("Question 2.a :")
print("La variable cible est : Survived")

# Question 2.b : Colonnes numériques
print("Question 2.b :")
print(df.select_dtypes(include=["int64", "float64"]).columns)

# Question 2.c : Colonnes catégorielles
print("Question 2.c :")
print(df.select_dtypes(include=["object"]).columns)


# Exercice 3 : Sélection et filtrage

# Question 3.a : Les femmes
print("Question 3.a :")
print(df[df["Sex"] == "female"])

# Question 3.b : Les survivants
print("Question 3.b :")
print(df[df["Survived"] == 1])

# Question 3.c : Les passagers de première classe
print("Question 3.c :")
print(df[df["Pclass"] == 1])

# Question 3.d : Les enfants de moins de 16 ans
print("Question 3.d :")
print(df[df["Age"] < 16])


# Exercice 4 : Statistiques descriptives

# Question 4.a : Âge moyen
print("Question 4.a :")
print(df["Age"].mean())

# Question 4.b : Tarif moyen
print("Question 4.b :")
print(df["Fare"].mean())

# Question 4.c : Nombre de survivants
print("Question 4.c :")
print(df["Survived"].sum())

# Question 4.d : Nombre de non-survivants
print("Question 4.d :")
print((df["Survived"] == 0).sum())


# Exercice 5 : GroupBy

# Question 5.a : Taux de survie par sexe
print("Question 5.a :")
print(df.groupby("Sex")["Survived"].mean())

# Question 5.b : Taux de survie par classe
print("Question 5.b :")
print(df.groupby("Pclass")["Survived"].mean())

# Question 5.c : Âge moyen par sexe
print("Question 5.c :")
print(df.groupby("Sex")["Age"].mean())

# Question 5.d : Tarif moyen par classe
print("Question 5.d :")
print(df.groupby("Pclass")["Fare"].mean())


# Exercice 6 : Création de nouvelles colonnes

# Question 6.a : Créer FamilySize
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

print("Question 6.a :")
print(df[["SibSp", "Parch", "FamilySize"]].head())

# Question 6.b : Créer Child
df["Child"] = df["Age"] < 16

print("Question 6.b :")
print(df[["Age", "Child"]].head())

# Question 6.c : Comparer le taux de survie
print("Question 6.c :")
print(df.groupby("Child")["Survived"].mean())


# Exercice 7 : Visualisation

# Question 7.a : Histogramme des âges
df["Age"].plot(kind="hist", title="Distribution des âges")
plt.show()

# Question 7.b : Taux de survie par sexe
df.groupby("Sex")["Survived"].mean().plot(
    kind="bar",
    title="Taux de survie par sexe"
)
plt.show()

# Question 7.c : Taux de survie par classe
df.groupby("Pclass")["Survived"].mean().plot(
    kind="bar",
    title="Taux de survie par classe"
)
plt.show()


# Exercice 8 : Déterminer le profil du passager ayant le plus de chances de survivre

# Question 8.a : Homme ou femme ?
print("Question 8.a :")
print(df.groupby("Sex")["Survived"].mean())

# Question 8.b : Classe
print("Question 8.b :")
print(df.groupby("Pclass")["Survived"].mean())

# Question 8.c : Enfant ou adulte ?
print("Question 8.c :")
print(df.groupby("Child")["Survived"].mean())

# Question 8.d : Voyage seul ou avec famille ?
df["Alone"] = df["FamilySize"] == 1

print("Question 8.d :")
print(df.groupby("Alone")["Survived"].mean())

# Question 8.e : Tarif faible ou élevé ?
df["FareGroup"] = pd.qcut(df["Fare"], 4)

print("Question 8.e :")
print(df.groupby("FareGroup")["Survived"].mean())