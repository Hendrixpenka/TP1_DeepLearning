Parfait 🙌 Voici ton **README complet** déjà formaté, prêt à être copié-collé :

---

````markdown
# Projet de Classification MNIST avec Deep Learning

Ce projet implémente un réseau de neurones pour la classification des chiffres manuscrits du dataset MNIST en utilisant **TensorFlow/Keras** et **MLflow** pour le suivi des expériences.

## 📌 Description du Projet

Le projet consiste en un modèle de deep learning qui permet de reconnaître des chiffres manuscrits (0-9) à partir d'images en niveaux de gris de **28x28 pixels**.  
Chaque expérience est suivie et loggée avec **MLflow** (paramètres, métriques, artefacts).

## 🏗️ Structure du Modèle

Le modèle est un réseau neuronal fully-connected composé de :

- Une **couche d’entrée** (`Input`) de dimension 784 (images 28x28 aplaties)
- Une **couche Dense** de 512 neurones avec activation **ReLU**
- Une **couche Dropout** avec un taux de `0.2` pour prévenir le surapprentissage
- Une **couche de sortie Dense** de 10 neurones avec activation **softmax**

## ⚙️ Prérequis

- Python 3.x
- TensorFlow
- Keras
- NumPy
- MLflow

## 📦 Installation des Dépendances

```bash
pip install -r requirements.txt
````

## 🚀 Utilisation

Pour entraîner le modèle et logger les résultats dans MLflow, exécutez :

```bash
python train_model.py
```

Le script va :

1. Charger le dataset **MNIST**
2. Prétraiter les données (normalisation et reshape en vecteurs de taille 784)
3. Construire et entraîner le modèle pendant **5 époques**
4. Évaluer les performances sur le jeu de test
5. Sauvegarder le modèle entraîné :

   * Dans **MLflow** (`mnist_model`)
   * En local sous deux formats :

     * `mnist_model.h5` (legacy HDF5)
     * `mnist_model.keras` (nouveau format recommandé)

## 📊 Lancer l’interface MLflow

Après exécution, un dossier `mlruns/` est créé contenant les runs.
Pour visualiser les résultats, lancez :

```bash
mlflow ui
```

Puis ouvrez [http://127.0.0.1:5000](http://127.0.0.1:5000) dans votre navigateur.
Vous pourrez explorer :

* Les **hyperparamètres** (`batch_size`, `epochs`, `dropout_rate`)
* Les **métriques** (`test_accuracy`, `test_loss`)
* Les **artefacts** (modèles sauvegardés)

## 📐 Caractéristiques du Modèle

* Optimizer : **Adam**
* Fonction de perte : **Sparse Categorical Crossentropy**
* Métrique : **Accuracy**
* Batch size : `128`
* Validation split : `10%`

## 📁 Structure des Fichiers

* `train_model.py` : Script principal pour l'entraînement et le logging MLflow
* `mnist_model.h5` : Modèle entraîné sauvegardé au format HDF5 (legacy)
* `mnist_model.keras` : Modèle entraîné au format Keras natif (recommandé)
* `requirements.txt` : Liste des dépendances Python
* `mlruns/` : Répertoire des expériences MLflow

## ✍️ Auteur

* Hendrixpenka

```

---

