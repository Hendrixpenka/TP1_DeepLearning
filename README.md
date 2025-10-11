Parfait 🙌 Voici ton **README complet** déjà formaté, prêt à être copié-collé :

---

````markdown
# Projets Deep Learning - TPs MNIST Classification

Ce dépôt contient les travaux pratiques (TP1 et TP2) sur la classification d'images MNIST utilisant différentes approches de Deep Learning.

## 📌 Structure du Projet

Le projet est organisé en deux parties principales :

### TP1 - Classification MNIST basique avec Interface Web
- `train_model-TP1.py` : Script d'entraînement du modèle de base avec MLflow
- `app.py` : Serveur web Flask permettant de tester le modèle en direct

### TP2 - Exploration Avancée
- `train_model-exo1&2_TP2` : Implémentation des exercices 1 et 2
- `train_model_final-TP2` : Version finale du TP2 avec améliorations

## 📌 Description Détaillée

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

### TP1 - Classification de base et Interface Web

1. Entraînement du modèle :
```bash
python train_model-TP1.py
```

2. Lancement du serveur web pour tester le modèle :
```bash
python app.py
```
Accédez à l'interface via votre navigateur pour dessiner et classifier des chiffres en temps réel.

### TP2 - Exploration des Variantes

1. Pour exécuter les exercices 1 et 2 :
```bash
python train_model-exo1&2_TP2
```

2. Pour la version finale avec toutes les améliorations :
```bash
python train_model_final-TP2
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

## 📁 Structure des Fichiers et Détails

### TP1 - Classification de Base
- `train_model-TP1.py` : Implémente un modèle de base avec :
  * Architecture : Réseau dense (fully-connected)
  * Logging MLflow pour le suivi des performances
  * Sauvegarde du modèle aux formats .h5 et .keras
  
- `app.py` : Application web interactive
  * Interface utilisateur pour dessiner des chiffres
  * Classification en temps réel
  * Visualisation des prédictions

### TP2 - Améliorations et Expérimentations
- `train_model-exo1&2_TP2` : Exercices initiaux
  * Modifications de l'architecture
  * Tests de différents hyperparamètres
  * Comparaison des performances

- `train_model_final-TP2` : Version optimisée
  * Architecture améliorée
  * Meilleurs hyperparamètres
  * Techniques avancées d'optimisation

### Fichiers Générés
- `mnist_model.h5` : Modèle au format HDF5
- `mnist_model.keras` : Modèle au format Keras natif
- `mlruns/` : Logs et métriques MLflow
- `requirements.txt` : Dépendances du projet

## ✍️ Auteur

* Hendrixpenka

```

---

