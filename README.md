# Projet de Classification MNIST avec Deep Learning

Ce projet implémente un réseau de neurones pour la classification des chiffres manuscrits du dataset MNIST en utilisant TensorFlow et Keras.

## Description du Projet

Le projet consiste en un modèle de deep learning qui permet de reconnaître des chiffres manuscrits (0-9) à partir d'images en niveaux de gris de 28x28 pixels.

## Structure du Modèle

Le modèle est un réseau neuronal fully-connected composé de :
- Une couche d'entrée Dense de 512 neurones avec activation ReLU
- Une couche Dropout avec un taux de 0.2 pour prévenir le surapprentissage
- Une couche de sortie Dense de 10 neurones avec activation softmax

## Configuration du Projet

### Prérequis
- Python 3.x
- TensorFlow
- Keras
- NumPy

### Installation des Dépendances

```bash
pip install -r requirements.txt
```

## Utilisation

Pour entraîner le modèle, exécutez :

```bash
python train_model.py
```

Le script va :
1. Charger le dataset MNIST
2. Prétraiter les données (normalisation et reshape)
3. Entraîner le modèle pendant 5 époques
4. Évaluer les performances sur le jeu de test
5. Sauvegarder le modèle entraîné dans `mnist_model.h5`

## Caractéristiques du Modèle

- Optimizer : Adam
- Fonction de perte : Sparse Categorical Crossentropy
- Métrique : Accuracy
- Batch size : 128
- Validation split : 10%

## Structure des Fichiers

- `train_model.py` : Script principal pour l'entraînement du modèle
- `mnist_model.h5` : Modèle entraîné sauvegardé
- `requirements.txt` : Liste des dépendances Python

## Auteur

- Hendrixpenka
