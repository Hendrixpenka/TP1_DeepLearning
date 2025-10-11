import mlflow
import mlflow.keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers  
import numpy as np
import matplotlib.pyplot as plt


#------------------------------------------
#parametres
#------------------------------------------
BATCH_SIZE = 128
EPOCHS = 5
DROPOUT_RATE = 0.2  
#------------------------------------------

#chargement du jeu de donees de MNIST
(x_train , y_train ) , ( x_test , y_test ) = keras.datasets.mnist.load_data ()
print(y_train[:10])
plt.imshow(x_train[0])
# print(x_train[:10])

#normalisation des donnees 
x_train = x_train.astype ("float32") / 255.0
x_test = x_test.astype ("float32") / 255.0

#Redimensionnement des images pour les reseaux fully - connected
x_train = x_train.reshape (60000 , 784)
x_test = x_test.reshape (10000 , 784)

#------------------------------------------
#lancement d'un run mlflow
#------------------------------------------
with mlflow.start_run():

    # Log des hyperparametres
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("dropout_rate", DROPOUT_RATE)

    # Construction du modele
    model = keras.Sequential ([
        keras.layers.Input(shape=(784,)),
        keras.layers.Dense (512 , activation = 'relu'),
        keras.layers.Dropout (DROPOUT_RATE),
        keras.layers.Dense (10 , activation = 'softmax')
    ])

    # Compilation du modele
    model.compile (
        optimizer = 'adam' ,
        loss = 'sparse_categorical_crossentropy',
        metrics =['accuracy']
    )

    # Entrainement du modele
    history = model.fit (
        x_train ,
        y_train ,
        epochs =EPOCHS ,
        batch_size =BATCH_SIZE ,
        validation_split =0.1
    )

    # valuation du modele
    test_loss , test_acc = model.evaluate ( x_test , y_test )
    print ( f"Precision sur les donnees de test : {test_acc:.4f}")
    
    mlflow.log_metric("test_accuracy", test_acc)
    mlflow.log_metric("test_loss", test_loss)

    # Sauvegarde complete du modele avec mlflow
    mlflow.keras.log_model(model, "mnist_model")
    print("Modele sauvegarde sous mnist_model avec mlflow")

    # Sauvegarde du modele au format HDF5
    model.save("mnist_model.h5")
    print("Modele sauvegarde sous mnist_model.h5")
    mlflow.log_artifact("mnist_model.h5")

    # Affichage des courbes d'entrainement
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.title('Loss over epochs')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.title('Accuracy over epochs')
    plt.legend()
    plt.show()  

    
