import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageOps
import os
import matplotlib.pyplot as plt



#Prétraitement d'images externes
def preprocess_external_image(img_path):
    img = Image.open(img_path).convert('L')
    img = ImageOps.invert(img)
    img = img.resize((28, 28))
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array


#Construire et entraîner le modèle CNN robuste
def build_and_train_model():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1) / 255.0

    # Conversion en one-hot (optionnel pour compatibilité future)
    y_train_cat = y_train
    y_test_cat = y_test

    # Augmentation de données
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1
    )
    datagen.fit(x_train)

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])

    model.compile(optimizer=Adam(), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    print("Entraînement du modèle en cours...")
    model.fit(datagen.flow(x_train, y_train_cat, batch_size=64), epochs=10, validation_data=(x_test, y_test_cat))

    model.save("cnn_mnist_robuste.h5")
    print("Entraînement terminé et modèle sauvegardé sous 'cnn_mnist_robuste.h5'")
    return model


# Charger ou entraîner le modèle
if os.path.exists("cnn_mnist_robuste.h5"):
    model = load_model("cnn_mnist_robuste.h5")
    print("Modèle chargé depuis 'cnn_mnist_robuste.h5'")
else:
    model = build_and_train_model()


#Prédiction d'une image
def predict_image_file(img_path):
    img_array = preprocess_external_image(img_path)
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)

    # Afficher l'image avec la prédiction
    plt.imshow(img_array[0, :, :, 0], cmap='gray')
    plt.title(f"Prédit : {predicted_class}")
    plt.axis('off')
    plt.show()

    print(f"{os.path.basename(img_path)} : Chiffre prédit = {predicted_class}")


#Prédiction pour fichier ou dossier
def predict_path(path):
    if not os.path.exists(path):
        print("Le fichier ou dossier n'existe pas :", path)
        return

    if os.path.isfile(path) and path.lower().endswith(('.png', '.jpg', '.jpeg')):
        predict_image_file(path)
    elif os.path.isdir(path):
        images_files = [f for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not images_files:
            print("Aucun fichier image trouvé dans le dossier.")
            return
        for img_file in images_files:
            img_path = os.path.join(path, img_file)
            predict_image_file(img_path)
    else:
        print("Ce chemin n'est ni un fichier image ni un dossier valide.")


#Interface graphique Tkinter
def load_and_predict():
    path = filedialog.askopenfilename(title="Sélectionner une image ou un dossier")
    if not path:
        return
    if os.path.isfile(path) or os.path.isdir(path):
        predict_path(path)
    else:
        messagebox.showerror("Erreur", "Chemin invalide")


root = tk.Tk()
root.title("MNIST - Reconnaissance de Chiffres Manuscrits")
root.geometry("300x150")

btn = tk.Button(root, text="Charger une image ou un dossier", command=load_and_predict)
btn.pack(pady=30)

root.mainloop()
