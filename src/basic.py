import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
import random

# Carregar o dataset Fashion MNIST
fashion_mnist = keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# Classes de roupas
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Normalizar os pixels (0 a 1)
train_images = train_images / 255.0
test_images = test_images / 255.0

# Criar o modelo da rede neural
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),  # transforma imagem em vetor
    keras.layers.Dense(128, activation='relu'),  # camada oculta e ativação Relu -> função de ativação
    keras.layers.Dense(10, activation='softmax') # saída com 10 classes
])

# Compilar o modelo
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Treinar o modelo
model.fit(train_images, train_labels, epochs=5)

# Avaliar o modelo
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f'\nAcurácia no teste: {test_acc:.2f}')

# Fazer uma previsão
predictions = model.predict(test_images)



# Mostrar 5 imagens aleatórias com previsão
for i in range(5):
    index = random.randint(0, len(test_images) - 1)
    image = test_images[index]
    label = test_labels[index]

    # Fazer previsão
    prediction = model.predict(np.expand_dims(image, axis=0))
    predicted_label = np.argmax(prediction)

    # Mostrar imagem e resultado
    plt.figure()
    plt.imshow(image, cmap='gray')
    plt.title(f'Previsto: {class_names[predicted_label]} | Real: {class_names[label]}')
    plt.axis('off')
    plt.show()

# Mostrar uma imagem e a previsão
# plt.figure()
# plt.imshow(test_images[0], cmap='gray')
# plt.title(f'Previsão: {class_names[predictions[0].argmax()]}')
# plt.axis('off')
# plt.show()