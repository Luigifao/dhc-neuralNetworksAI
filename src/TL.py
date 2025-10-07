import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
import random

# 1. Preparar os dados
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = datagen.flow_from_directory(
    'dataset/',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    'dataset/',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# 2. Carregar MobileNetV2 pré-treinado
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Congela as camadas convolucionais

# 3. Construir o modelo final
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(train_gen.num_classes, activation='softmax')
])

# 4. Compilar o modelo
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 5. Treinar o modelo
model.fit(train_gen, validation_data=val_gen, epochs=5)

# 6. Visualizar previsões com matplotlib
class_names = list(train_gen.class_indices.keys())

# Pegar um lote de imagens da validação
images, labels = next(val_gen)

# Mostrar 5 imagens aleatórias com previsão
for i in range(5):
    index = random.randint(0, len(images) - 1)
    image = images[index]
    true_label = np.argmax(labels[index])

    # Previsão
    prediction = model.predict(np.expand_dims(image, axis=0))
    predicted_label = np.argmax(prediction)

    # Plotar imagem
    plt.figure()
    plt.imshow(image)
    plt.title(f'Previsto: {class_names[predicted_label]} | Real: {class_names[true_label]}')
    plt.axis('off')
    plt.show()