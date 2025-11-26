import numpy as np
import tensorflow as tf
from keras.datasets import cifar10
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Activation, Flatten, Dense, Dropout

# --- 1. Configurações Globais ---
IMG_ROWS, IMG_COLS = 32, 32
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_ROWS, IMG_COLS, IMG_CHANNELS)
NUM_CLASSES = 10
BATCH_SIZE = 64
EPOCHS = 20 # AlexNet também se beneficia de um bom treino

# --- 2. Carregar e Preparar os Dados ---
print("[INFO] Carregando dados do CIFAR-10...")
(x_train, y_train_orig), (x_test, y_test_orig) = cifar10.load_data()

# Normalização (0 a 1)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# One-hot encoding
y_train = to_categorical(y_train_orig, NUM_CLASSES)
y_test = to_categorical(y_test_orig, NUM_CLASSES)

# --- 3. Definir a Arquitetura AlexNet (Adaptada) ---
def create_alexnet_adaptada():
    print("[INFO] Criando modelo AlexNet (Adaptada)...")
    model = Sequential()

    # Bloco 1: CONV -> RELU -> POOL
    # Filtro maior (5x5) para capturar mais, como a AlexNet original (que usava 11x11)
    model.add(Conv2D(64, (5, 5), padding='same', input_shape=INPUT_SHAPE))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2))) # Reduz para 16x16

    # Bloco 2: CONV -> RELU -> POOL
    model.add(Conv2D(128, (3, 3), padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2))) # Reduz para 8x8

    # Bloco 3: (CONV -> RELU) * 2 -> POOL
    # Empilhamento de convoluções, uma marca da AlexNet/VGG
    model.add(Conv2D(256, (3, 3), padding='same'))
    model.add(Activation('relu'))
    model.add(Conv2D(256, (3, 3), padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2))) # Reduz para 4x4

    # Bloco 4: Classificador (FLATTEN -> DENSE -> DROPOUT -> DENSE -> DROPOUT -> DENSE)
    model.add(Flatten())
    
    # Camadas densas grandes com Dropout, como na AlexNet
    model.add(Dense(1024)) # Original era 4096
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    
    model.add(Dense(512)) # Original era 4096
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    
    model.add(Dense(NUM_CLASSES)) # Saída
    model.add(Activation('softmax'))
    
    return model

# --- 4. Treinar o Modelo ---
if __name__ == "__main__":
    model = create_alexnet_adaptada()
    
    # Compilar o modelo
    model.compile(optimizer="adam", 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    print(model.summary())
    
    # Treinar
    print("[INFO] Iniciando treinamento da AlexNet (Adaptada)...")
    model.fit(x_train, y_train,
              batch_size=BATCH_SIZE,
              epochs=EPOCHS,
              validation_data=(x_test, y_test))
              
    # Salvar o modelo treinado
    print("[INFO] Salvando modelo AlexNet em models/alexnet_model.h5")
    model.save("models/alexnet_model.h5")
    
    print("[INFO] Treinamento da AlexNet (Adaptada) concluído.")