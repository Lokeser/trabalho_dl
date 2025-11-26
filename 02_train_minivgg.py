import numpy as np
import tensorflow as tf
from keras.datasets import cifar10
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Activation, Flatten, Dense, Dropout

# --- 1. Configurações Globais ---
# (São as mesmas do outro arquivo, mas repetimos para manter o script independente)
IMG_ROWS, IMG_COLS = 32, 32
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_ROWS, IMG_COLS, IMG_CHANNELS)
NUM_CLASSES = 10
BATCH_SIZE = 64
EPOCHS = 20 # A MiniVGG pode precisar de mais épocas, mas 20 é um bom começo

# --- 2. Carregar e Preparar os Dados ---
print("[INFO] Carregando dados do CIFAR-10...")
(x_train, y_train_orig), (x_test, y_test_orig) = cifar10.load_data()

# Normalização (0 a 1)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# One-hot encoding
y_train = to_categorical(y_train_orig, NUM_CLASSES)
y_test = to_categorical(y_test_orig, NUM_CLASSES)

# --- 3. Definir a Arquitetura MiniVGG ---
def create_minivgg():
    print("[INFO] Criando modelo MiniVGG...")
    model = Sequential()
    
    # Bloco 1: (CONV -> RELU) * 2 -> POOL -> DROPOUT
    model.add(Conv2D(32, (3, 3), padding="same", input_shape=INPUT_SHAPE))
    model.add(Activation("relu"))
    model.add(Conv2D(32, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25)) # Reduz 25% das conexões

    # Bloco 2: (CONV -> RELU) * 2 -> POOL -> DROPOUT
    model.add(Conv2D(64, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(Conv2D(64, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25)) # Reduz 25% das conexões

    # Bloco 3: Classificador (FLATTEN -> DENSE -> DROPOUT -> DENSE)
    model.add(Flatten())
    model.add(Dense(512)) # MLP totalmente ligada com 512 nós
    model.add(Activation("relu"))
    model.add(Dropout(0.5)) # Reduz 50% das conexões
    model.add(Dense(NUM_CLASSES)) # 10 classes de saída
    model.add(Activation("softmax")) # SoftMax para classificação
    
    return model

# --- 4. Treinar o Modelo ---
if __name__ == "__main__":
    model = create_minivgg()
    
    # Compilar o modelo
    model.compile(optimizer="adam", 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    print(model.summary())
    
    # Treinar
    print("[INFO] Iniciando treinamento da MiniVGG...")
    model.fit(x_train, y_train,
              batch_size=BATCH_SIZE,
              epochs=EPOCHS,
              validation_data=(x_test, y_test))
              
    # Salvar o modelo treinado
    print("[INFO] Salvando modelo MiniVGG em models/minivgg_model.h5")
    model.save("models/minivgg_model.h5")
    
    print("[INFO] Treinamento da MiniVGG concluído.")