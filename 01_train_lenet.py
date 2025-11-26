import numpy as np
import tensorflow as tf
from keras.datasets import cifar10
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Activation, Flatten, Dense

# --- 1. Configurações Globais ---
IMG_ROWS, IMG_COLS = 32, 32
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_ROWS, IMG_COLS, IMG_CHANNELS)
NUM_CLASSES = 10
BATCH_SIZE = 64  # Reduzido de 256 para 64, pode melhorar a precisão
EPOCHS = 20      # Aumentado de 10 para 20, para um treino melhor

# --- 2. Carregar e Preparar os Dados ---
print("[INFO] Carregando dados do CIFAR-10...")
(x_train, y_train_orig), (x_test, y_test_orig) = cifar10.load_data()

# Normalização (0 a 1)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# One-hot encoding
y_train = to_categorical(y_train_orig, NUM_CLASSES)
y_test = to_categorical(y_test_orig, NUM_CLASSES)

# --- 3. Definir a Arquitetura LeNet ---
def create_lenet():
    print("[INFO] Criando modelo LeNet...")
    model = Sequential()
    
    # Camada 1: CONV (3x3) -> RELU -> POOL
    model.add(Conv2D(32, (3,3), padding='same', input_shape=INPUT_SHAPE))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2,2), strides=2))
    
    # Camada 2: CONV (5x5) -> RELU -> POOL
    # Nota: O código original usava 50 filtros 5x5, o que é um pouco diferente da LeNet clássica, mas vamos manter
    model.add(Conv2D(50, (5,5), padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2,2), strides=2))
    
    # Camada 3: FLATTEN -> DENSE -> RELU
    model.add(Flatten())
    model.add(Dense(500))
    model.add(Activation('relu'))
    
    # Camada 4: DENSE (Saída) -> SOFTMAX
    model.add(Dense(NUM_CLASSES))
    model.add(Activation('softmax'))
    
    return model

# --- 4. Treinar o Modelo ---
if __name__ == "__main__":
    model = create_lenet()
    
    # Compilar o modelo
    model.compile(optimizer="adam", 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    print(model.summary())
    
    # Treinar
    print("[INFO] Iniciando treinamento da LeNet...")
    model.fit(x_train, y_train,
              batch_size=BATCH_SIZE,
              epochs=EPOCHS,
              validation_data=(x_test, y_test))
              
    # Salvar o modelo treinado
    print("[INFO] Salvando modelo LeNet em models/lenet_model.h5")
    model.save("models/lenet_model.h5")
    
    print("[INFO] Treinamento da LeNet concluído.")