import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from keras.datasets import cifar10
from sklearn.metrics import classification_report, confusion_matrix

# --- 1. Definições ---
# Nomes dos modelos para usar nos relatórios
MODELOS = {
    "LeNet": "models/lenet_model.h5",
    "MiniVGG": "models/minivgg_model.h5",
    "AlexNet": "models/alexnet_model.h5"
}

# Nomes das classes do CIFAR-10
LABELS = ["Aviao", "Automovel", "Passaro", "Gato", "Cervo", 
          "Cachorro", "Sapo", "Cavalo", "Navio", "Caminhao"]

# --- 2. Carregar e Preparar os Dados (Apenas Teste) ---
print("[INFO] Carregando dados de TESTE do CIFAR-10...")
# Precisamos apenas dos dados de teste
(_, _), (x_test, y_test_orig) = cifar10.load_data()

# Normalização
x_test_norm = x_test.astype('float32') / 255.0
# y_test_orig (sem to_categorical) é o que usamos para o scikit-learn

# --- 3. Função para Gerar Relatório ---
def gerar_relatorio_e_matriz(model_name, model_path):
    print(f"\n--- Gerando Relatório para: {model_name} ---")
    
    # Carregar o modelo salvo
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"[ERRO] Não foi possível carregar o modelo {model_path}. Verifique se ele foi treinado.")
        print(f"Detalhe: {e}")
        return

    # Fazer previsões
    # .predict() retorna as probabilidades (softmax)
    predictions_probs = model.predict(x_test_norm)
    
    # .argmax() converte as probabilidades na classe de maior valor (ex: 0 a 9)
    predictions_classes = np.argmax(predictions_probs, axis=1)

    # --- Item 3: Relatório de Métricas (Accuracy, Precision, Recall, F1) ---
    print(f"\nRelatório de Classificação ({model_name}):")
    report_str = classification_report(y_test_orig, predictions_classes, target_names=LABELS)
    print(report_str)
    
    # Salvar relatório em arquivo
    report_path = f"outputs/{model_name}_classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Relatório de Classificação para {model_name}\n\n")
        f.write(report_str)
    print(f"Relatório salvo em {report_path}")

    # --- Item 2: Matriz de Confusão ---
    print(f"\nGerando Matriz de Confusão ({model_name})...")
    cm = confusion_matrix(y_test_orig, predictions_classes)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', 
                xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel('Previsão')
    plt.ylabel('Verdadeiro')
    plt.title(f'Matriz de Confusão - {model_name}')
    
    # Salvar a imagem
    matrix_path = f"outputs/{model_name}_confusion_matrix.png"
    plt.savefig(matrix_path)
    plt.close() # Fecha a figura para economizar memória
    
    print(f"Matriz de confusão salva em {matrix_path}")

# --- 4. Execução Principal ---
if __name__ == "__main__":
    for nome, caminho in MODELOS.items():
        gerar_relatorio_e_matriz(nome, caminho)
        
    print("\n[INFO] Todos os relatórios e matrizes foram gerados na pasta /outputs/.")