# Arquivo: main.py
# Este script executa o pipeline completo:
# 1. Processa o vídeo para gerar o CSV.
# 2. Analisa o CSV para gerar os gráficos e resultados.

import numpy as np
import sys
import os

# Importa as classes dos seus outros arquivos
try:
    # Garanta que os arquivos se chamam 'processador_video.py' 
    # e 'analisador_dados.py'
    from extrating_video import HybridPendulumTracker
    from pendulum_analysis import PendulumAnalyzer
except ImportError as e:
    print(f"ERRO: Não foi possível importar as classes. {e}")
    print("Verifique se você renomeou os arquivos para:")
    print("1. processador_video.py")
    print("2. analisador_dados.py")
    sys.exit(1)

# ---
# 🛑 BLOCO DE CONFIGURAÇÃO PRINCIPAL
# ---

# Configs para a Etapa 1 (Processamento)
VIDEO_PATH = 'video_pendulo.mp4'  # <-- ⚠️ MUDE AQUI
CSV_PATH = 'dados_pendulo_hibrido.csv'
LOWER_HSV = np.array([5, 60, 60])
UPPER_HSV = np.array([35, 255, 255])

# Configs para a Etapa 2 (Análise)
RESULTS_TXT_PATH = 'resultados_pendulo.txt' # <-- NOVO ARQUIVO DE SAÍDA

# ---
# 🚀 INÍCIO DO PIPELINE
# ---

print("="*50)
print("INICIANDO PIPELINE DE ANÁLISE DO PÊNDULO")
print("="*50)

# --- ETAPA 1: PROCESSAMENTO DE VÍDEO ---
print("\n--- ETAPA 1: Processando o vídeo ---")
print(f"Vídeo de entrada: {VIDEO_PATH}")
print("Pressione 'q' na janela do OpenCV para pular para a análise...")

if not os.path.exists(VIDEO_PATH):
    print(f"ERRO CRÍTICO: Vídeo não encontrado em '{VIDEO_PATH}'")
    sys.exit(1)

try:
    tracker = HybridPendulumTracker(VIDEO_PATH, CSV_PATH, LOWER_HSV, UPPER_HSV)
    tracker.run() # Esta função irá rodar até você fechar a janela ou o vídeo acabar
    print("--- ETAPA 1: Concluída. CSV gerado. ---")

except Exception as e:
    print(f"ERRO na Etapa 1 (Processamento de Vídeo): {e}")
    sys.exit(1)


# --- ETAPA 2: ANÁLISE DE DADOS ---
print("\n--- ETAPA 2: Analisando os dados ---")
print(f"Arquivo de dados: {CSV_PATH}")

if not os.path.exists(CSV_PATH):
    print(f"ERRO CRÍTICO: O arquivo CSV '{CSV_PATH}' não foi gerado pela Etapa 1.")
    sys.exit(1)

try:
    # Cria a instância do analisador com os dois caminhos
    analyzer = PendulumAnalyzer(CSV_PATH, RESULTS_TXT_PATH)
    
    # --- CORREÇÃO PRINCIPAL ---
    # Chama o método .run() que executa toda a Etapa 2
    analyzer.run() 
    
    print("\n--- ETAPA 2: Concluída. ---")
    
except Exception as e:
    print(f"ERRO na Etapa 2 (Análise de Dados): {e}")
    sys.exit(1)

print("\nPipeline finalizado com sucesso.")