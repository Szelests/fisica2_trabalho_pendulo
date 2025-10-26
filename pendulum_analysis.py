import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import sys

class PendulumAnalyzer:
    """
    Classe para analisar os dados (x, y, t) do pêndulo.
    """
    
    def __init__(self, csv_path, results_txt_path):
        """
        Inicializa o analisador.
        
        :param csv_path: Caminho para o arquivo CSV de entrada.
        :param results_txt_path: Caminho para o arquivo TXT de saída.
        """
        self.csv_path = csv_path
        self.results_txt_path = results_txt_path
        
        # Atributos de dados
        self.data = None
        self.t_data = None
        self.x_data = None
        self.y_data = None
        
        # Atributos de resultados
        self.popt = None
        self.pcov = None
        self.A = None
        self.b = None
        self.omega = None
        self.phi = None
        self.x_offset = None
        self.omega_0 = None
        self.Q = None
        
        # Referência ao plt para o main.py (embora não seja o ideal)
        self.plt = plt 

    def load_and_clean_data(self, y_glitch_threshold=1500, start_time=2.0):
        """
        Carrega e limpa os dados do CSV.
        """
        print(f"Carregando e limpando dados de '{self.csv_path}'...")
        try:
            self.data = pd.read_csv(self.csv_path)
        except FileNotFoundError:
            print(f"ERRO: Arquivo CSV não encontrado: {self.csv_path}")
            print("Por favor, execute o 'processador_video.py' primeiro.")
            sys.exit(1)
            
        original_rows = len(self.data)
        
        # --- LIMPEZA DE DADOS ---
        self.data = self.data[self.data['X (pixels)'] != -1]
        self.data = self.data[self.data['Y (pixels)'] < y_glitch_threshold]
        self.data = self.data[self.data['Tempo (s)'] > start_time]
        
        cleaned_rows = len(self.data)
        print(f"Limpeza concluída. {original_rows - cleaned_rows} linhas ruins removidas.")
        
        if cleaned_rows < 50: # Precisa de dados suficientes para o ajuste
            print("ERRO: Dados insuficientes após a limpeza. Verifique o rastreamento.")
            sys.exit(1)

        self.t_data = self.data['Tempo (s)'].to_numpy()
        self.x_data = self.data['X (pixels)'].to_numpy()
        self.y_data = self.data['Y (pixels)'].to_numpy()

    def perform_step_6(self):
        """
        Passo 6: Mostra que a variação em Y é pequena.
        """
        print("\n--- PASSO 6: Análise da Posição Y (Vertical) ---")
        
        y_mean = np.mean(self.y_data)
        y_std_dev = np.std(self.y_data)
        x_amplitude = (np.max(self.x_data) - np.min(self.x_data)) / 2
        
        print(f"Posição Y média: {y_mean:.2f} pixels")
        print(f"Desvio Padrão de Y: {y_std_dev:.2f} pixels")
        print(f"Amplitude do Movimento X: {x_amplitude:.2f} pixels")
        print("CONCLUSÃO: A variação em Y é pequena, justificando focar em X(t).")
        
        plt.figure(figsize=(10, 5))
        plt.plot(self.t_data, self.y_data, 'b.', markersize=2)
        plt.title('Passo 6: Posição Vertical (Y) vs. Tempo')
        plt.xlabel('Tempo (s)')
        plt.ylabel('Posição Y (pixels)')
        plt.grid(True)
        
    
    def _oha_model_function(self, t, A, b, omega, phi, x_offset):
        """
        Função do Oscilador Harmônico Amortecido (OHA)
        """
        return A * np.exp(-b * t) * np.cos(omega * t + phi) + x_offset

    def _save_results_to_txt(self):
        """
        Salva os parâmetros otimizados em um arquivo de texto.
        """
        print(f"Salvando resultados em '{self.results_txt_path}'...")
        try:
            with open(self.results_txt_path, 'w', encoding='utf-8') as f:
                f.write("="*50 + "\n")
                f.write(" RESULTADOS DA ANÁLISE DO PÊNDULO (OHA)\n")
                f.write("="*50 + "\n\n")
                f.write("Parâmetros do Ajuste (x(t) = A*exp(-b*t)*cos(ω*t + φ) + x_offset):\n")
                f.write(f"  Amplitude (A):     {self.A:.4f} pixels\n")
                f.write(f"  Amortecimento (b): {self.b:.4f} s⁻¹\n")
                f.write(f"  Freq. Angular (ω): {self.omega:.4f} rad/s\n")
                f.write(f"  Fase (φ):          {self.phi:.4f} rad\n")
                f.write(f"  Offset (x_offset): {self.x_offset:.4f} pixels\n")
                f.write("\nCálculos Físicos Derivados:\n")
                f.write(f"  Freq. Natural (ω₀): {self.omega_0:.4f} rad/s\n")
                f.write(f"  Fator de Qualidade (Q): {self.Q:.2f} (adimensional)\n")
            print("Resultados salvos com sucesso.")
        except IOError as e:
            print(f"AVISO: Não foi possível salvar o arquivo de resultados TXT. {e}")

    def perform_step_7(self):
        """
        Passo 7: Ajusta a equação do OHA aos dados X(t).
        """
        print("\n--- PASSO 7: Ajuste do Oscilador Harmônico Amortecido (OHA) ---")

        # --- Estimativas Iniciais (p0) ---
        x_offset_guess = np.mean(self.x_data)
        A_guess = (np.max(self.x_data) - np.min(self.x_data)) / 2
        b_guess = 0.1 
        
        peaks, _ = find_peaks(self.x_data, height=x_offset_guess)
        T_guess = np.mean(np.diff(self.t_data[peaks])) if len(peaks) > 1 else 1.5
        omega_guess = 2 * np.pi / T_guess
        phi_guess = 0
        
        p0 = [A_guess, b_guess, omega_guess, phi_guess, x_offset_guess]
        print(f"Estimativas Iniciais (A, b, ω, φ, x_offset):")
        print(f"[{p0[0]:.2f}, {p0[1]:.2f}, {p0[2]:.2f}, {p0[3]:.2f}, {p0[4]:.2f}]")

        # --- Executa o Ajuste de Curva ---
        try:
            self.popt, self.pcov = curve_fit(
                self._oha_model_function,
                self.t_data,
                self.x_data,
                p0=p0
            )
        except RuntimeError as e:
            print(f"ERRO: O ajuste de curva falhou. {e}")
            return

        # --- Salva os Resultados na Classe ---
        self.A, self.b, self.omega, self.phi, self.x_offset = self.popt
        self.omega_0 = np.sqrt(self.omega**2 + self.b**2)
        self.Q = self.omega_0 / (2 * self.b)
        
        print("\nResultados do Ajuste (Parâmetros Otimizados):")
        print(f"Amplitude (A): {self.A:.2f} pixels")
        print(f"Amortecimento (b): {self.b:.4f} s⁻¹")
        print(f"Freq. Angular (ω): {self.omega:.4f} rad/s")
        print(f"Fase (φ): {self.phi:.4f} rad")
        print(f"Offset (x_offset): {self.x_offset:.2f} pixels")
        print(f"Fator de Qualidade (Q): {self.Q:.2f}")
        
        # --- Plotagem do Ajuste ---
        plt.figure(figsize=(12, 6))
        plt.plot(self.t_data, self.x_data, 'b.', markersize=3, label='Dados Experimentais')
        
        t_fit = np.linspace(min(self.t_data), max(self.t_data), 1000)
        x_fit = self._oha_model_function(t_fit, *self.popt)
        plt.plot(t_fit, x_fit, 'r-', label='Ajuste OHA (Modelo)')
        
        plt.title('Passo 7: Ajuste do OHA para Posição Horizontal (X) vs. Tempo')
        plt.xlabel('Tempo (s)')
        plt.ylabel('Posição X (pixels)')
        plt.legend()
        plt.grid(True)

        # --- SALVA O ARQUIVO TXT ---
        self._save_results_to_txt()
        
    def run(self):
        """
        Executa a sequência completa de análise.
        """
        # Você pode ajustar esses valores
        self.load_and_clean_data(y_glitch_threshold=1500, start_time=2.0)
        
        self.perform_step_6()
        
        self.perform_step_7()
        
        print("\nExibindo gráficos... (Feche as janelas dos gráficos para finalizar)")
        self.plt.show() # Mostra todas as figuras criadas