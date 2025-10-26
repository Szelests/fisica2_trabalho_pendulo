import cv2
import numpy as np
import csv
import sys

class HybridPendulumTracker:
    """
    Rastreador HÍBRIDO: Combina Subtração de Fundo (Movimento)
    com Rastreamento de Cor (HSV) para máxima precisão.
    
    1. Isola o que se move.
    2. DENTRO do que se move, encontra a cor específica da maçã.
    """
    
    def __init__(self, video_path, csv_path, hsv_lower, hsv_upper):
        self.video_path = video_path
        self.csv_path = csv_path
        self.hsv_lower = hsv_lower
        self.hsv_upper = hsv_upper
        
        # 1. Subtrator de Fundo
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)
        
        # 2. Kernel para limpeza (morfologia)
        self.kernel_open = np.ones((5, 5), np.uint8)
        self.kernel_close = np.ones((20, 20), np.uint8) # Kernel maior para fechar a maçã
        
        self.cap = None
        self.csv_file = None
        self.csv_writer = None
        self.fps = 0
        
    def _initialize(self):
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            print(f"ERRO CRÍTICO: Não foi possível abrir o arquivo de vídeo:")
            print(f"{self.video_path}")
            return False
            
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps == 0:
            print("ERRO CRÍTICO: O FPS do vídeo é 0.")
            return False
            
        print(f"Vídeo aberto com sucesso. FPS: {self.fps:.2f}")
        print(f"Resolução original: {int(self.cap.get(3))} x {int(self.cap.get(4))}")

        try:
            self.csv_file = open(self.csv_path, 'w', newline='', encoding='utf-8')
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(["Tempo (s)", "X (pixels)", "Y (pixels)"])
            print(f"Arquivo CSV '{self.csv_path}' aberto para escrita.")
            return True
        except IOError as e:
            print(f"ERRO CRÍTICO: Não foi possível abrir o arquivo CSV: {e}")
            return False

    def _process_frame(self, frame):
        """
        Processa o frame usando a abordagem HÍBRIDA.
        """
        # --- ETAPA 1: MÁSCARA DE MOVIMENTO ---
        # Isola tudo que está em movimento (mão, maçã)
        fg_mask = self.bg_subtractor.apply(frame)
        
        # --- ETAPA 2: MÁSCARA DE COR ---
        # Converte o frame original para HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Isola tudo que tem a cor da maçã (maçã, talvez o chão)
        color_mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        
        # --- ETAPA 3: INTERSEÇÃO (A MÁGICA) ---
        # Combina as duas máscaras com um "E" lógico
        # O resultado é apenas o que for (MOVIMENTO E COR DA MAÇÃ)
        final_mask = cv2.bitwise_and(fg_mask, color_mask)

        # --- ETAPA 4: LIMPEZA E RASTREAMENTO ---
        # Limpa a máscara final
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, self.kernel_open)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, self.kernel_close)

        # Encontra contornos na máscara final
        contornos, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        pos_x, pos_y = -1, -1 

        if len(contornos) > 0:
            c = max(contornos, key=cv2.contourArea)
            
            if cv2.contourArea(c) > 500: # Filtro de área
                M = cv2.moments(c)
                if M["m00"] > 0: 
                    pos_x = int(M["m10"] / M["m00"])
                    pos_y = int(M["m01"] / M["m00"])
                    
                    # Desenha o feedback visual no frame original
                    cv2.circle(frame, (pos_x, pos_y), 10, (0, 255, 0), 2)
                    cv2.drawContours(frame, [c], -1, (0, 0, 255), 2)
        
        # Retorna as máscaras para debug
        return pos_x, pos_y, fg_mask, color_mask, final_mask

    def _cleanup(self):
        print("\nFinalizando...")
        if self.cap:
            self.cap.release()
        if self.csv_file:
            self.csv_file.close()
        cv2.destroyAllWindows()
        print(f"Processamento concluído. Dados salvos em '{self.csv_path}'.")

    def _get_resized_frame(self, frame, max_height=800):
        try:
            h, w = frame.shape[:2]
            if h > max_height:
                ratio = max_height / float(h)
                dim = (int(w * ratio), max_height)
                return cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)
            else:
                return frame
        except Exception as e:
            return frame

    def run(self):
        if not self._initialize():
            self._cleanup()
            return

        frame_num = 0
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                    
                pos_x, pos_y, m_mov, m_cor, m_final = self._process_frame(frame)
                
                tempo_s = frame_num / self.fps
                
                # Salva os dados (agora muito mais limpos)
                self.csv_writer.writerow([tempo_s, pos_x, pos_y])

                # --- JANELAS DE DEBUG (AGORA 3 MÁSCARAS) ---
                frame_display = self._get_resized_frame(frame, max_height=700)
                
                # Redimensiona as 3 máscaras para uma altura menor (para caberem)
                h_debug = 350
                m_mov_display = self._get_resized_frame(m_mov, max_height=h_debug)
                m_cor_display = self._get_resized_frame(m_cor, max_height=h_debug)
                m_final_display = self._get_resized_frame(m_final, max_height=h_debug)

                cv2.imshow("Frame Processado (HIBRIDO)", frame_display)
                
                # Janelas de Debug (essencial observar)
                cv2.imshow("1. Mascara de Movimento (Mao + Maca)", m_mov_display)
                cv2.imshow("2. Mascara de Cor (Chao + Maca)", m_cor_display)
                cv2.imshow("3. MASCARA FINAL (So a Maca)", m_final_display)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Processamento interrompido pelo usuário.")
                    break
                
                frame_num += 1
                
        except Exception as e:
            print(f"Ocorreu um erro durante o processamento: {e}")
        finally:
            self._cleanup()
