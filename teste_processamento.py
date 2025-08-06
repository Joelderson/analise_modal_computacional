import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import csv
import threading
import sys
import time
from PIL import Image, ImageTk

# Importar módulo de captura de frames
try:
    from captura_frames import FrameCapturer, capture_video_frames
except ImportError:
    # Se não conseguir importar, criar uma classe dummy
    class FrameCapturer:
        def __init__(self, *args, **kwargs):
            pass
        def load_video(self, *args, **kwargs):
            return False
        def capture_frames(self, *args, **kwargs):
            return False
        def save_frames(self, *args, **kwargs):
            return False
    
    def capture_video_frames(*args, **kwargs):
        return False

# Importar módulo de detecção de pontos
try:
    from detector_pontos import PointDetector, detect_and_track_points
except ImportError:
    # Se não conseguir importar, criar uma classe dummy
    class PointDetector:
        def __init__(self, *args, **kwargs):
            pass
        def process_detection_and_tracking(self, *args, **kwargs):
            return {'success': False, 'error': 'Módulo detector_pontos não encontrado'}
    
    def detect_and_track_points(*args, **kwargs):
        return {'success': False, 'error': 'Módulo detector_pontos não encontrado'}

class InfoTooltip:
    """Classe para criar tooltips informativos baseados em cliques"""
    def __init__(self, parent, text, title="Informação"):
        self.parent = parent
        self.text = text
        self.title = title
        self.tooltip = None
        
    def show_info(self, event=None):
        """Mostra a informação em uma janela popup"""
        if self.tooltip:
            self.tooltip.destroy()
            
        self.tooltip = tk.Toplevel(self.parent)
        self.tooltip.title(self.title)
        self.tooltip.geometry("400x300")
        self.tooltip.resizable(True, True)
        
        # Centralizar a janela
        self.tooltip.transient(self.parent)
        self.tooltip.grab_set()
        
        # Frame principal
        main_frame = ttk.Frame(self.tooltip, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Título
        title_label = ttk.Label(main_frame, text=self.title, font=("Arial", 12, "bold"))
        title_label.pack(pady=(0, 10))
        
        # Texto informativo
        text_widget = tk.Text(main_frame, wrap=tk.WORD, height=12, width=50)
        text_widget.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        text_widget.insert(tk.END, self.text)
        text_widget.config(state=tk.DISABLED)
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(main_frame, orient=tk.VERTICAL, command=text_widget.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        # Botão fechar
        close_button = ttk.Button(main_frame, text="Fechar", command=self.hide_info)
        close_button.pack(pady=(10, 0))
        
        # Centralizar na tela
        self.tooltip.update_idletasks()
        x = (self.tooltip.winfo_screenwidth() // 2) - (self.tooltip.winfo_width() // 2)
        y = (self.tooltip.winfo_screenheight() // 2) - (self.tooltip.winfo_height() // 2)
        self.tooltip.geometry(f"+{x}+{y}")
        
    def hide_info(self):
        """Esconde a informação"""
        if self.tooltip:
            self.tooltip.destroy()
            self.tooltip = None

class ToolTip:
    """Classe para criar tooltips (dicas) nos widgets"""
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip = None
        self.widget.bind('<Enter>', self.show_tooltip)
        self.widget.bind('<Leave>', self.hide_tooltip)

    def show_tooltip(self, event=None):
        try:
            # Tentar obter a posição do widget
            try:
                # Para widgets que suportam bbox("insert")
                bbox = self.widget.bbox("insert")
                if bbox is not None:
                    x, y, _, _ = bbox
                    x += self.widget.winfo_rootx() + 25
                    y += self.widget.winfo_rooty() + 20
                else:
                    # Fallback: usar a posição do mouse ou do widget
                    x = self.widget.winfo_rootx() + 25
                    y = self.widget.winfo_rooty() + 20
            except (AttributeError, TypeError):
                # Fallback para widgets que não suportam bbox
                x = self.widget.winfo_rootx() + 25
                y = self.widget.winfo_rooty() + 20

            # Criar o tooltip
            self.tooltip = tk.Toplevel(self.widget)
            self.tooltip.wm_overrideredirect(True)
            self.tooltip.wm_geometry(f"+{x}+{y}")

            label = tk.Label(self.tooltip, text=self.text, 
                            justify=tk.LEFT,
                            background="#ffffe0", 
                            relief=tk.SOLID, 
                            borderwidth=1,
                            font=("Arial", "8", "normal"))
            label.pack()
            
        except Exception as e:
            # Se houver qualquer erro, não mostrar o tooltip
            pass

    def hide_tooltip(self, event=None):
        if self.tooltip:
            try:
                self.tooltip.destroy()
            except:
                pass
            self.tooltip = None

class TesteProcessamentoApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Teste de Processamento de Vídeo")
        self.master.geometry("1200x800")

        self.video_path = ""
        self.cap = None
        self.tracked_points = []
        self.displacement_signals = []
        self.filtered_signals = []
        self.result_dir = "resultados_teste"
        self.processing = False
        self.playing = False
        self.current_frame = 0
        self.total_frames = 0
        self.features = None
        self.lk_params = dict(winSize=(15, 15), maxLevel=2,
                            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        
        # Variáveis para reprodução
        self.play_thread = None
        self.fps = 10  # FPS padrão
        
        # Variável para captura de frames
        self.frame_capturer = None
        
        # Variáveis para detecção e rastreamento de pontos
        self.point_detector = None
        self.detection_results = {}
        self.grayscale_video_path = ""
        self.blurred_video_path = ""
        self.tracking_videos_created = False

        self.build_gui()

    def build_gui(self):
        # Frame principal
        main_frame = ttk.Frame(self.master)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Título com ícone de informação
        title_frame = ttk.Frame(main_frame)
        title_frame.pack(pady=10)
        
        title_label = ttk.Label(title_frame, text="Teste de Processamento de Vídeo", 
                               font=("Arial", 14, "bold"))
        title_label.pack(side=tk.LEFT)
        
        # Ícone de informação para o título
        title_info = InfoTooltip(self.master, 
                                "Interface para teste e desenvolvimento de funcionalidades de processamento de vídeo.\n\n"
                                "✅ Funcionalidades:\n"
                                "• Carregamento de vídeos AVI e MP4\n"
                                "• Reprodução e processamento\n"
                                "• Análise wavelet e FFT\n"
                                "• Rastreamento de pontos\n\n"
                                "⚠️ Requisitos:\n"
                                "• Vídeo deve estar carregado\n"
                                "• Formato suportado (AVI, MP4, MOV, MKV)",
                                "Sobre a Interface")
        
        title_help_button = ttk.Button(title_frame, text="?", width=3, 
                                      command=title_info.show_info)
        title_help_button.pack(side=tk.LEFT, padx=(10, 0))

        # Frame superior para controles
        control_frame = ttk.LabelFrame(main_frame, text="Controles", padding=10)
        control_frame.pack(fill=tk.X, pady=5)

        # Botões principais
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X)

        # Carregar Vídeo
        load_frame = ttk.Frame(button_frame)
        load_frame.pack(side=tk.LEFT, padx=5)
        
        self.load_button = ttk.Button(load_frame, text="Carregar Vídeo", command=self.load_video)
        self.load_button.pack(side=tk.LEFT)
        
        load_info = InfoTooltip(self.master,
                               "Carrega um arquivo de vídeo para processamento.\n\n"
                               "✅ Formatos suportados:\n"
                               "• MP4, AVI, MOV, MKV\n\n"
                               "⚠️ Limitações:\n"
                               "• Arquivo deve existir no sistema\n"
                               "• Tamanho máximo recomendado: 2GB",
                               "Carregar Vídeo")
        
        load_help_button = ttk.Button(load_frame, text="?", width=3,
                                     command=load_info.show_info)
        load_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Reproduzir
        play_frame = ttk.Frame(button_frame)
        play_frame.pack(side=tk.LEFT, padx=5)
        
        self.play_button = ttk.Button(play_frame, text="▶ Reproduzir", command=self.play_video)
        self.play_button.pack(side=tk.LEFT)
        
        play_info = InfoTooltip(self.master,
                               "Inicia a reprodução do vídeo carregado.\n\n"
                               "✅ Funcionalidades:\n"
                               "• Reprodução em tempo real\n"
                               "• Controle de FPS configurável\n"
                               "• Exibição de pontos rastreados\n"
                               "• Pausa/Retoma reprodução\n\n"
                               "⚠️ Requisitos:\n"
                               "• Vídeo deve estar carregado\n"
                               "• Processamento em thread separada",
                               "Reproduzir/Pausar Vídeo")
        
        play_help_button = ttk.Button(play_frame, text="?", width=3,
                                     command=play_info.show_info)
        play_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Reiniciar Vídeo
        stop_frame = ttk.Frame(button_frame)
        stop_frame.pack(side=tk.LEFT, padx=5)
        
        self.stop_button = ttk.Button(stop_frame, text="🔄 Reiniciar Vídeo", command=self.stop_video)
        self.stop_button.pack(side=tk.LEFT)
        
        stop_info = InfoTooltip(self.master,
                               "Reinicia o vídeo e volta ao início.\n\n"
                               "✅ Funcionalidades:\n"
                               "• Para completamente a reprodução\n"
                               "• Retorna ao frame inicial\n"
                               "• Deixa vídeo pronto para reprodução\n"
                               "• Mantém dados de rastreamento\n\n"
                               "⚠️ Ações:\n"
                               "• Reinicia o vídeo para o primeiro frame\n"
                               "• Preserva configurações e dados",
                               "Reiniciar Vídeo")
        
        stop_help_button = ttk.Button(stop_frame, text="?", width=3,
                                     command=stop_info.show_info)
        stop_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Processar Completo
        process_frame = ttk.Frame(button_frame)
        process_frame.pack(side=tk.LEFT, padx=5)
        
        self.process_button = ttk.Button(process_frame, text="Processar Completo", command=self.process_complete)
        self.process_button.pack(side=tk.LEFT)
        
        process_info = InfoTooltip(self.master,
                                  "Processa o vídeo completo e salva os resultados.\n\n"
                                  "✅ Funcionalidades:\n"
                                  "• Processamento de todos os frames\n"
                                  "• Rastreamento robusto de pontos\n"
                                  "• Salvamento de dados em CSV\n"
                                  "• Análise completa do vídeo\n\n"
                                  "⚠️ Tempo:\n"
                                  "• Pode demorar dependendo do tamanho\n"
                                  "• Processamento em background",
                                  "Processar Completo")
        
        process_help_button = ttk.Button(process_frame, text="?", width=3,
                                        command=process_info.show_info)
        process_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Resetar Dados
        reset_frame = ttk.Frame(button_frame)
        reset_frame.pack(side=tk.LEFT, padx=5)
        
        self.reset_button = ttk.Button(reset_frame, text="🗑️ Resetar Dados", command=self.reset_process)
        self.reset_button.pack(side=tk.LEFT)
        
        reset_info = InfoTooltip(self.master,
                                "Reseta completamente todo o processamento.\n\n"
                                "✅ Funcionalidades:\n"
                                "• Remove frames_capturados/\n"
                                "• Remove resultados_rastreamento/\n"
                                "• Limpa todos os dados processados\n"
                                "• Reinicia interface para novo processamento\n\n"
                                "⚠️ Atenção:\n"
                                "• Perde todos os dados processados\n"
                                "• Ação não pode ser desfeita\n"
                                "• Confirmação será solicitada",
                                "Resetar Dados")
        
        reset_help_button = ttk.Button(reset_frame, text="?", width=3,
                                      command=reset_info.show_info)
        reset_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Separador visual
        separator1 = ttk.Separator(button_frame, orient='vertical')
        separator1.pack(side=tk.LEFT, fill='y', padx=10, pady=5)

        # Análise Wavelet
        wavelet_frame = ttk.Frame(button_frame)
        wavelet_frame.pack(side=tk.LEFT, padx=5)
        
        self.wavelet_button = ttk.Button(wavelet_frame, text="🌊 Análise Wavelet", command=self.analyze_wavelet)
        self.wavelet_button.pack(side=tk.LEFT)
        
        wavelet_info = InfoTooltip(self.master,
                                  "Executa análise wavelet nos dados processados.\n\n"
                                  "✅ Funcionalidades:\n"
                                  "• Transformada Wavelet Discreta (DWT)\n"
                                  "• Análise de frequências\n"
                                  "• Detecção de padrões\n"
                                  "• Geração de gráficos\n\n"
                                  "⚠️ Requisitos:\n"
                                  "• Dados devem estar processados\n"
                                  "• Pode demorar alguns minutos",
                                  "Análise Wavelet")
        
        wavelet_help_button = ttk.Button(wavelet_frame, text="?", width=3,
                                        command=wavelet_info.show_info)
        wavelet_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Análise FFT
        fft_frame = ttk.Frame(button_frame)
        fft_frame.pack(side=tk.LEFT, padx=5)
        
        self.fft_button = ttk.Button(fft_frame, text="📊 Análise FFT", command=self.analyze_fft)
        self.fft_button.pack(side=tk.LEFT)
        
        fft_info = InfoTooltip(self.master,
                              "Executa análise FFT (Transformada de Fourier Rápida).\n\n"
                              "✅ Funcionalidades:\n"
                              "• Análise espectral\n"
                              "• Identificação de frequências\n"
                              "• Filtros de frequência\n"
                              "• Visualização de espectros\n\n"
                              "⚠️ Requisitos:\n"
                              "• Dados devem estar processados\n"
                              "• Análise em tempo real",
                              "Análise FFT")
        
        fft_help_button = ttk.Button(fft_frame, text="?", width=3,
                                    command=fft_info.show_info)
        fft_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Captura de Frames
        capture_frame = ttk.Frame(button_frame)
        capture_frame.pack(side=tk.LEFT, padx=5)
        
        self.capture_button = ttk.Button(capture_frame, text="🎬 Capturar Frames", command=self.capture_frames)
        self.capture_button.pack(side=tk.LEFT)
        
        capture_info = InfoTooltip(self.master,
                                  "Captura todos os frames do vídeo carregado.\n\n"
                                  "✅ Funcionalidades:\n"
                                  "• Conversão para grayscale\n"
                                  "• Aplicação de suavização (GaussianBlur)\n"
                                  "• Armazenamento em lista\n"
                                  "• Salvamento em disco\n\n"
                                  "⚠️ Requisitos:\n"
                                  "• Vídeo deve estar carregado\n"
                                  "• Pode demorar dependendo do tamanho\n"
                                  "• Salva em frames_capturados/",
                                  "Captura de Frames")
        
        capture_help_button = ttk.Button(capture_frame, text="?", width=3,
                                        command=capture_info.show_info)
        capture_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Detecção e Rastreamento de Pontos
        detection_frame = ttk.Frame(button_frame)
        detection_frame.pack(side=tk.LEFT, padx=5)
        
        self.detect_button = ttk.Button(detection_frame, text="🎯 Detectar e Rastrear Pontos", command=self.detect_and_track_points)
        self.detect_button.pack(side=tk.LEFT)
        
        detect_info = InfoTooltip(self.master,
                                 "Detecta pontos de interesse e aplica rastreamento com Optical Flow.\n\n"
                                 "✅ Funcionalidades:\n"
                                 "• Detecção Shi-Tomasi (alta precisão)\n"
                                 "• Rastreamento Lucas-Kanade\n"
                                 "• Comparação grayscale vs blurred\n"
                                 "• Vídeos de rastreamento\n\n"
                                 "⚠️ Requisitos:\n"
                                 "• Frames devem estar capturados\n"
                                 "• Diretórios grayscale/ e blurred/\n"
                                 "• Pode demorar dependendo do tamanho",
                                 "Detecção e Rastreamento")
        
        detect_help_button = ttk.Button(detection_frame, text="?", width=3,
                                       command=detect_info.show_info)
        detect_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Frame para parâmetros
        param_frame = ttk.LabelFrame(main_frame, text="Parâmetros de Rastreamento", padding=10)
        param_frame.pack(fill=tk.X, pady=5)

        # Parâmetros de detecção
        detection_frame = ttk.Frame(param_frame)
        detection_frame.pack(fill=tk.X, pady=5)

        # Máx. Pontos
        max_points_frame = ttk.Frame(detection_frame)
        max_points_frame.grid(row=0, column=0, padx=5)
        
        ttk.Label(max_points_frame, text="Máx. Pontos:").pack(side=tk.LEFT)
        self.max_points_var = tk.IntVar(value=20)
        self.max_points_entry = ttk.Entry(max_points_frame, textvariable=self.max_points_var, width=10)
        self.max_points_entry.pack(side=tk.LEFT, padx=(5, 0))
        
        max_points_info = InfoTooltip(self.master,
                                     "Número máximo de pontos a detectar no vídeo.\n\n"
                                     "✅ Valores recomendados:\n"
                                     "• 10-30: Para vídeos simples\n"
                                     "• 30-50: Para vídeos complexos\n"
                                     "• 50+: Para análises detalhadas\n\n"
                                     "⚠️ Considerações:\n"
                                     "• Mais pontos = mais processamento\n"
                                     "• Afeta a qualidade do rastreamento",
                                     "Máximo de Pontos")
        
        max_points_help_button = ttk.Button(max_points_frame, text="?", width=3,
                                           command=max_points_info.show_info)
        max_points_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Qualidade
        quality_frame = ttk.Frame(detection_frame)
        quality_frame.grid(row=0, column=1, padx=5)
        
        ttk.Label(quality_frame, text="Qualidade:").pack(side=tk.LEFT)
        self.quality_var = tk.DoubleVar(value=0.01)
        self.quality_entry = ttk.Entry(quality_frame, textvariable=self.quality_var, width=10)
        self.quality_entry.pack(side=tk.LEFT, padx=(5, 0))
        
        quality_info = InfoTooltip(self.master,
                                  "Qualidade mínima para detecção de pontos.\n\n"
                                  "✅ Valores recomendados:\n"
                                  "• 0.001-0.01: Alta qualidade\n"
                                  "• 0.01-0.05: Qualidade média\n"
                                  "• 0.05-0.1: Baixa qualidade\n\n"
                                  "⚠️ Efeitos:\n"
                                  "• Valores menores = mais pontos\n"
                                  "• Valores maiores = menos pontos",
                                  "Qualidade")
        
        quality_help_button = ttk.Button(quality_frame, text="?", width=3,
                                        command=quality_info.show_info)
        quality_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # FPS
        fps_frame = ttk.Frame(detection_frame)
        fps_frame.grid(row=0, column=2, padx=5)
        
        ttk.Label(fps_frame, text="FPS:").pack(side=tk.LEFT)
        self.fps_var = tk.IntVar(value=10)
        self.fps_entry = ttk.Entry(fps_frame, textvariable=self.fps_var, width=10)
        self.fps_entry.pack(side=tk.LEFT, padx=(5, 0))
        
        fps_info = InfoTooltip(self.master,
                              "Frames por segundo para reprodução.\n\n"
                              "✅ Valores recomendados:\n"
                              "• 5-10: Reprodução lenta\n"
                              "• 10-25: Reprodução normal\n"
                              "• 25-30: Reprodução rápida\n\n"
                              "⚠️ Considerações:\n"
                              "• Valores menores = mais detalhes\n"
                              "• Valores maiores = reprodução mais rápida",
                              "FPS")
        
        fps_help_button = ttk.Button(fps_frame, text="?", width=3,
                                    command=fps_info.show_info)
        fps_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Controles de reprodução
        playback_frame = ttk.Frame(param_frame)
        playback_frame.pack(fill=tk.X, pady=5)

        ttk.Label(playback_frame, text="Frame:").pack(side=tk.LEFT, padx=5)
        self.frame_var = tk.StringVar(value="0")
        self.frame_label = ttk.Label(playback_frame, textvariable=self.frame_var)
        self.frame_label.pack(side=tk.LEFT, padx=5)

        ttk.Label(playback_frame, text="/").pack(side=tk.LEFT, padx=2)
        self.total_frame_var = tk.StringVar(value="0")
        self.total_frame_label = ttk.Label(playback_frame, textvariable=self.total_frame_var)
        self.total_frame_label.pack(side=tk.LEFT, padx=5)

        # Barra de progresso
        progress_frame = ttk.Frame(main_frame)
        progress_frame.pack(fill=tk.X, pady=5)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        progress_info = InfoTooltip(self.master,
                                   "Barra de progresso do processamento.\n\n"
                                   "✅ Informações:\n"
                                   "• Mostra o progresso atual\n"
                                   "• Atualização em tempo real\n"
                                   "• Indica frames processados\n\n"
                                   "⚠️ Estados:\n"
                                   "• 0%: Início do processamento\n"
                                   "• 50%: Metade do processamento\n"
                                   "• 100%: Processamento concluído\n\n"
                                   "📊 Status do Processamento:\n"
                                   "• Estado atual do sistema\n"
                                   "• Mensagens de erro\n"
                                   "• Progresso do processamento\n"
                                   "• Ações realizadas\n\n"
                                   "⚠️ Cores do Status:\n"
                                   "• Azul: Informações normais\n"
                                   "• Vermelho: Erros\n"
                                   "• Verde: Sucesso",
                                   "Barra de Progresso e Status")
        
        progress_help_button = ttk.Button(progress_frame, text="?", width=3,
                                         command=progress_info.show_info)
        progress_help_button.pack(side=tk.LEFT, padx=(5, 0))

        # Status
        status_frame = ttk.Frame(main_frame)
        status_frame.pack(pady=5)
        
        self.status = tk.StringVar()
        self.status_label = ttk.Label(status_frame, textvariable=self.status, foreground="blue")
        self.status_label.pack(side=tk.LEFT)

        # Frame para vídeo e gráficos
        display_frame = ttk.Frame(main_frame)
        display_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        # Frame para vídeo
        video_frame = ttk.LabelFrame(display_frame, text="Vídeo com Rastreamento", padding=10)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Ícone de informação para o vídeo
        video_info = InfoTooltip(self.master,
                                "Área de exibição do vídeo com pontos rastreados.\n\n"
                                "✅ Funcionalidades:\n"
                                "• Exibição do vídeo em tempo real\n"
                                "• Visualização dos pontos rastreados\n"
                                "• Trajetórias dos pontos\n"
                                "• Redimensionamento automático\n\n"
                                "⚠️ Requisitos:\n"
                                "• Vídeo deve estar carregado\n"
                                "• Pontos devem estar detectados",
                                "Vídeo com Rastreamento")
        
        video_help_button = ttk.Button(video_frame, text="?", width=3,
                                      command=video_info.show_info)
        video_help_button.pack(anchor=tk.NE, padx=(0, 5), pady=(5, 0))

        # Canvas para vídeo
        self.video_canvas = tk.Canvas(video_frame, bg='black', width=640, height=480)
        self.video_canvas.pack(fill=tk.BOTH, expand=True)

        # Frame para gráficos
        graph_frame = ttk.LabelFrame(display_frame, text="Gráficos em Tempo Real", padding=10)
        graph_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Ícone de informação para os gráficos
        graph_info = InfoTooltip(self.master,
                                "Área de gráficos em tempo real.\n\n"
                                "✅ Funcionalidades:\n"
                                "• Gráficos de deslocamento\n"
                                "• Análise em tempo real\n"
                                "• Visualização de dados\n"
                                "• Gráficos interativos\n\n"
                                "⚠️ Tipos de gráficos:\n"
                                "• Deslocamento vs tempo\n"
                                "• Frequência vs amplitude\n"
                                "• Análise espectral",
                                "Gráficos em Tempo Real")
        
        graph_help_button = ttk.Button(graph_frame, text="?", width=3,
                                      command=graph_info.show_info)
        graph_help_button.pack(anchor=tk.NE, padx=(0, 5), pady=(5, 0))

        # Criar gráfico em tempo real
        self.fig, self.ax = plt.subplots(figsize=(6, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Lista de resultados
        result_frame = ttk.LabelFrame(main_frame, text="Log de Processamento", padding=10)
        result_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Ícone de informação para o log
        log_info = InfoTooltip(self.master,
                              "Área de log de processamento.\n\n"
                              "✅ Informações exibidas:\n"
                              "• Mensagens de status\n"
                              "• Erros e avisos\n"
                              "• Progresso do processamento\n"
                              "• Resultados das análises\n\n"
                              "⚠️ Funcionalidades:\n"
                              "• Scroll automático\n"
                              "• Histórico completo\n"
                              "• Busca de mensagens",
                              "Log de Processamento")
        
        log_help_button = ttk.Button(result_frame, text="?", width=3,
                                    command=log_info.show_info)
        log_help_button.pack(anchor=tk.NE, padx=(0, 5), pady=(5, 0))

        self.result_text = tk.Text(result_frame, height=8, wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)
        
        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Desabilitar botões inicialmente
        self.play_button.config(state='disabled')
        self.stop_button.config(state='disabled')
        self.process_button.config(state='disabled')
        self.reset_button.config(state='normal')
        self.wavelet_button.config(state='normal')
        self.fft_button.config(state='normal')
        self.capture_button.config(state='disabled')
        self.detect_button.config(state='disabled')

    def load_video(self):
        """Carrega um arquivo de vídeo AVI ou MP4"""
        try:
            # Abrir diálogo para seleção de arquivo
            file_types = [
                ("Arquivos de Vídeo", "*.avi *.mp4 *.mov *.mkv"),
                ("Arquivos AVI", "*.avi"),
                ("Arquivos MP4", "*.mp4"),
                ("Todos os Arquivos", "*.*")
            ]
            
            video_path = filedialog.askopenfilename(
                title="Selecionar Vídeo",
                filetypes=file_types,
                initialdir="."
            )
            
            if not video_path:
                self.log_message("❌ Nenhum arquivo selecionado")
                return
            
            # Verificar se o arquivo existe
            if not os.path.exists(video_path):
                self.log_message(f"❌ Arquivo não encontrado: {video_path}")
                messagebox.showerror("Erro", f"Arquivo não encontrado:\n{video_path}")
                return
            
            # Verificar extensão do arquivo
            file_extension = os.path.splitext(video_path)[1].lower()
            if file_extension not in ['.avi', '.mp4', '.mov', '.mkv']:
                self.log_message(f"❌ Formato não suportado: {file_extension}")
                messagebox.showerror("Erro", f"Formato não suportado:\n{file_extension}\n\nFormatos suportados: AVI, MP4, MOV, MKV")
                return
            
            # Fechar vídeo anterior se existir
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            
            # Carregar o vídeo
            self.log_message(f"📁 Carregando vídeo: {os.path.basename(video_path)}")
            self.status.set("Carregando vídeo...")
            
            self.cap = cv2.VideoCapture(video_path)
            
            if not self.cap.isOpened():
                self.log_message(f"❌ Erro ao abrir vídeo: {video_path}")
                messagebox.showerror("Erro", f"Erro ao abrir vídeo:\n{video_path}\n\nVerifique se o arquivo não está corrompido.")
                return
            
            # Obter informações do vídeo
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = self.total_frames / fps if fps > 0 else 0
            
            # Se total_frames for 0 ou inválido, tentar contar manualmente
            if self.total_frames <= 0:
                self.log_message("⚠️ Contando frames manualmente...")
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_count = 0
                while True:
                    ret, _ = self.cap.read()
                    if not ret:
                        break
                    frame_count += 1
                    if frame_count % 100 == 0:
                        self.log_message(f"📊 Contando frames: {frame_count}")
                
                self.total_frames = frame_count
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            # Atualizar interface
            self.video_path = video_path
            self.current_frame = 0
            self.tracked_points = []
            self.displacement_signals = []
            self.filtered_signals = []
            self.features = None
            
            # Atualizar labels
            self.frame_var.set("0")
            self.total_frame_var.set(str(self.total_frames))
            self.progress_var.set(0)
            
            # Habilitar botões
            self.play_button.config(state='normal')
            self.stop_button.config(state='normal')
            self.process_button.config(state='normal')
            self.wavelet_button.config(state='normal')
            self.fft_button.config(state='normal')
            self.capture_button.config(state='normal')
            self.detect_button.config(state='normal')
            
            # Log de sucesso
            self.log_message(f"✅ Vídeo carregado com sucesso!")
            self.log_message(f"📊 Informações do vídeo:")
            self.log_message(f"   • Nome: {os.path.basename(video_path)}")
            self.log_message(f"   • Formato: {file_extension.upper()}")
            self.log_message(f"   • Resolução: {width}x{height}")
            self.log_message(f"   • FPS: {fps:.2f}")
            self.log_message(f"   • Total de frames: {self.total_frames}")
            self.log_message(f"   • Duração: {duration:.2f} segundos")
            self.log_message(f"   • Tamanho: {os.path.getsize(video_path) / (1024*1024):.2f} MB")
            
            self.status.set(f"Vídeo carregado: {os.path.basename(video_path)}")
            
            # Mostrar primeiro frame
            self.show_first_frame()
            
        except Exception as e:
            error_msg = f"❌ Erro ao carregar vídeo: {str(e)}"
            self.log_message(error_msg)
            self.status.set("Erro ao carregar vídeo")
            messagebox.showerror("Erro", f"Erro ao carregar vídeo:\n{str(e)}")
    
    def show_first_frame(self):
        """Mostra o primeiro frame do vídeo no canvas"""
        try:
            if self.cap is not None and self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
                
                if ret:
                    # Redimensionar frame para caber no canvas
                    canvas_width = self.video_canvas.winfo_width()
                    canvas_height = self.video_canvas.winfo_height()
                    
                    if canvas_width > 1 and canvas_height > 1:
                        # Calcular proporção
                        frame_height, frame_width = frame.shape[:2]
                        ratio = min(canvas_width / frame_width, canvas_height / frame_height)
                        
                        new_width = int(frame_width * ratio)
                        new_height = int(frame_height * ratio)
                        
                        # Redimensionar frame
                        frame_resized = cv2.resize(frame, (new_width, new_height))
                        
                        # Converter BGR para RGB
                        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                        
                        # Converter para formato PIL
                        pil_image = Image.fromarray(frame_rgb)
                        self.photo = ImageTk.PhotoImage(pil_image)
                        
                        # Limpar canvas e mostrar imagem
                        self.video_canvas.delete("all")
                        x = (canvas_width - new_width) // 2
                        y = (canvas_height - new_height) // 2
                        self.video_canvas.create_image(x, y, anchor=tk.NW, image=self.photo)
                        
                        self.log_message("🖼️ Primeiro frame exibido")
                    else:
                        self.log_message("⚠️ Canvas ainda não redimensionado")
                else:
                    self.log_message("❌ Erro ao ler primeiro frame")
        except Exception as e:
            self.log_message(f"❌ Erro ao mostrar primeiro frame: {str(e)}")

    def play_video(self):
        """Inicia ou pausa a reprodução do vídeo"""
        try:
            if self.cap is None or not self.cap.isOpened():
                self.log_message("❌ Nenhum vídeo carregado")
                self.status.set("Nenhum vídeo carregado")
                return
            
            # Se já está reproduzindo, pausar
            if self.playing:
                self.playing = False
                self.log_message("⏸ Reprodução pausada")
                self.status.set("Reprodução pausada")
                self.play_button.config(text="▶ Reproduzir")
                return
            
            # Iniciar nova reprodução
            self.playing = True
            
            # Obter FPS do vídeo ou usar o padrão
            video_fps = self.cap.get(cv2.CAP_PROP_FPS)
            if video_fps > 0:
                self.fps = min(video_fps, 30)  # Limitar a 30 FPS para performance
            else:
                self.fps = self.fps_var.get() if hasattr(self, 'fps_var') else 10
            
            # Iniciar thread de reprodução
            self.play_thread = threading.Thread(target=self._play_video_thread, daemon=True)
            self.play_thread.start()
            
            self.log_message(f"▶️ Iniciando reprodução (FPS: {self.fps:.1f})")
            self.status.set("Reproduzindo vídeo")
            self.play_button.config(text="⏸ Pausar")
            
        except Exception as e:
            self.log_message(f"❌ Erro ao reproduzir vídeo: {str(e)}")
            self.status.set("Erro ao reproduzir vídeo")

    def stop_video(self):
        """Reinicia o vídeo e volta ao início"""
        try:
            if not self.playing and self.current_frame == 0:
                self.log_message("⚠️ Vídeo já está no início")
                return
            
            # Parar reprodução se estiver rodando
            if self.playing:
                self.playing = False
                self.log_message("⏹ Reprodução parada")
            
            # Reiniciar vídeo para o primeiro frame
            if self.cap is not None and self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.current_frame = 0
                self.show_first_frame()
            
            self.log_message("🔄 Vídeo reiniciado - pronto para reprodução")
            self.status.set("Vídeo reiniciado - pronto para reprodução")
            self.play_button.config(text="▶ Reproduzir")
            
            # Atualizar frame atual e progresso
            self.frame_var.set("0")
            self.progress_var.set(0)
            
        except Exception as e:
            self.log_message(f"❌ Erro ao reiniciar vídeo: {str(e)}")
            self.status.set("Erro ao reiniciar vídeo")

    def _play_video_thread(self):
        """Thread para reprodução do vídeo"""
        try:
            while self.playing:
                if self.cap is None or not self.cap.isOpened():
                    break
                
                # Ler frame
                ret, frame = self.cap.read()
                if not ret:
                    # Fim do vídeo
                    self.log_message("🏁 Fim do vídeo")
                    self.playing = False
                    break
                
                # Atualizar frame atual
                self.current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
                
                # Atualizar interface na thread principal
                self.master.after(0, self._update_frame_display, frame)
                
                # Aguardar baseado no FPS
                time.sleep(1.0 / self.fps)
                
        except Exception as e:
            self.log_message(f"❌ Erro na thread de reprodução: {str(e)}")
        finally:
            # Garantir que os botões sejam atualizados
            self.master.after(0, self._reset_play_buttons)

    def _update_frame_display(self, frame):
        """Atualiza a exibição do frame na interface"""
        try:
            # Redimensionar frame para caber no canvas
            canvas_width = self.video_canvas.winfo_width()
            canvas_height = self.video_canvas.winfo_height()
            
            if canvas_width > 1 and canvas_height > 1:
                # Calcular proporção
                frame_height, frame_width = frame.shape[:2]
                ratio = min(canvas_width / frame_width, canvas_height / frame_height)
                
                new_width = int(frame_width * ratio)
                new_height = int(frame_height * ratio)
                
                # Redimensionar frame
                frame_resized = cv2.resize(frame, (new_width, new_height))
                
                # Converter BGR para RGB
                frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                
                # Converter para formato PIL
                pil_image = Image.fromarray(frame_rgb)
                self.photo = ImageTk.PhotoImage(pil_image)
                
                # Limpar canvas e mostrar imagem
                self.video_canvas.delete("all")
                x = (canvas_width - new_width) // 2
                y = (canvas_height - new_height) // 2
                self.video_canvas.create_image(x, y, anchor=tk.NW, image=self.photo)
                
                # Atualizar informações do frame
                self.frame_var.set(str(self.current_frame))
                if self.total_frames > 0:
                    progress = (self.current_frame / self.total_frames) * 100
                    self.progress_var.set(progress)
                    
        except Exception as e:
            self.log_message(f"❌ Erro ao atualizar frame: {str(e)}")

    def _reset_play_buttons(self):
        """Reseta os botões de reprodução"""
        try:
            self.play_button.config(text="▶ Reproduzir")
            self.playing = False
        except:
            pass

    def process_complete(self):
        """Processa o vídeo completo (função placeholder)"""
        self.log_message("🔧 Função process_complete - Implementar processamento completo")
        self.status.set("Função process_complete - Implementar processamento completo")

    def reset_process(self):
        """Reseta completamente todo o processamento, removendo todos os dados."""
        try:
            # Confirmar ação com o usuário
            confirm = messagebox.askyesno(
                "Confirmar Reset", 
                "⚠️ ATENÇÃO: Esta ação irá remover TODOS os dados processados!\n\n"
                "Serão removidos:\n"
                "• Diretório frames_capturados/\n"
                "• Diretório pontos_detectados/\n"
                "• Diretório resultados_rastreamento/\n"
                "• Diretório resultados_realtime/\n"
                "• Diretório resultados_sinais_deslocamento/\n"
                "• Diretório resultados_wavelet/\n"
                "• Diretório test_frames/\n"
                "• Diretório test_resultados_rastreamento/\n\n"
                "Esta ação NÃO pode ser desfeita!\n\n"
                "Deseja continuar?"
            )
            
            if not confirm:
                self.log_message("❌ Reset cancelado pelo usuário")
                return
            
            self.log_message("🗑️ Iniciando reset completo dos dados...")
            self.status.set("Resetando dados...")
            
            # Parar qualquer processamento em andamento
            if self.processing:
                self.processing = False
                self.log_message("⏹️ Processamento interrompido")
            
            # Parar reprodução de vídeo
            if self.playing:
                self.playing = False
                self.log_message("⏹️ Reprodução interrompida")
            
            # Lista de diretórios para remover
            directories_to_remove = [
                "frames_capturados",
                "pontos_detectados",
                "resultados_rastreamento",
                "resultados_realtime",
                "resultados_sinais_deslocamento",
                "resultados_wavelet",
                "test_frames",
                "test_resultados_rastreamento"
            ]
            
            # Remover diretórios
            for directory in directories_to_remove:
                if os.path.exists(directory):
                    try:
                        import shutil
                        shutil.rmtree(directory)
                        self.log_message(f"✅ Removido: {directory}/")
                    except Exception as e:
                        self.log_message(f"⚠️ Erro ao remover {directory}/: {str(e)}")
                else:
                    self.log_message(f"ℹ️ Diretório não existe: {directory}/")
            
            # Resetar variáveis da interface
            self._reset_interface_variables()
            
            # Limpar log
            self.result_text.delete(1.0, tk.END)
            
            # Resetar progresso
            self.progress_var.set(0.0)
            
            # Resetar status
            self.status.set("Sistema resetado - Pronto para novo processamento")
            
            # Mensagem de sucesso
            self.log_message("✅ Reset completo realizado com sucesso!")
            self.log_message("🎯 Sistema pronto para novo processamento")
            
            messagebox.showinfo(
                "Reset Concluído", 
                "✅ Reset completo realizado com sucesso!\n\n"
                "Todos os dados foram removidos:\n"
                "• frames_capturados/\n"
                "• pontos_detectados/\n"
                "• resultados_rastreamento/\n"
                "• resultados_realtime/\n"
                "• resultados_sinais_deslocamento/\n"
                "• resultados_wavelet/\n"
                "• test_frames/\n"
                "• test_resultados_rastreamento/\n\n"
                "Sistema pronto para novo processamento."
            )
            
        except Exception as e:
            error_msg = f"❌ Erro durante reset: {str(e)}"
            self.log_message(error_msg)
            self.status.set("Erro durante reset")
            messagebox.showerror("Erro", f"Erro durante reset:\n{str(e)}")
    
    def _reset_interface_variables(self):
        """Reseta todas as variáveis da interface para o estado inicial."""
        try:
            # Resetar variáveis de vídeo
            self.video_path = ""
            self.current_frame = 0
            self.total_frames = 0
            
            # Resetar variáveis de processamento
            self.processing = False
            self.playing = False
            self.tracked_points = []
            self.displacement_signals = []
            self.filtered_signals = []
            
            # Resetar variáveis de captura de frames
            self.frame_capturer = None
            
            # Resetar variáveis de detecção de pontos
            self.point_detector = None
            self.detection_results = {}
            self.grayscale_video_path = ""
            self.blurred_video_path = ""
            self.tracking_videos_created = False
            
            # Resetar variáveis de features
            self.features = None
            
            # Desabilitar botões que dependem de dados
            self.play_button.config(state='disabled')
            self.stop_button.config(state='disabled')
            self.process_button.config(state='disabled')
            self.wavelet_button.config(state='disabled')
            self.fft_button.config(state='disabled')
            self.capture_button.config(state='disabled')
            self.detect_button.config(state='disabled')
            
            # Limpar canvas de vídeo
            if hasattr(self, 'video_canvas'):
                self.video_canvas.delete("all")
                self.video_canvas.create_text(
                    320, 240, 
                    text="Vídeo não carregado", 
                    fill="white", 
                    font=("Arial", 14)
                )
            
            # Limpar gráficos
            if hasattr(self, 'ax'):
                self.ax.clear()
                self.ax.set_title("Gráficos em Tempo Real")
                self.ax.set_xlabel("Tempo")
                self.ax.set_ylabel("Amplitude")
                if hasattr(self, 'canvas'):
                    self.canvas.draw()
            
            self.log_message("🔄 Interface resetada para estado inicial")
            
        except Exception as e:
            self.log_message(f"⚠️ Erro ao resetar interface: {str(e)}")

    def analyze_wavelet(self):
        """Análise Wavelet (função placeholder)"""
        self.log_message("🔧 Função analyze_wavelet - Implementar análise wavelet")
        self.status.set("Função analyze_wavelet - Implementar análise wavelet")

    def analyze_fft(self):
        """Análise FFT (função placeholder)"""
        self.log_message("🔧 Função analyze_fft - Implementar análise FFT")
        self.status.set("Função analyze_fft - Implementar análise FFT")

    def capture_frames(self):
        """Captura todos os frames do vídeo carregado."""
        try:
            if self.cap is None or not self.cap.isOpened():
                self.log_message("❌ Nenhum vídeo carregado para capturar frames.")
                self.status.set("Nenhum vídeo carregado")
                return

            if self.processing:
                self.log_message("⚠️ Processamento já em andamento")
                return

            self.processing = True
            self.log_message("🎬 Iniciando captura de frames...")
            self.status.set("Capturando frames...")

            # Criar capturador de frames
            self.frame_capturer = FrameCapturer(self.video_path, "frames_capturados")
            self.frame_capturer.set_callbacks(
                progress_callback=self._update_progress,
                log_callback=self.log_message
            )

            # Executar captura em thread separada
            capture_thread = threading.Thread(target=self._capture_frames_thread, daemon=True)
            capture_thread.start()

        except Exception as e:
            self.processing = False
            self.log_message(f"❌ Erro ao iniciar captura de frames: {str(e)}")
            self.status.set("Erro ao iniciar captura")
            messagebox.showerror("Erro", f"Erro ao iniciar captura de frames:\n{str(e)}")

    def _capture_frames_thread(self):
        """Thread para captura de frames"""
        try:
            # Carregar vídeo
            if not self.frame_capturer.load_video():
                self.master.after(0, self._capture_failed, "Erro ao carregar vídeo no capturador")
                return

            # Capturar frames
            if not self.frame_capturer.capture_frames(apply_blur=True, blur_kernel=(5, 5)):
                self.master.after(0, self._capture_failed, "Erro durante captura de frames")
                return

            # Salvar frames
            if not self.frame_capturer.save_frames(save_original=True, save_gray=True, save_blurred=True):
                self.master.after(0, self._capture_failed, "Erro ao salvar frames")
                return

            # Sucesso
            frame_info = self.frame_capturer.get_frame_info()
            self.master.after(0, self._capture_success, frame_info)

        except Exception as e:
            self.master.after(0, self._capture_failed, str(e))

    def _capture_success(self, frame_info):
        """Chamado quando a captura é bem-sucedida"""
        try:
            self.processing = False
            self.log_message("✅ Captura de frames concluída com sucesso!")
            self.log_message(f"📊 Estatísticas da captura:")
            self.log_message(f"   • Frames originais: {frame_info['total_frames']}")
            self.log_message(f"   • Frames em grayscale: {frame_info['gray_frames']}")
            self.log_message(f"   • Frames suavizados: {frame_info['blurred_frames']}")
            self.log_message(f"   • Diretório: frames_capturados/")
            
            self.status.set(f"Captura concluída: {frame_info['total_frames']} frames")
            self.progress_var.set(100.0)
            
            messagebox.showinfo("Sucesso", 
                              f"Captura de frames concluída com sucesso!\n\n"
                              f"📊 Frames processados: {frame_info['total_frames']}\n"
                              f"📁 Salvo em: frames_capturados/\n\n"
                              f"Os frames foram salvos em:\n"
                              f"• original/: Frames originais\n"
                              f"• grayscale/: Frames em escala de cinza\n"
                              f"• blurred/: Frames suavizados")

        except Exception as e:
            self.log_message(f"❌ Erro ao finalizar captura: {str(e)}")

    def _capture_failed(self, error_msg):
        """Chamado quando a captura falha"""
        try:
            self.processing = False
            self.log_message(f"❌ Falha na captura de frames: {error_msg}")
            self.status.set("Falha na captura de frames")
            self.progress_var.set(0.0)
            
            messagebox.showerror("Erro", f"Falha na captura de frames:\n{error_msg}")

        except Exception as e:
            self.log_message(f"❌ Erro ao processar falha: {str(e)}")

    def _update_progress(self, value):
        """Atualiza a barra de progresso na interface"""
        try:
            self.progress_var.set(value)
            self.master.update_idletasks()
        except:
            pass

    def log_message(self, message):
        """Adiciona mensagem ao log"""
        try:
            self.result_text.insert(tk.END, f"{message}\n")
            self.result_text.see(tk.END)
            self.master.update()
        except:
            pass

    def detect_and_track_points(self):
        """Detecta e rastreia pontos de interesse nos frames capturados."""
        try:
            # Verificar se os frames foram capturados
            grayscale_dir = "frames_capturados/grayscale"
            blurred_dir = "frames_capturados/blurred"
            
            if not os.path.exists(grayscale_dir) or not os.path.exists(blurred_dir):
                self.log_message("❌ Frames não capturados. Execute 'Capturar Frames' primeiro.")
                self.status.set("Frames não capturados")
                messagebox.showwarning("Aviso", "Frames não capturados.\nExecute 'Capturar Frames' primeiro.")
                return

            if self.processing:
                self.log_message("⚠️ Processamento já em andamento")
                return

            self.processing = True
            self.log_message("🎯 Iniciando detecção e rastreamento de pontos...")
            self.status.set("Detectando e rastreando pontos...")

            # Criar detector de pontos
            self.point_detector = PointDetector("frames_capturados", "resultados_rastreamento")
            self.point_detector.set_callbacks(
                progress_callback=self._update_progress,
                log_callback=self.log_message,
                completion_callback=self._detection_completed
            )

            # Executar detecção e rastreamento em thread separada
            detection_thread = threading.Thread(target=self._detect_and_track_points_thread, daemon=True)
            detection_thread.start()

        except Exception as e:
            self.processing = False
            self.log_message(f"❌ Erro ao iniciar detecção e rastreamento: {str(e)}")
            self.status.set("Erro na detecção de pontos")
            messagebox.showerror("Erro", f"Erro ao iniciar detecção e rastreamento:\n{str(e)}")

    def _detect_and_track_points_thread(self):
        """Thread para detecção e rastreamento de pontos"""
        try:
            # Executar detecção e rastreamento
            result = self.point_detector.process_detection_and_tracking()
            
            # O callback será chamado automaticamente
            if not result.get('success', False):
                self.master.after(0, self._detection_failed, result.get('error', 'Erro desconhecido'))

        except Exception as e:
            self.master.after(0, self._detection_failed, str(e))

    def _detection_completed(self, result):
        """Chamado quando a detecção e rastreamento é concluída"""
        try:
            self.processing = False
            
            if result.get('success', False):
                self.detection_results = result
                self.grayscale_video_path = result.get('grayscale_video', '')
                self.blurred_video_path = result.get('blurred_video', '')
                self.tracking_videos_created = True
                
                self.log_message("✅ Detecção e rastreamento de pontos concluído com sucesso!")
                self.log_message(f"📊 Estatísticas da detecção:")
                self.log_message(f"   • Pontos grayscale: {result.get('grayscale_points', 0)}")
                self.log_message(f"   • Pontos blurred: {result.get('blurred_points', 0)}")
                self.log_message(f"   • Tracks grayscale: {result.get('grayscale_tracks', 0)}")
                self.log_message(f"   • Tracks blurred: {result.get('blurred_tracks', 0)}")
                
                self.status.set(f"Detecção concluída: {result.get('grayscale_points', 0) + result.get('blurred_points', 0)} pontos")
                self.progress_var.set(100.0)
                
                # Mostrar opções de vídeo
                self._show_tracking_videos()
                
            else:
                error_msg = result.get('error', 'Erro desconhecido')
                self.log_message(f"❌ Falha na detecção e rastreamento: {error_msg}")
                self.status.set("Falha na detecção de pontos")
                self.progress_var.set(0.0)
                
                messagebox.showerror("Erro", f"Falha na detecção e rastreamento:\n{error_msg}")

        except Exception as e:
            self.log_message(f"❌ Erro ao finalizar detecção: {str(e)}")

    def _detection_failed(self, error_msg):
        """Chamado quando a detecção e rastreamento falha"""
        try:
            self.processing = False
            self.log_message(f"❌ Falha na detecção e rastreamento: {error_msg}")
            self.status.set("Falha na detecção de pontos")
            self.progress_var.set(0.0)
            
            messagebox.showerror("Erro", f"Falha na detecção e rastreamento:\n{error_msg}")

        except Exception as e:
            self.log_message(f"❌ Erro ao processar falha: {str(e)}")

    def _show_tracking_videos(self):
        """Mostra os vídeos de rastreamento criados"""
        try:
            if not self.tracking_videos_created:
                return
            
            # Criar janela para mostrar os vídeos
            video_window = tk.Toplevel(self.master)
            video_window.title("Vídeos de Rastreamento - Escolha sua Preferência")
            video_window.geometry("800x600")
            video_window.resizable(True, True)
            
            # Centralizar janela
            video_window.transient(self.master)
            video_window.grab_set()
            
            # Frame principal
            main_frame = ttk.Frame(video_window, padding=20)
            main_frame.pack(fill=tk.BOTH, expand=True)
            
            # Título
            title_label = ttk.Label(main_frame, text="Vídeos de Rastreamento Criados", 
                                   font=("Arial", 14, "bold"))
            title_label.pack(pady=(0, 20))
            
            # Frame para os vídeos
            videos_frame = ttk.Frame(main_frame)
            videos_frame.pack(fill=tk.BOTH, expand=True)
            
            # Vídeo Grayscale
            if self.grayscale_video_path and os.path.exists(self.grayscale_video_path):
                grayscale_frame = ttk.LabelFrame(videos_frame, text="🎬 Rastreamento Grayscale", padding=10)
                grayscale_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
                
                grayscale_info = ttk.Label(grayscale_frame, 
                    text=f"Pontos detectados: {self.detection_results.get('grayscale_points', 0)}\n"
                         f"Tracks processados: {self.detection_results.get('grayscale_tracks', 0)}\n\n"
                         "✅ Vantagens:\n"
                         "• Detalhes preservados\n"
                         "• Maior precisão\n"
                         "• Melhor para análise\n\n"
                         "⚠️ Considerações:\n"
                         "• Pode ter mais ruído\n"
                         "• Processamento mais intensivo",
                    justify=tk.LEFT)
                grayscale_info.pack(pady=10)
                
                grayscale_button = ttk.Button(grayscale_frame, text="🎥 Reproduzir Grayscale", 
                                            command=lambda: self._play_video(self.grayscale_video_path))
                grayscale_button.pack(pady=10)
            
            # Vídeo Blurred
            if self.blurred_video_path and os.path.exists(self.blurred_video_path):
                blurred_frame = ttk.LabelFrame(videos_frame, text="🎬 Rastreamento Blurred", padding=10)
                blurred_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
                
                blurred_info = ttk.Label(blurred_frame, 
                    text=f"Pontos detectados: {self.detection_results.get('blurred_points', 0)}\n"
                         f"Tracks processados: {self.detection_results.get('blurred_tracks', 0)}\n\n"
                         "✅ Vantagens:\n"
                         "• Menos ruído\n"
                         "• Rastreamento mais suave\n"
                         "• Melhor estabilidade\n\n"
                         "⚠️ Considerações:\n"
                         "• Detalhes reduzidos\n"
                         "• Pode perder precisão",
                    justify=tk.LEFT)
                blurred_info.pack(pady=10)
                
                blurred_button = ttk.Button(blurred_frame, text="🎥 Reproduzir Blurred", 
                                          command=lambda: self._play_video(self.blurred_video_path))
                blurred_button.pack(pady=10)
            
            # Botão fechar
            close_button = ttk.Button(main_frame, text="Fechar", command=video_window.destroy)
            close_button.pack(pady=(20, 0))
            
        except Exception as e:
            self.log_message(f"❌ Erro ao mostrar vídeos: {str(e)}")

    def _play_video(self, video_path):
        """Reproduz um vídeo específico"""
        try:
            if not os.path.exists(video_path):
                messagebox.showerror("Erro", f"Vídeo não encontrado:\n{video_path}")
                return
            
            # Usar o player padrão do sistema
            import subprocess
            import platform
            
            if platform.system() == "Windows":
                os.startfile(video_path)
            elif platform.system() == "Darwin":  # macOS
                subprocess.run(["open", video_path])
            else:  # Linux
                subprocess.run(["xdg-open", video_path])
                
            self.log_message(f"🎥 Reproduzindo vídeo: {os.path.basename(video_path)}")
            
        except Exception as e:
            self.log_message(f"❌ Erro ao reproduzir vídeo: {str(e)}")
            messagebox.showerror("Erro", f"Erro ao reproduzir vídeo:\n{str(e)}")

def main():
    try:
        root = tk.Tk()
        app = TesteProcessamentoApp(root)
        root.mainloop()
    except Exception as e:
        print(f"Erro ao iniciar aplicação: {e}")

if __name__ == '__main__':
    main()
