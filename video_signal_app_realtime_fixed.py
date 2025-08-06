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

class ToolTip:
    """Classe para criar tooltips que aparecem ao passar o mouse"""
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip = None
        self.widget.bind('<Enter>', self.show_tooltip)
        self.widget.bind('<Leave>', self.hide_tooltip)
    
    def show_tooltip(self, event=None):
        x, y, _, _ = self.widget.bbox("insert")
        x += self.widget.winfo_rootx() + 25
        y += self.widget.winfo_rooty() + 20
        
        self.tooltip = tk.Toplevel(self.widget)
        self.tooltip.wm_overrideredirect(True)
        self.tooltip.wm_geometry(f"+{x}+{y}")
        
        label = tk.Label(self.tooltip, text=self.text, 
                        justify=tk.LEFT, background="#ffffe0", 
                        relief=tk.SOLID, borderwidth=1,
                        font=("Arial", 8, "normal"))
        label.pack()
    
    def hide_tooltip(self, event=None):
        if self.tooltip:
            self.tooltip.destroy()
            self.tooltip = None

class VideoSignalAppRealtime:
    def __init__(self, master):
        self.master = master
        self.master.title("Extração de Sinais com Rastreamento em Tempo Real")
        self.master.geometry("1200x800")

        self.video_path = ""
        self.cap = None
        self.tracked_points = []
        self.displacement_signals = []
        self.filtered_signals = []
        self.result_dir = "resultados_realtime"
        self.processing = False
        self.playing = False
        self.current_frame = 0
        self.total_frames = 0
        self.features = None
        self.lk_params = dict(winSize=(15, 15), maxLevel=2,
                            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

        self.build_gui()

    def build_gui(self):
        # Frame principal
        main_frame = ttk.Frame(self.master)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Título
        title_label = ttk.Label(main_frame, text="Rastreamento de Pontos em Tempo Real", 
                               font=("Arial", 14, "bold"))
        title_label.pack(pady=10)

        # Frame superior para controles
        control_frame = ttk.LabelFrame(main_frame, text="Controles", padding=10)
        control_frame.pack(fill=tk.X, pady=5)

        # Botões principais
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X)

        self.load_button = ttk.Button(button_frame, text="Carregar Vídeo", command=self.load_video)
        self.load_button.pack(side=tk.LEFT, padx=5)
        ToolTip(self.load_button, 
                "Carrega um arquivo de vídeo para análise.\n\n"
                "✅ Vantagens:\n"
                "• Suporta múltiplos formatos (MP4, AVI, MOV, MKV)\n"
                "• Detecção automática de parâmetros do vídeo\n"
                "• Interface intuitiva de seleção de arquivo\n\n"
                "⚠️ Limitações:\n"
                "• Arquivos muito grandes podem demorar para carregar\n"
                "• Alguns codecs podem não ser suportados")

        self.play_button = ttk.Button(button_frame, text="▶ Reproduzir", command=self.play_video)
        self.play_button.pack(side=tk.LEFT, padx=5)
        ToolTip(self.play_button,
                "Inicia a reprodução do vídeo com rastreamento em tempo real.\n\n"
                "✅ Vantagens:\n"
                "• Visualização em tempo real dos pontos rastreados\n"
                "• Controle de FPS ajustável\n"
                "• Gráficos de deslocamento atualizados dinamicamente\n"
                "• Pode ser pausado e retomado\n\n"
                "⚠️ Limitações:\n"
                "• Consome mais recursos do sistema\n"
                "• Pode ser lento em vídeos de alta resolução\n"
                "• Depende da qualidade dos pontos detectados")

        self.pause_button = ttk.Button(button_frame, text="⏸ Pausar", command=self.pause_video)
        self.pause_button.pack(side=tk.LEFT, padx=5)
        ToolTip(self.pause_button,
                "Pausa a reprodução do vídeo.\n\n"
                "✅ Vantagens:\n"
                "• Permite análise detalhada de frames específicos\n"
                "• Economiza recursos do sistema\n"
                "• Pode ser retomada a qualquer momento\n\n"
                "⚠️ Limitações:\n"
                "• Interrompe o fluxo de rastreamento\n"
                "• Dados parciais podem ser perdidos")

        self.stop_button = ttk.Button(button_frame, text="⏹ Parar", command=self.stop_video)
        self.stop_button.pack(side=tk.LEFT, padx=5)
        ToolTip(self.stop_button,
                "Para a reprodução e volta ao início do vídeo.\n\n"
                "✅ Vantagens:\n"
                "• Reinicia completamente o processo\n"
                "• Limpa dados de rastreamento anteriores\n"
                "• Permite nova análise do zero\n\n"
                "⚠️ Limitações:\n"
                "• Perde todos os dados de rastreamento\n"
                "• Precisa detectar pontos novamente")

        self.process_button = ttk.Button(button_frame, text="Processar Completo", command=self.process_complete)
        self.process_button.pack(side=tk.LEFT, padx=5)
        ToolTip(self.process_button,
                "Processa o vídeo completo e salva os resultados.\n\n"
                "✅ Vantagens:\n"
                "• Análise completa de todos os frames\n"
                "• Salva dados de deslocamento em CSV\n"
                "• Habilita análises wavelet e FFT\n"
                "• Processamento em background\n\n"
                "⚠️ Limitações:\n"
                "• Pode demorar para vídeos longos\n"
                "• Consome memória significativa\n"
                "• Pode parar se pontos forem perdidos")

        self.reset_button = ttk.Button(button_frame, text="🔄 Reiniciar", command=self.reset_process)
        self.reset_button.pack(side=tk.LEFT, padx=5)
        ToolTip(self.reset_button,
                "Reinicia completamente o processo, apagando todos os dados.\n\n"
                "✅ Vantagens:\n"
                "• Limpa completamente todos os dados\n"
                "• Remove arquivos de resultados anteriores\n"
                "• Permite começar do zero\n"
                "• Confirmação de segurança\n\n"
                "⚠️ Limitações:\n"
                "• Ação irreversível\n"
                "• Perde todos os resultados salvos\n"
                "• Precisa reprocessar vídeo")

        # Separador visual
        separator1 = ttk.Separator(button_frame, orient='vertical')
        separator1.pack(side=tk.LEFT, fill='y', padx=10, pady=5)

        # Botões de análise avançada
        self.wavelet_button = ttk.Button(button_frame, text="🌊 Análise Wavelet", command=self.analyze_wavelet)
        self.wavelet_button.pack(side=tk.LEFT, padx=5)
        ToolTip(self.wavelet_button,
                "Executa análise wavelet completa dos sinais de deslocamento.\n\n"
                "✅ Vantagens:\n"
                "• Análise de frequência temporal\n"
                "• Detecção de padrões e eventos\n"
                "• Gera vídeos das formas modais\n"
                "• Cria GIFs animados\n"
                "• Organiza resultados por ponto\n\n"
                "⚠️ Limitações:\n"
                "• Requer dados de deslocamento prévios\n"
                "• Pode demorar para processar\n"
                "• Consome espaço em disco")

        self.fft_button = ttk.Button(button_frame, text="📊 Análise FFT", command=self.analyze_fft)
        self.fft_button.pack(side=tk.LEFT, padx=5)
        ToolTip(self.fft_button,
                "Executa análise FFT (Transformada de Fourier Rápida).\n\n"
                "✅ Vantagens:\n"
                "• Análise de frequência no domínio espectral\n"
                "• Identificação de frequências dominantes\n"
                "• Filtros de frequência\n"
                "• Espectrogramas\n\n"
                "⚠️ Limitações:\n"
                "• Funcionalidade em desenvolvimento\n"
                "• Requer dados de deslocamento\n"
                "• Análise limitada a sinais estacionários")

        # Botão para testar detecção científica
        self.test_detection_button = ttk.Button(button_frame, text="🔬 Testar Detecção", command=self.test_scientific_detection)
        self.test_detection_button.pack(side=tk.LEFT, padx=5)
        ToolTip(self.test_detection_button,
                "Testa a detecção científica em um frame específico.\n\n"
                "✅ Vantagens:\n"
                "• Análise detalhada de um frame\n"
                "• Estatísticas de qualidade dos pontos\n"
                "• Comparação de métodos de detecção\n"
                "• Ajuste fino de parâmetros\n\n"
                "⚠️ Limitações:\n"
                "• Análise limitada a um frame\n"
                "• Não considera movimento temporal\n"
                "• Requer vídeo carregado")

        # Frame para parâmetros
        param_frame = ttk.LabelFrame(main_frame, text="Parâmetros de Rastreamento", padding=10)
        param_frame.pack(fill=tk.X, pady=5)

        # Parâmetros de detecção
        detection_frame = ttk.Frame(param_frame)
        detection_frame.pack(fill=tk.X, pady=5)

        ttk.Label(detection_frame, text="Máx. Pontos:").grid(row=0, column=0, padx=5)
        self.max_points_var = tk.IntVar(value=20)
        self.max_points_entry = ttk.Entry(detection_frame, textvariable=self.max_points_var, width=10)
        self.max_points_entry.grid(row=0, column=1, padx=5)
        ToolTip(self.max_points_entry,
                "Número máximo de pontos a serem detectados e rastreados.\n\n"
                "✅ Vantagens:\n"
                "• Controla a densidade de pontos\n"
                "• Ajusta performance do processamento\n"
                "• Evita sobrecarga de dados\n\n"
                "⚠️ Limitações:\n"
                "• Poucos pontos podem perder detalhes\n"
                "• Muitos pontos podem causar ruído\n"
                "• Afeta qualidade do rastreamento")

        ttk.Label(detection_frame, text="Qualidade:").grid(row=0, column=2, padx=5)
        self.quality_var = tk.DoubleVar(value=0.01)
        self.quality_entry = ttk.Entry(detection_frame, textvariable=self.quality_var, width=10)
        self.quality_entry.grid(row=0, column=3, padx=5)
        ToolTip(self.quality_entry,
                "Threshold de qualidade para detecção de pontos (0.0 a 1.0).\n\n"
                "✅ Vantagens:\n"
                "• Controla a qualidade dos pontos detectados\n"
                "• Filtra pontos ruins automaticamente\n"
                "• Melhora precisão do rastreamento\n\n"
                "⚠️ Limitações:\n"
                "• Valores muito altos podem detectar poucos pontos\n"
                "• Valores muito baixos podem incluir ruído\n"
                "• Requer ajuste manual para cada vídeo")

        ttk.Label(detection_frame, text="FPS:").grid(row=0, column=4, padx=5)
        self.fps_var = tk.IntVar(value=10)
        self.fps_entry = ttk.Entry(detection_frame, textvariable=self.fps_var, width=10)
        self.fps_entry.grid(row=0, column=5, padx=5)
        ToolTip(self.fps_entry,
                "Taxa de quadros por segundo para reprodução.\n\n"
                "✅ Vantagens:\n"
                "• Controla velocidade de reprodução\n"
                "• Ajusta performance da interface\n"
                "• Permite análise em diferentes velocidades\n\n"
                "⚠️ Limitações:\n"
                "• FPS muito alto pode causar lag\n"
                "• FPS muito baixo pode perder detalhes\n"
                "• Depende da capacidade do sistema")

        # Parâmetros avançados de detecção científica
        advanced_detection_frame = ttk.Frame(param_frame)
        advanced_detection_frame.pack(fill=tk.X, pady=5)

        ttk.Label(advanced_detection_frame, text="🔬 Parâmetros Científicos:").grid(row=0, column=0, columnspan=2, sticky='w', padx=5, pady=2)

        # Threshold de qualidade
        ttk.Label(advanced_detection_frame, text="Threshold Qualidade:").grid(row=1, column=0, padx=5)
        self.quality_threshold_var = tk.DoubleVar(value=100.0)
        self.quality_threshold_entry = ttk.Entry(advanced_detection_frame, textvariable=self.quality_threshold_var, width=10)
        self.quality_threshold_entry.grid(row=1, column=1, padx=5)
        ToolTip(self.quality_threshold_entry,
                "Threshold para validação de qualidade local dos pontos.\n\n"
                "✅ Vantagens:\n"
                "• Filtra pontos com baixa variância\n"
                "• Melhora robustez da detecção\n"
                "• Ajusta sensibilidade científica\n\n"
                "⚠️ Limitações:\n"
                "• Requer conhecimento técnico\n"
                "• Pode ser muito restritivo\n"
                "• Afeta número final de pontos")

        # Distância mínima entre pontos
        ttk.Label(advanced_detection_frame, text="Dist. Mínima:").grid(row=1, column=2, padx=5)
        self.min_distance_var = tk.IntVar(value=10)
        self.min_distance_entry = ttk.Entry(advanced_detection_frame, textvariable=self.min_distance_var, width=10)
        self.min_distance_entry.grid(row=1, column=3, padx=5)
        ToolTip(self.min_distance_entry,
                "Distância mínima entre pontos para evitar duplicatas.\n\n"
                "✅ Vantagens:\n"
                "• Evita pontos muito próximos\n"
                "• Melhora distribuição espacial\n"
                "• Reduz redundância de dados\n\n"
                "⚠️ Limitações:\n"
                "• Pode perder pontos importantes\n"
                "• Afeta densidade de cobertura\n"
                "• Requer ajuste para cada vídeo")

        # Tamanho da janela de análise
        ttk.Label(advanced_detection_frame, text="Janela Análise:").grid(row=1, column=4, padx=5)
        self.window_size_var = tk.IntVar(value=15)
        self.window_size_entry = ttk.Entry(advanced_detection_frame, textvariable=self.window_size_var, width=10)
        self.window_size_entry.grid(row=1, column=5, padx=5)
        ToolTip(self.window_size_entry,
                "Tamanho da janela para análise local de qualidade.\n\n"
                "✅ Vantagens:\n"
                "• Controla área de análise local\n"
                "• Ajusta sensibilidade da validação\n"
                "• Melhora precisão da detecção\n\n"
                "⚠️ Limitações:\n"
                "• Janelas muito pequenas podem ser ruidosas\n"
                "• Janelas muito grandes podem perder detalhes\n"
                "• Afeta performance do processamento")

        # Métodos de detecção
        methods_frame = ttk.Frame(param_frame)
        methods_frame.pack(fill=tk.X, pady=5)

        # Título com explicação sobre seleção múltipla
        methods_title_frame = ttk.Frame(methods_frame)
        methods_title_frame.pack(fill=tk.X, padx=5, pady=2)
        
        methods_label = ttk.Label(methods_title_frame, text="🎯 Métodos de Detecção:")
        methods_label.pack(side=tk.LEFT)
        
        # Botão de ajuda para explicar seleção múltipla
        help_button = ttk.Button(methods_title_frame, text="❓", width=3, 
                                command=self.show_detection_help)
        help_button.pack(side=tk.RIGHT, padx=5)
        ToolTip(help_button,
                "Clique para ver explicação sobre como funciona a seleção múltipla de métodos.\n\n"
                "📋 Como funciona:\n"
                "• Você pode selecionar 1 ou mais métodos\n"
                "• Todos os métodos selecionados são executados\n"
                "• Os pontos de todos os métodos são combinados\n"
                "• Duplicatas são removidas automaticamente\n"
                "• Os melhores pontos são selecionados\n\n"
                "💡 Recomendações:\n"
                "• Para velocidade: use apenas Shi-Tomasi\n"
                "• Para precisão: use Harris + Shi-Tomasi\n"
                "• Para robustez: use SIFT + ORB\n"
                "• Para máxima qualidade: use todos")

        methods_check_frame = ttk.Frame(methods_frame)
        methods_check_frame.pack(fill=tk.X, padx=5)

        # Variáveis para métodos
        self.use_harris_var = tk.BooleanVar(value=True)
        self.use_shi_tomasi_var = tk.BooleanVar(value=True)
        self.use_sift_var = tk.BooleanVar(value=True)
        self.use_surf_var = tk.BooleanVar(value=False)  # SURF pode não estar disponível
        self.use_orb_var = tk.BooleanVar(value=True)

        # Checkboxes para métodos
        harris_cb = ttk.Checkbutton(methods_check_frame, text="Harris", variable=self.use_harris_var)
        harris_cb.pack(side=tk.LEFT, padx=5)
        ToolTip(harris_cb,
                "Harris Corner Detection - Método clássico para detecção de cantos.\n\n"
                "✅ Vantagens:\n"
                "• Método clássico e bem estabelecido\n"
                "• Boa detecção de cantos\n"
                "• Computacionalmente eficiente\n\n"
                "⚠️ Limitações:\n"
                "• Sensível a ruído\n"
                "• Pode detectar muitos pontos falsos\n"
                "• Não é invariante a escala")

        shi_tomasi_cb = ttk.Checkbutton(methods_check_frame, text="Shi-Tomasi", variable=self.use_shi_tomasi_var)
        shi_tomasi_cb.pack(side=tk.LEFT, padx=5)
        ToolTip(shi_tomasi_cb,
                "Shi-Tomasi (Good Features to Track) - Otimizado para rastreamento.\n\n"
                "✅ Vantagens:\n"
                "• Específico para rastreamento\n"
                "• Menos pontos falsos que Harris\n"
                "• Boa performance em tempo real\n\n"
                "⚠️ Limitações:\n"
                "• Pode detectar poucos pontos\n"
                "• Sensível a parâmetros\n"
                "• Não é invariante a rotação")

        sift_cb = ttk.Checkbutton(methods_check_frame, text="SIFT", variable=self.use_sift_var)
        sift_cb.pack(side=tk.LEFT, padx=5)
        ToolTip(sift_cb,
                "SIFT (Scale-Invariant Feature Transform) - Invariante a escala.\n\n"
                "✅ Vantagens:\n"
                "• Invariante a escala e rotação\n"
                "• Muito robusto\n"
                "• Boa detecção de características\n\n"
                "⚠️ Limitações:\n"
                "• Computacionalmente intensivo\n"
                "• Pode ser lento\n"
                "• Patenteado (licenciamento)")

        surf_cb = ttk.Checkbutton(methods_check_frame, text="SURF", variable=self.use_surf_var)
        surf_cb.pack(side=tk.LEFT, padx=5)
        ToolTip(surf_cb,
                "SURF (Speeded Up Robust Features) - Versão acelerada do SIFT.\n\n"
                "✅ Vantagens:\n"
                "• Mais rápido que SIFT\n"
                "• Mantém robustez\n"
                "• Boa performance\n\n"
                "⚠️ Limitações:\n"
                "• Pode não estar disponível\n"
                "• Menos preciso que SIFT\n"
                "• Patenteado")

        orb_cb = ttk.Checkbutton(methods_check_frame, text="ORB", variable=self.use_orb_var)
        orb_cb.pack(side=tk.LEFT, padx=5)
        ToolTip(orb_cb,
                "ORB (Oriented FAST and Rotated BRIEF) - Rápido e eficiente.\n\n"
                "✅ Vantagens:\n"
                "• Muito rápido\n"
                "• Open source\n"
                "• Boa performance em tempo real\n\n"
                "⚠️ Limitações:\n"
                "• Menos robusto que SIFT\n"
                "• Pode ser menos preciso\n"
                "• Sensível a mudanças de iluminação")

        # Controles de reprodução
        playback_frame = ttk.Frame(param_frame)
        playback_frame.pack(fill=tk.X, pady=5)

        ttk.Label(playback_frame, text="Frame:").pack(side=tk.LEFT, padx=5)
        self.frame_var = tk.StringVar(value="0")
        self.frame_label = ttk.Label(playback_frame, textvariable=self.frame_var)
        self.frame_label.pack(side=tk.LEFT, padx=5)
        ToolTip(self.frame_label,
                "Frame atual sendo processado.\n\n"
                "✅ Vantagens:\n"
                "• Mostra progresso em tempo real\n"
                "• Permite navegação precisa\n"
                "• Útil para debug\n\n"
                "⚠️ Limitações:\n"
                "• Pode não ser preciso em todos os vídeos\n"
                "• Depende da qualidade do arquivo")

        ttk.Label(playback_frame, text="/").pack(side=tk.LEFT, padx=2)
        self.total_frame_var = tk.StringVar(value="0")
        self.total_frame_label = ttk.Label(playback_frame, textvariable=self.total_frame_var)
        self.total_frame_label.pack(side=tk.LEFT, padx=5)
        ToolTip(self.total_frame_label,
                "Total de frames no vídeo.\n\n"
                "✅ Vantagens:\n"
                "• Mostra duração do vídeo\n"
                "• Permite cálculo de progresso\n"
                "• Útil para planejamento\n\n"
                "⚠️ Limitações:\n"
                "• Pode não ser preciso em todos os formatos\n"
                "• Depende da qualidade do arquivo")

        # Barra de progresso
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(main_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=5)
        ToolTip(self.progress_bar,
                "Barra de progresso do processamento.\n\n"
                "✅ Vantagens:\n"
                "• Feedback visual do progresso\n"
                "• Permite estimar tempo restante\n"
                "• Indica se o sistema está funcionando\n\n"
                "⚠️ Limitações:\n"
                "• Pode não ser linear\n"
                "• Depende da complexidade do vídeo")

        # Status
        self.status = tk.StringVar()
        self.status_label = ttk.Label(main_frame, textvariable=self.status, foreground="blue")
        self.status_label.pack(pady=5)
        ToolTip(self.status_label,
                "Status atual do sistema.\n\n"
                "✅ Vantagens:\n"
                "• Informações em tempo real\n"
                "• Feedback sobre operações\n"
                "• Útil para debug\n\n"
                "⚠️ Limitações:\n"
                "• Pode ser muito técnico\n"
                "• Texto pode ser cortado")

        # Frame para vídeo e gráficos
        display_frame = ttk.Frame(main_frame)
        display_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        # Frame para vídeo
        video_frame = ttk.LabelFrame(display_frame, text="Vídeo com Rastreamento", padding=10)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        # Canvas para vídeo
        self.video_canvas = tk.Canvas(video_frame, bg='black', width=640, height=480)
        self.video_canvas.pack(fill=tk.BOTH, expand=True)
        ToolTip(self.video_canvas,
                "Área de exibição do vídeo com pontos rastreados.\n\n"
                "✅ Vantagens:\n"
                "• Visualização em tempo real\n"
                "• Mostra pontos e trajetórias\n"
                "• Interface intuitiva\n\n"
                "⚠️ Limitações:\n"
                "• Pode ser lento para vídeos grandes\n"
                "• Consome recursos gráficos\n"
                "• Depende da resolução do vídeo")

        # Frame para gráficos
        graph_frame = ttk.LabelFrame(display_frame, text="Gráficos em Tempo Real", padding=10)
        graph_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        # Criar gráfico em tempo real
        self.fig, self.ax = plt.subplots(figsize=(6, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        ToolTip(self.canvas.get_tk_widget(),
                "Gráfico de deslocamentos em tempo real.\n\n"
                "✅ Vantagens:\n"
                "• Visualização de dados em tempo real\n"
                "• Análise de tendências\n"
                "• Comparação entre pontos\n\n"
                "⚠️ Limitações:\n"
                "• Pode ser lento com muitos pontos\n"
                "• Consome memória\n"
                "• Pode ser difícil de interpretar")

        # Lista de resultados
        result_frame = ttk.LabelFrame(main_frame, text="Log de Rastreamento", padding=10)
        result_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.result_text = tk.Text(result_frame, height=8, wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)
        
        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        ToolTip(self.result_text,
                "Log detalhado de todas as operações.\n\n"
                "✅ Vantagens:\n"
                "• Informações detalhadas\n"
                "• Histórico completo\n"
                "• Útil para debug e análise\n\n"
                "⚠️ Limitações:\n"
                "• Pode ficar muito longo\n"
                "• Informações técnicas\n"
                "• Pode ser difícil de navegar")

        # Desabilitar botões inicialmente
        self.play_button.config(state='disabled')
        self.pause_button.config(state='disabled')
        self.stop_button.config(state='disabled')
        self.process_button.config(state='disabled')
        self.reset_button.config(state='normal')  # Deixar habilitado desde o início
        self.wavelet_button.config(state='disabled')
        self.fft_button.config(state='disabled')
        self.test_detection_button.config(state='disabled')

    def load_video(self):
        try:
            self.video_path = filedialog.askopenfilename(
                filetypes=[("Arquivos de Vídeo", "*.avi *.mp4 *.mov *.mkv")]
            )
            if self.video_path:
                self.cap = cv2.VideoCapture(self.video_path)
                if not self.cap.isOpened():
                    raise Exception("Não foi possível abrir o vídeo")
                
                self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if self.total_frames <= 0:
                    self.total_frames = 1000
                
                self.total_frame_var.set(str(self.total_frames))
                self.current_frame = 0
                self.frame_var.set("0")
                
                # Carregar primeiro frame e detectar pontos
                ret, frame = self.cap.read()
                if ret:
                    self.detect_points(frame)
                    self.display_frame(frame)
                
                self.status.set(f"Vídeo carregado: {os.path.basename(self.video_path)}")
                self.log_message(f"Vídeo carregado: {self.video_path}")
                self.log_message(f"Total de frames: {self.total_frames}")
                
                # Habilitar botões
                self.play_button.config(state='normal')
                self.stop_button.config(state='normal')
                self.process_button.config(state='normal')
                # self.reset_button.config(state='normal')  # Já está habilitado desde o início
                self.wavelet_button.config(state='normal')
                self.fft_button.config(state='normal')
                self.test_detection_button.config(state='normal')
                
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao carregar vídeo: {str(e)}")

    def detect_points(self, frame):
        """
        Detecção científica de pontos de interesse usando múltiplos algoritmos
        Implementa métodos robustos para pesquisa científica
        """
        try:
            self.log_message("🔬 Iniciando detecção científica de pontos de interesse...")
            
            # 1. PRÉ-PROCESSAMENTO AVANÇADO
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Aplicar filtros para melhorar a detecção
            # Filtro Gaussiano para redução de ruído
            gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Equalização de histograma para melhorar contraste
            gray_eq = cv2.equalizeHist(gray_blur)
            
            # Filtro bilateral para preservar bordas
            gray_bilateral = cv2.bilateralFilter(gray_eq, 9, 75, 75)
            
            # 2. MÚLTIPLOS ALGORITMOS DE DETECÇÃO
            
            detected_points = []
            detection_methods = []
            
            # Método 1: Harris Corner Detection (clássico)
            if self.use_harris_var.get():
                harris_points = self._detect_harris_corners(gray_bilateral)
                if harris_points is not None and len(harris_points) > 0:
                    detected_points.extend(harris_points)
                    detection_methods.append("Harris")
                    self.log_message(f"📍 Harris: {len(harris_points)} pontos detectados")
            
            # Método 2: Shi-Tomasi (Good Features to Track)
            if self.use_shi_tomasi_var.get():
                shi_tomasi_points = self._detect_shi_tomasi(gray_bilateral)
                if shi_tomasi_points is not None and len(shi_tomasi_points) > 0:
                    detected_points.extend(shi_tomasi_points)
                    detection_methods.append("Shi-Tomasi")
                    self.log_message(f"📍 Shi-Tomasi: {len(shi_tomasi_points)} pontos detectados")
            
            # Método 3: SIFT (Scale-Invariant Feature Transform)
            if self.use_sift_var.get():
                sift_points = self._detect_sift_features(gray_bilateral)
                if sift_points is not None and len(sift_points) > 0:
                    detected_points.extend(sift_points)
                    detection_methods.append("SIFT")
                    self.log_message(f"📍 SIFT: {len(sift_points)} pontos detectados")
            
            # Método 4: SURF (Speeded Up Robust Features)
            if self.use_surf_var.get():
                surf_points = self._detect_surf_features(gray_bilateral)
                if surf_points is not None and len(surf_points) > 0:
                    detected_points.extend(surf_points)
                    detection_methods.append("SURF")
                    self.log_message(f"📍 SURF: {len(surf_points)} pontos detectados")
            
            # Método 5: ORB (Oriented FAST and Rotated BRIEF)
            if self.use_orb_var.get():
                orb_points = self._detect_orb_features(gray_bilateral)
                if orb_points is not None and len(orb_points) > 0:
                    detected_points.extend(orb_points)
                    detection_methods.append("ORB")
                    self.log_message(f"📍 ORB: {len(orb_points)} pontos detectados")
            
            # 3. FILTRAGEM E VALIDAÇÃO CIENTÍFICA
            
            if len(detected_points) > 0:
                # Converter para array numpy
                points_array = np.array(detected_points, dtype=np.float32)
                
                # Remover duplicatas usando clustering espacial
                filtered_points = self._remove_duplicate_points(points_array)
                
                # Validar qualidade dos pontos
                quality_points = self._validate_point_quality(frame, filtered_points)
                
                # Limitar número de pontos conforme parâmetro
                max_points = self.max_points_var.get()
                if len(quality_points) > max_points:
                    # Selecionar os melhores pontos baseado em critérios científicos
                    quality_points = self._select_best_points(quality_points, max_points)
                
                # 4. ANÁLISE ESTATÍSTICA DOS PONTOS
                self._analyze_point_distribution(quality_points, frame.shape)
                
                # 5. SALVAR PONTOS DETECTADOS
                self.features = quality_points.reshape(-1, 1, 2)
                self.tracked_points = [self.features]
                
                self.log_message(f"✅ Detecção científica concluída!")
                self.log_message(f"📊 Métodos utilizados: {', '.join(detection_methods)}")
                self.log_message(f"🎯 Pontos finais selecionados: {len(quality_points)}")
                self.log_message(f"📈 Qualidade média: {self._calculate_average_quality(quality_points):.3f}")
                
                return True
            else:
                self.log_message("❌ Nenhum ponto detectado pelos algoritmos científicos")
                self.log_message("💡 Sugestões:")
                self.log_message("   • Ajuste os parâmetros de qualidade")
                self.log_message("   • Verifique se o vídeo tem características detectáveis")
                self.log_message("   • Tente aumentar o número máximo de pontos")
                return False
                
        except Exception as e:
            self.log_message(f"❌ Erro na detecção científica: {str(e)}")
            return False
    
    def _detect_harris_corners(self, gray):
        """Detecção de cantos usando algoritmo Harris"""
        try:
            # Detectar cantos Harris
            harris_response = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
            
            # Normalizar resposta
            harris_response = cv2.dilate(harris_response, None)
            
            # Encontrar pontos acima do threshold
            threshold = 0.01 * harris_response.max()
            corner_coords = np.where(harris_response > threshold)
            
            points = []
            for y, x in zip(corner_coords[0], corner_coords[1]):
                points.append([x, y])
            
            return np.array(points, dtype=np.float32) if len(points) > 0 else None
            
        except Exception as e:
            self.log_message(f"⚠️ Erro em Harris: {str(e)}")
            return None
    
    def _detect_shi_tomasi(self, gray):
        """Detecção usando Shi-Tomasi (Good Features to Track)"""
        try:
            max_corners = min(50, self.max_points_var.get())
            quality_level = self.quality_var.get()
            min_distance = 15
            
            corners = cv2.goodFeaturesToTrack(
                gray, 
                maxCorners=max_corners,
                qualityLevel=quality_level,
                minDistance=min_distance,
                blockSize=7
            )
            
            return corners.reshape(-1, 2) if corners is not None else None
            
        except Exception as e:
            self.log_message(f"⚠️ Erro em Shi-Tomasi: {str(e)}")
            return None
    
    def _detect_sift_features(self, gray):
        """Detecção usando SIFT"""
        try:
            # Verificar se SIFT está disponível
            sift = cv2.SIFT_create(nfeatures=100)
            keypoints = sift.detect(gray, None)
            
            points = []
            for kp in keypoints:
                points.append([kp.pt[0], kp.pt[1]])
            
            return np.array(points, dtype=np.float32) if len(points) > 0 else None
            
        except Exception as e:
            self.log_message(f"⚠️ Erro em SIFT: {str(e)}")
            return None
    
    def _detect_surf_features(self, gray):
        """Detecção usando SURF"""
        try:
            # Verificar se SURF está disponível
            surf = cv2.xfeatures2d.SURF_create(hessianThreshold=100)
            keypoints = surf.detect(gray, None)
            
            points = []
            for kp in keypoints:
                points.append([kp.pt[0], kp.pt[1]])
            
            return np.array(points, dtype=np.float32) if len(points) > 0 else None
            
        except Exception as e:
            self.log_message(f"⚠️ Erro em SURF: {str(e)}")
            return None
    
    def _detect_orb_features(self, gray):
        """Detecção usando ORB"""
        try:
            orb = cv2.ORB_create(nfeatures=100)
            keypoints = orb.detect(gray, None)
            
            points = []
            for kp in keypoints:
                points.append([kp.pt[0], kp.pt[1]])
            
            return np.array(points, dtype=np.float32) if len(points) > 0 else None
            
        except Exception as e:
            self.log_message(f"⚠️ Erro em ORB: {str(e)}")
            return None
    
    def _remove_duplicate_points(self, points, distance_threshold=None):
        """Remove pontos duplicados usando clustering espacial"""
        if len(points) == 0:
            return points
        
        # Usar parâmetro da interface ou valor padrão
        if distance_threshold is None:
            distance_threshold = self.min_distance_var.get()
        
        # Calcular matriz de distâncias
        distances = np.zeros((len(points), len(points)))
        for i in range(len(points)):
            for j in range(len(points)):
                distances[i, j] = np.linalg.norm(points[i] - points[j])
        
        # Encontrar grupos de pontos próximos
        unique_points = []
        used_indices = set()
        
        for i in range(len(points)):
            if i in used_indices:
                continue
            
            # Encontrar todos os pontos próximos
            nearby_indices = np.where(distances[i] < distance_threshold)[0]
            
            # Calcular ponto médio do grupo
            group_points = points[nearby_indices]
            mean_point = np.mean(group_points, axis=0)
            unique_points.append(mean_point)
            
            # Marcar como usados
            used_indices.update(nearby_indices)
        
        return np.array(unique_points, dtype=np.float32)
    
    def _validate_point_quality(self, frame, points):
        """Valida a qualidade dos pontos detectados"""
        if len(points) == 0:
            return points
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        
        quality_points = []
        
        for point in points:
            x, y = int(point[0]), int(point[1])
            
            # Verificar se está dentro dos limites
            if x < 0 or x >= width or y < 0 or y >= height:
                continue
            
            # Verificar qualidade local
            if self._check_local_quality(gray, x, y):
                quality_points.append(point)
        
        return np.array(quality_points, dtype=np.float32)
    
    def _check_local_quality(self, gray, x, y, window_size=None):
        """Verifica a qualidade local de um ponto"""
        try:
            # Usar parâmetro da interface ou valor padrão
            if window_size is None:
                window_size = self.window_size_var.get()
            
            height, width = gray.shape
            half_window = window_size // 2
            
            # Definir região de interesse
            x1 = max(0, x - half_window)
            x2 = min(width, x + half_window + 1)
            y1 = max(0, y - half_window)
            y2 = min(height, y + half_window + 1)
            
            if x2 - x1 < 5 or y2 - y1 < 5:
                return False
            
            # Extrair região local
            local_region = gray[y1:y2, x1:x2]
            
            # Usar threshold da interface
            quality_threshold = self.quality_threshold_var.get()
            
            # Calcular métricas de qualidade
            # 1. Variância (textura)
            variance = np.var(local_region)
            if variance < quality_threshold:  # Muito uniforme
                return False
            
            # 2. Gradiente
            grad_x = cv2.Sobel(local_region, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(local_region, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            if np.mean(gradient_magnitude) < 10:  # Pouco gradiente
                return False
            
            # 3. Contraste local
            local_contrast = np.max(local_region) - np.min(local_region)
            if local_contrast < 30:  # Baixo contraste
                return False
            
            return True
            
        except Exception:
            return False
    
    def _select_best_points(self, points, max_points):
        """Seleciona os melhores pontos baseado em critérios científicos"""
        if len(points) <= max_points:
            return points
        
        # Calcular scores de qualidade para cada ponto
        scores = []
        for point in points:
            score = self._calculate_point_score(point)
            scores.append(score)
        
        # Ordenar por score e selecionar os melhores
        sorted_indices = np.argsort(scores)[::-1]  # Ordem decrescente
        best_indices = sorted_indices[:max_points]
        
        return points[best_indices]
    
    def _calculate_point_score(self, point):
        """Calcula um score de qualidade para um ponto"""
        # Score baseado em múltiplos critérios
        score = 0
        
        # 1. Distância do centro (preferir pontos mais centrais)
        center_x, center_y = 320, 240  # Assumindo resolução típica
        distance_from_center = np.linalg.norm(point - np.array([center_x, center_y]))
        center_score = 1.0 / (1.0 + distance_from_center / 100.0)
        score += center_score * 0.3
        
        # 2. Score baseado em posição (evitar bordas)
        x, y = point
        edge_distance = min(x, y, 640-x, 480-y)  # Assumindo resolução típica
        edge_score = edge_distance / 100.0
        score += edge_score * 0.2
        
        # 3. Score aleatório para diversidade
        random_score = np.random.random() * 0.5
        score += random_score
        
        return score
    
    def _analyze_point_distribution(self, points, frame_shape):
        """Analisa a distribuição espacial dos pontos"""
        if len(points) == 0:
            return
        
        height, width = frame_shape[:2]
        
        # Análise de distribuição
        x_coords = points[:, 0]
        y_coords = points[:, 1]
        
        # Estatísticas básicas
        x_mean, x_std = np.mean(x_coords), np.std(x_coords)
        y_mean, y_std = np.mean(y_coords), np.std(y_coords)
        
        # Verificar distribuição
        x_coverage = (np.max(x_coords) - np.min(x_coords)) / width
        y_coverage = (np.max(y_coords) - np.min(y_coords)) / height
        
        self.log_message(f"📊 Análise de Distribuição:")
        self.log_message(f"   • Centro X: {x_mean:.1f} ± {x_std:.1f}")
        self.log_message(f"   • Centro Y: {y_mean:.1f} ± {y_std:.1f}")
        self.log_message(f"   • Cobertura X: {x_coverage:.2%}")
        self.log_message(f"   • Cobertura Y: {y_coverage:.2%}")
        
        # Alertas se distribuição for pobre
        if x_coverage < 0.3 or y_coverage < 0.3:
            self.log_message("⚠️ Distribuição espacial limitada - considere ajustar parâmetros")
    
    def _calculate_average_quality(self, points):
        """Calcula a qualidade média dos pontos"""
        if len(points) == 0:
            return 0.0
        
        qualities = []
        for point in points:
            quality = self._calculate_point_score(point)
            qualities.append(quality)
        
        return np.mean(qualities)

    def display_frame(self, frame):
        """Exibe o frame com pontos rastreados"""
        if self.features is not None and len(self.tracked_points) > 0:
            # Desenhar pontos rastreados
            current_points = self.tracked_points[-1]
            for point in current_points:
                x, y = point.ravel()
                cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)
                cv2.circle(frame, (int(x), int(y)), 8, (255, 0, 0), 2)
            
            # Desenhar trajetórias
            if len(self.tracked_points) > 1:
                for i in range(len(self.tracked_points) - 1):
                    for j in range(len(self.tracked_points[i])):
                        if j < len(self.tracked_points[i+1]):
                            pt1 = self.tracked_points[i][j].ravel()
                            pt2 = self.tracked_points[i+1][j].ravel()
                            cv2.line(frame, (int(pt1[0]), int(pt1[1])), 
                                   (int(pt2[0]), int(pt2[1])), (0, 255, 255), 1)

        # Converter BGR para RGB para exibição
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Redimensionar para caber no canvas
        height, width = frame_rgb.shape[:2]
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            scale = min(canvas_width/width, canvas_height/height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            frame_rgb = cv2.resize(frame_rgb, (new_width, new_height))
        
        # Converter para PhotoImage
        frame_pil = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        frame_pil = cv2.cvtColor(frame_pil, cv2.COLOR_BGR2RGB)
        
        # Criar PhotoImage
        self.photo = tk.PhotoImage(data=cv2.imencode('.ppm', frame_pil)[1].tobytes())
        
        # Atualizar canvas
        self.video_canvas.delete("all")
        self.video_canvas.create_image(canvas_width//2, canvas_height//2, image=self.photo, anchor=tk.CENTER)

    def update_graph(self):
        """Atualiza o gráfico em tempo real"""
        if len(self.tracked_points) > 1:
            self.ax.clear()
            
            # Calcular deslocamentos para alguns pontos
            max_points_plot = min(5, len(self.tracked_points[0]))
            
            for pt in range(max_points_plot):
                if pt < len(self.tracked_points[0]):
                    ref = self.tracked_points[0][pt]
                    displacements = []
                    
                    for frame_points in self.tracked_points:
                        if pt < len(frame_points):
                            displacement = np.linalg.norm(frame_points[pt] - ref)
                            displacements.append(displacement)
                    
                    if displacements:
                        self.ax.plot(displacements, label=f'Ponto {pt}', alpha=0.7)
            
            self.ax.set_title('Deslocamentos em Tempo Real')
            self.ax.set_xlabel('Frames')
            self.ax.set_ylabel('Deslocamento (pixels)')
            self.ax.legend()
            self.ax.grid(True, alpha=0.3)
            
            self.canvas.draw()

    def play_video(self):
        """Inicia a reprodução do vídeo"""
        if self.cap is None:
            return
        
        self.playing = True
        self.play_button.config(state='disabled')
        self.pause_button.config(state='normal')
        
        # Thread para reprodução
        thread = threading.Thread(target=self._play_video_thread)
        thread.daemon = True
        thread.start()

    def _play_video_thread(self):
        """Thread para reprodução do vídeo"""
        fps = self.fps_var.get()
        frame_delay = 1.0 / fps
        
        while self.playing and self.current_frame < self.total_frames:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Rastrear pontos
            if self.features is not None and len(self.tracked_points) > 0:
                prev_points = self.tracked_points[-1]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (5, 5), 0)
                
                next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                    cv2.cvtColor(self.prev_frame, cv2.COLOR_BGR2GRAY) if hasattr(self, 'prev_frame') else gray,
                    gray, prev_points, None, **self.lk_params
                )
                
                if next_points is not None:
                    self.tracked_points.append(next_points)
                else:
                    break
            
            # Exibir frame
            self.display_frame(frame)
            self.update_graph()
            
            # Atualizar progresso
            self.current_frame += 1
            self.frame_var.set(str(self.current_frame))
            progress = (self.current_frame / self.total_frames) * 100
            self.progress_var.set(progress)
            
            # Salvar frame anterior
            self.prev_frame = frame.copy()
            
            # Delay para controle de FPS
            time.sleep(frame_delay)
            
            # Atualizar GUI
            self.master.update()
        
        self.playing = False
        self.play_button.config(state='normal')
        self.pause_button.config(state='disabled')

    def pause_video(self):
        """Pausa a reprodução"""
        self.playing = False
        self.play_button.config(state='normal')
        self.pause_button.config(state='disabled')

    def stop_video(self):
        """Para a reprodução e volta ao início"""
        self.playing = False
        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.current_frame = 0
            self.frame_var.set("0")
            self.progress_var.set(0)
            
            ret, frame = self.cap.read()
            if ret:
                self.tracked_points = [self.features] if self.features is not None else []
                self.display_frame(frame)
                self.update_graph()
        
        self.play_button.config(state='normal')
        self.pause_button.config(state='disabled')

    def process_complete(self):
        """Processa o vídeo completo e salva resultados"""
        if not self.video_path:
            messagebox.showwarning("Atenção", "Carregue um vídeo primeiro.")
            return

        if self.processing:
            messagebox.showwarning("Atenção", "Processamento já em andamento.")
            return

        self.processing = True
        self.process_button.config(state='disabled')
        
        thread = threading.Thread(target=self._process_complete_thread)
        thread.daemon = True
        thread.start()

    def _process_complete_thread(self):
        """Thread para processamento completo com diagnóstico melhorado"""
        try:
            self.status.set("Processando vídeo completo...")
            self.progress_var.set(0)
            
            # Resetar vídeo
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            # Processar todos os frames
            self.tracked_points = []
            frame_count = 0
            tracking_failures = 0
            max_failures = 10  # Máximo de falhas consecutivas permitidas
            
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    self.log_message(f"✅ Fim do vídeo alcançado no frame {frame_count}")
                    break
                
                if frame_count == 0:
                    self.detect_points(frame)
                    if self.features is not None:
                        self.tracked_points = [self.features]
                        self.log_message(f"📍 Pontos iniciais detectados: {len(self.features)}")
                    else:
                        self.log_message("❌ Nenhum ponto detectado no primeiro frame!")
                        break
                else:
                    # Rastrear pontos com diagnóstico
                    if len(self.tracked_points) > 0:
                        prev_points = self.tracked_points[-1]
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        gray = cv2.GaussianBlur(gray, (5, 5), 0)
                        
                        try:
                            next_points, status, error = cv2.calcOpticalFlowPyrLK(
                                cv2.cvtColor(self.prev_frame, cv2.COLOR_BGR2GRAY) if hasattr(self, 'prev_frame') else gray,
                                gray, prev_points, None, **self.lk_params
                            )
                            
                            if next_points is not None and len(next_points) > 0:
                                # Verificar se os pontos são válidos
                                valid_points = []
                                for i, point in enumerate(next_points):
                                    x, y = point.ravel()
                                    # Verificar se o ponto está dentro dos limites da imagem
                                    if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                                        valid_points.append(point)
                                
                                if len(valid_points) > 0:
                                    self.tracked_points.append(np.array(valid_points))
                                    tracking_failures = 0  # Resetar contador de falhas
                                    
                                    # Log a cada 50 frames
                                    if frame_count % 50 == 0:
                                        self.log_message(f"📍 Frame {frame_count}: {len(valid_points)} pontos válidos rastreados")
                                else:
                                    tracking_failures += 1
                                    self.log_message(f"⚠️ Frame {frame_count}: Nenhum ponto válido encontrado (falha {tracking_failures})")
                            else:
                                tracking_failures += 1
                                self.log_message(f"⚠️ Frame {frame_count}: Falha no rastreamento (falha {tracking_failures})")
                            
                            # Parar se muitas falhas consecutivas
                            if tracking_failures >= max_failures:
                                self.log_message(f"❌ Parando no frame {frame_count}: {tracking_failures} falhas consecutivas")
                                break
                                
                        except Exception as e:
                            tracking_failures += 1
                            self.log_message(f"❌ Erro no frame {frame_count}: {str(e)} (falha {tracking_failures})")
                            if tracking_failures >= max_failures:
                                break
                    else:
                        self.log_message(f"❌ Nenhum ponto para rastrear no frame {frame_count}")
                        break
                
                self.prev_frame = frame.copy()
                frame_count += 1
                
                # Atualizar progresso
                progress = (frame_count / self.total_frames) * 100
                self.progress_var.set(progress)
                self.frame_var.set(str(frame_count))
                self.master.update()
            
            # Calcular deslocamentos
            if len(self.tracked_points) > 1:
                tracked_array = np.array(self.tracked_points)
                self.displacement_signals = []
                
                for pt in range(tracked_array.shape[1]):
                    ref = tracked_array[0, pt]
                    displacement = np.linalg.norm(tracked_array[:, pt] - ref, axis=1)
                    self.displacement_signals.append(displacement)
                
                # Salvar resultados
                os.makedirs(self.result_dir, exist_ok=True)
                
                csv_path = os.path.join(self.result_dir, "sinais_realtime.csv")
                with open(csv_path, mode='w', newline='', encoding='utf-8') as file:
                    writer = csv.writer(file)
                    writer.writerow([f'Ponto_{i}' for i in range(len(self.displacement_signals))])
                    for row in zip(*self.displacement_signals):
                        writer.writerow(row)
                
                self.log_message(f"✅ Processamento completo! {len(self.displacement_signals)} pontos processados.")
                self.log_message(f"📁 Resultados salvos em: {self.result_dir}")
                self.log_message(f"📊 Frames processados: {frame_count}/{self.total_frames}")
                self.status.set("Processamento concluído!")
                
                # Habilitar botões de análise avançada
                self.wavelet_button.config(state='normal')
                self.fft_button.config(state='normal')
                self.log_message("✅ Botões de análise wavelet e FFT habilitados!")
            else:
                self.log_message("❌ Dados insuficientes para análise")
                self.status.set("Processamento falhou - dados insuficientes")
            
        except Exception as e:
            error_msg = f"Erro durante o processamento: {str(e)}"
            self.status.set(error_msg)
            self.log_message(f"❌ ERRO: {error_msg}")
            messagebox.showerror("Erro", error_msg)
        finally:
            self.processing = False
            self.process_button.config(state='normal')

    def analyze_wavelet(self):
        """Análise Wavelet dos sinais de deslocamento"""
        if not self.displacement_signals:
            messagebox.showinfo("Info", "Nenhum sinal disponível para análise wavelet.\nProcesse um vídeo primeiro.")
            return
        
        try:
            self.log_message("🌊 Iniciando análise wavelet...")
            self.status.set("Análise Wavelet - Executando...")
            
            # Executar análise wavelet automaticamente
            self.executar_analise_wavelet()
            
        except Exception as e:
            error_msg = f"Erro na análise wavelet: {str(e)}"
            self.status.set(error_msg)
            self.log_message(f"❌ ERRO: {error_msg}")
            messagebox.showerror("Erro", error_msg)
    
    def executar_analise_wavelet(self):
        """Executa a análise wavelet automaticamente"""
        try:
            import subprocess
            import sys
            
            self.log_message("🔄 Executando análise wavelet...")
            self.status.set("Executando análise wavelet...")
            
            # Executar o script wavelet.py
            result = subprocess.run([sys.executable, "wavelet.py"], 
                                  capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                self.log_message("✅ Análise wavelet concluída com sucesso!")
                self.log_message("📁 Resultados salvos em: resultados_wavelet/")
                self.status.set("Análise Wavelet - Concluída!")
                
                # Mostrar resumo dos resultados
                self.mostrar_resumo_wavelet()
                
            else:
                error_msg = f"Erro na execução da análise wavelet:\n{result.stderr}"
                self.log_message(f"❌ ERRO: {error_msg}")
                self.status.set("Análise Wavelet - Erro!")
                messagebox.showerror("Erro na Análise Wavelet", error_msg)
                
        except subprocess.TimeoutExpired:
            error_msg = "Análise wavelet demorou muito tempo (timeout)"
            self.log_message(f"❌ ERRO: {error_msg}")
            self.status.set("Análise Wavelet - Timeout!")
            messagebox.showerror("Timeout", error_msg)
            
        except Exception as e:
            error_msg = f"Erro ao executar análise wavelet: {str(e)}"
            self.log_message(f"❌ ERRO: {error_msg}")
            self.status.set("Análise Wavelet - Erro!")
            messagebox.showerror("Erro", error_msg)
    
    def mostrar_resumo_wavelet(self):
        """Mostra um resumo dos resultados da análise wavelet"""
        try:
            import os
            
            if os.path.exists("resultados_wavelet"):
                # Contar arquivos gerados
                arquivos = os.listdir("resultados_wavelet")
                num_graficos = len([f for f in arquivos if f.endswith('.png')])
                num_videos = len([f for f in arquivos if f.endswith('.mp4')])
                num_gifs = len([f for f in arquivos if f.endswith('.gif')])
                num_pastas = len([f for f in arquivos if os.path.isdir(os.path.join("resultados_wavelet", f))])
                
                resumo = f"""
📊 RESUMO DA ANÁLISE WAVELET:

✅ Arquivos gerados:
• Gráficos de análise: {num_graficos}
• Vídeos das formas modais: {num_videos}
• GIFs animados: {num_gifs}
• Pastas organizadas por ponto: {num_pastas}

📁 Resultados organizados em:
• resultados_wavelet/ (análise geral)
• resultados_wavelet/ponto1/ (análise específica)
• resultados_wavelet/ponto2/ (análise específica)
• ... (até ponto10)

🔍 Parâmetros obtidos:
• Normalização Z-score dos dados
• Transformada Wavelet Discreta (DWT)
• Escalogramas e coeficientes
• Features extraídas (estatísticas)
• Frequências dos modos naturais
• Detecção de falhas e outliers
• Formas modais animadas
"""
                
                self.log_message(resumo)
                messagebox.showinfo("Análise Wavelet Concluída", 
                                  f"Análise wavelet executada com sucesso!\n\n"
                                  f"📊 Resultados gerados:\n"
                                  f"• {num_graficos} gráficos de análise\n"
                                  f"• {num_videos} vídeos das formas modais\n"
                                  f"• {num_gifs} GIFs animados\n"
                                  f"• {num_pastas} pastas organizadas por ponto\n\n"
                                  f"📁 Verifique a pasta 'resultados_wavelet/' para todos os resultados.")
            else:
                self.log_message("⚠️ Pasta de resultados wavelet não encontrada")
                
        except Exception as e:
            self.log_message(f"⚠️ Erro ao mostrar resumo: {e}")

    def analyze_fft(self):
        """Análise FFT dos sinais de deslocamento"""
        if not self.displacement_signals:
            messagebox.showinfo("Info", "Nenhum sinal disponível para análise FFT.\nProcesse um vídeo primeiro.")
            return
        
        try:
            self.log_message("📊 Iniciando análise FFT...")
            self.status.set("Análise FFT - Em desenvolvimento")
            
            # TODO: Implementar análise FFT
            # - Transformada de Fourier Rápida (FFT)
            # - Espectro de potência
            # - Análise de frequências dominantes
            # - Filtros de frequência
            # - Análise espectral temporal
            
            messagebox.showinfo("Análise FFT", 
                              "Funcionalidade de Análise FFT em desenvolvimento.\n\n"
                              "Recursos planejados:\n"
                              "• Transformada de Fourier Rápida (FFT)\n"
                              "• Espectro de potência\n"
                              "• Análise de frequências dominantes\n"
                              "• Filtros de frequência\n"
                              "• Análise espectral temporal\n"
                              "• Visualização de espectrogramas")
            
            self.log_message("⚠️ Análise FFT ainda não implementada")
            
        except Exception as e:
            error_msg = f"Erro na análise FFT: {str(e)}"
            self.status.set(error_msg)
            self.log_message(f"❌ ERRO: {error_msg}")
            messagebox.showerror("Erro", error_msg)

    def log_message(self, message):
        """Adiciona mensagem ao log"""
        try:
            self.result_text.insert(tk.END, f"{message}\n")
            self.result_text.see(tk.END)
            self.master.update()
        except:
            pass

    def reset_process(self):
        """Reinicia o processo, limpando todos os dados anteriores"""
        try:
            # Confirmar com o usuário
            result = messagebox.askyesno(
                "Confirmar Reinicialização TOTAL", 
                "⚠️ ATENÇÃO: Reinicialização TOTAL\n\n"
                "Isso irá APAGAR COMPLETAMENTE:\n"
                "• Todos os dados de rastreamento\n"
                "• Todos os gráficos e logs\n"
                "• TODA a pasta 'resultados_realtime/'\n"
                "• TODA a pasta 'resultados_wavelet/'\n"
                "• Todos os vídeos e GIFs gerados\n"
                "• Todas as análises wavelet\n\n"
                "Esta ação NÃO PODE ser desfeita!\n\n"
                "Tem certeza que deseja continuar?"
            )
            
            if not result:
                self.log_message("🔄 Reinicialização cancelada pelo usuário")
                return
            
            # Parar reprodução se estiver ativa
            self.playing = False
            self.processing = False
            
            # Limpar dados de rastreamento
            self.tracked_points = []
            self.displacement_signals = []
            self.filtered_signals = []
            self.features = None
            self.current_frame = 0
            
            # Limpar interface
            self.frame_var.set("0")
            self.progress_var.set(0)
            self.status.set("Processo reiniciado")
            
            # Limpar canvas de vídeo
            self.video_canvas.delete("all")
            
            # Limpar gráfico
            self.ax.clear()
            self.ax.set_title('Deslocamentos em Tempo Real')
            self.ax.set_xlabel('Frames')
            self.ax.set_ylabel('Deslocamento (pixels)')
            self.canvas.draw()
            
            # Limpar log
            self.result_text.delete(1.0, tk.END)
            
            # APAGAR TODAS AS PASTAS DE RESULTADOS
            pastas_para_apagar = ["resultados_realtime", "resultados_wavelet"]
            
            for pasta in pastas_para_apagar:
                if os.path.exists(pasta):
                    try:
                        import shutil
                        shutil.rmtree(pasta)
                        self.log_message(f"🗑️ Pasta '{pasta}/' removida completamente")
                    except Exception as e:
                        self.log_message(f"⚠️ Erro ao remover pasta '{pasta}/': {e}")
                else:
                    self.log_message(f"ℹ️ Pasta '{pasta}/' não existia")
            
            # Resetar vídeo se carregado
            if self.cap and self.video_path:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
                if ret:
                    self.detect_points(frame)
                    self.display_frame(frame)
                    self.log_message("🔄 Processo reiniciado com sucesso!")
                    self.log_message(f"Vídeo: {os.path.basename(self.video_path)}")
                    self.log_message("📁 Todas as pastas de resultados foram apagadas")
                else:
                    self.log_message("❌ Erro ao recarregar vídeo")
            else:
                self.log_message("🔄 Processo reiniciado! Carregue um vídeo para começar.")
                self.log_message("📁 Todas as pastas de resultados foram apagadas")
            
            # Reconfigurar botões
            self.play_button.config(state='normal' if self.cap else 'disabled')
            self.pause_button.config(state='disabled')
            self.stop_button.config(state='normal' if self.cap else 'disabled')
            self.process_button.config(state='normal' if self.cap else 'disabled')
            # self.reset_button.config(state='normal')  # Sempre habilitado
            self.wavelet_button.config(state='disabled')  # Desabilitar até processar novo vídeo
            self.fft_button.config(state='disabled')
            self.test_detection_button.config(state='disabled')
            
        except Exception as e:
            error_msg = f"Erro ao reiniciar processo: {str(e)}"
            self.status.set(error_msg)
            self.log_message(f"❌ ERRO: {error_msg}")
            messagebox.showerror("Erro", error_msg)

    def test_scientific_detection(self):
        """Testa a detecção científica com um frame específico"""
        if self.cap is None or self.features is None:
            messagebox.showwarning("Atenção", "Carregue um vídeo e execute a detecção científica primeiro.")
            return

        try:
            self.log_message("🔬 Iniciando teste de detecção científica...")
            self.status.set("Testando Detecção Científica...")

            # Solicitar o frame para testar
            frame_index = messagebox.askinteger("Teste de Detecção", 
                                               "Digite o índice do frame para testar a detecção científica:\n"
                                               f"Frame atual: {self.current_frame}\n"
                                               f"Total de frames: {self.total_frames}")
            
            if frame_index is None or frame_index < 0 or frame_index >= self.total_frames:
                self.log_message("🔄 Teste de detecção cancelado pelo usuário.")
                return

            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = self.cap.read()
            if not ret:
                self.log_message(f"❌ Não foi possível ler o frame {frame_index}")
                return

            self.log_message(f"🔬 Testando frame {frame_index}...")
            self.detect_points(frame)
            self.display_frame(frame)
            self.update_graph()

            self.log_message("✅ Teste de detecção científica concluído!")
            self.log_message(f"📊 Pontos detectados no frame {frame_index}: {len(self.features)}")
            self.log_message(f"📈 Qualidade média dos pontos: {self._calculate_average_quality(self.features.reshape(-1, 2)):.3f}")
            self.log_message(f"📊 Métodos utilizados: {', '.join([f'Ponto {i}' for i in range(len(self.features))]) if self.features is not None else 'Nenhum ponto detectado'}")

            # Exibir estatísticas detalhadas
            self.log_message("\n📊 Estatísticas Detalhadas:")
            self.log_message(f"   • Total de pontos detectados: {len(self.features)}")
            self.log_message(f"   • Método(s) usado(s): {', '.join([f'Ponto {i}' for i in range(len(self.features))]) if self.features is not None else 'Nenhum ponto detectado'}")
            self.log_message(f"   • Qualidade média dos pontos: {self._calculate_average_quality(self.features.reshape(-1, 2)):.3f}")
            self.log_message(f"   • Distribuição X: {np.mean(self.features.reshape(-1, 2)[:, 0]):.1f} ± {np.std(self.features.reshape(-1, 2)[:, 0]):.1f}")
            self.log_message(f"   • Distribuição Y: {np.mean(self.features.reshape(-1, 2)[:, 1]):.1f} ± {np.std(self.features.reshape(-1, 2)[:, 1]):.1f}")
            self.log_message(f"   • Cobertura X: {(np.max(self.features.reshape(-1, 2)[:, 0]) - np.min(self.features.reshape(-1, 2)[:, 0])) / 640:.2%}")
            self.log_message(f"   • Cobertura Y: {(np.max(self.features.reshape(-1, 2)[:, 1]) - np.min(self.features.reshape(-1, 2)[:, 1])) / 480:.2%}")

            messagebox.showinfo("Teste de Detecção", 
                                f"Teste de detecção científica concluído!\n\n"
                                f"📊 Pontos detectados no frame {frame_index}: {len(self.features)}\n"
                                f"📈 Qualidade média dos pontos: {self._calculate_average_quality(self.features.reshape(-1, 2)):.3f}\n"
                                f"📊 Método(s) usado(s): {', '.join([f'Ponto {i}' for i in range(len(self.features))]) if self.features is not None else 'Nenhum ponto detectado'}\n\n"
                                f"📊 Estatísticas detalhadas:\n"
                                f"   • Total de pontos detectados: {len(self.features)}\n"
                                f"   • Método(s) usado(s): {', '.join([f'Ponto {i}' for i in range(len(self.features))]) if self.features is not None else 'Nenhum ponto detectado'}\n"
                                f"   • Qualidade média dos pontos: {self._calculate_average_quality(self.features.reshape(-1, 2)):.3f}\n"
                                f"   • Distribuição X: {np.mean(self.features.reshape(-1, 2)[:, 0]):.1f} ± {np.std(self.features.reshape(-1, 2)[:, 0]):.1f}\n"
                                f"   • Distribuição Y: {np.mean(self.features.reshape(-1, 2)[:, 1]):.1f} ± {np.std(self.features.reshape(-1, 2)[:, 1]):.1f}\n"
                                f"   • Cobertura X: {(np.max(self.features.reshape(-1, 2)[:, 0]) - np.min(self.features.reshape(-1, 2)[:, 0])) / 640:.2%}\n"
                                f"   • Cobertura Y: {(np.max(self.features.reshape(-1, 2)[:, 1]) - np.min(self.features.reshape(-1, 2)[:, 1])) / 480:.2%}")

        except Exception as e:
            error_msg = f"Erro no teste de detecção científica: {str(e)}"
            self.log_message(f"❌ ERRO: {error_msg}")
            messagebox.showerror("Erro no Teste de Detecção", error_msg)

    def show_detection_help(self):
        """Mostra ajuda detalhada sobre seleção múltipla de métodos de detecção"""
        help_text = """
🔬 GUIA COMPLETO: SELEÇÃO MÚLTIPLA DE MÉTODOS DE DETECÇÃO

📋 COMO FUNCIONA:

✅ SELECIONE 1 OU MAIS MÉTODOS:
• Você pode marcar quantos métodos quiser
• Todos os métodos selecionados serão executados
• Não há limite mínimo ou máximo

🔄 PROCESSO AUTOMÁTICO:
1. Cada método detecta pontos independentemente
2. Todos os pontos são combinados em uma lista
3. Duplicatas próximas são removidas automaticamente
4. Pontos de baixa qualidade são filtrados
5. Os melhores pontos são selecionados (até o máximo definido)

📊 CRITÉRIOS DE SELEÇÃO:
• Qualidade local (variância, gradiente, contraste)
• Distância do centro da imagem
• Distância das bordas
• Distribuição espacial equilibrada
• Score combinado de múltiplos fatores

💡 RECOMENDAÇÕES POR CENÁRIO:

🚀 VELOCIDADE (Processamento Rápido):
• Use apenas: Shi-Tomasi
• Vantagem: Muito rápido, bom para tempo real
• Limitação: Pode perder alguns pontos importantes

🎯 PRECISÃO (Detecção Clara):
• Use: Harris + Shi-Tomasi
• Vantagem: Boa cobertura, pontos de qualidade
• Limitação: Pode ser mais lento

🛡️ ROBUSTEZ (Condições Difíceis):
• Use: SIFT + ORB
• Vantagem: Muito robusto a mudanças
• Limitação: Mais lento, mais recursos

⭐ MÁXIMA QUALIDADE (Pesquisa Científica):
• Use: Todos os métodos
• Vantagem: Máxima cobertura e qualidade
• Limitação: Mais lento, mais recursos

⚠️ CONSIDERAÇÕES IMPORTANTES:

• MAIS MÉTODOS = MAIS TEMPO DE PROCESSAMENTO
• MAIS MÉTODOS = MAIS PONTOS DETECTADOS
• MAIS MÉTODOS = MELHOR COBERTURA ESPACIAL
• MAIS MÉTODOS = MAIS DIVERSIDADE DE CARACTERÍSTICAS

🔧 AJUSTES RECOMENDADOS:

Para poucos métodos (1-2):
• Aumente "Máx. Pontos" para 30-50
• Diminua "Dist. Mínima" para 5-8
• Aumente "Threshold Qualidade" para 150-200

Para muitos métodos (3-5):
• Diminua "Máx. Pontos" para 15-25
• Aumente "Dist. Mínima" para 12-15
• Aumente "Threshold Qualidade" para 200-300

📈 MONITORAMENTO:
• Observe o log para ver quantos pontos cada método detecta
• Use "Testar Detecção" para verificar resultados
• Ajuste parâmetros baseado nos resultados
"""
        
        # Criar janela de ajuda
        help_window = tk.Toplevel(self.master)
        help_window.title("❓ Ajuda: Seleção Múltipla de Métodos")
        help_window.geometry("600x700")
        help_window.resizable(True, True)
        
        # Frame principal
        main_frame = ttk.Frame(help_window, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Título
        title_label = ttk.Label(main_frame, text="🔬 Guia de Seleção Múltipla", 
                               font=("Arial", 14, "bold"))
        title_label.pack(pady=(0, 10))
        
        # Área de texto com scroll
        text_frame = ttk.Frame(main_frame)
        text_frame.pack(fill=tk.BOTH, expand=True)
        
        text_widget = tk.Text(text_frame, wrap=tk.WORD, font=("Consolas", 9))
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Inserir texto de ajuda
        text_widget.insert(tk.END, help_text)
        text_widget.config(state=tk.DISABLED)  # Tornar somente leitura
        
        # Botão de fechar
        close_button = ttk.Button(main_frame, text="Fechar", command=help_window.destroy)
        close_button.pack(pady=10)
        
        # Centralizar janela
        help_window.transient(self.master)
        help_window.grab_set()
        help_window.focus_set()

def main():
    try:
        root = tk.Tk()
        app = VideoSignalAppRealtime(root)
        root.mainloop()
    except Exception as e:
        print(f"Erro ao iniciar aplicação: {e}")

if __name__ == '__main__':
    main() 