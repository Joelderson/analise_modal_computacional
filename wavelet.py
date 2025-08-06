# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os
import shutil
from scipy import signal
from scipy.fft import fft, fftfreq
import pywt
from pywt import wavedec, waverec, cwt
import warnings
warnings.filterwarnings('ignore')

class AnaliseWavelet:
    def __init__(self, csv_path="resultados_realtime/sinais_realtime.csv"):
        """
        Inicializa a análise wavelet dos dados de deslocamento
        
        Args:
            csv_path (str): Caminho para o arquivo CSV com os dados
        """
        self.csv_path = csv_path
        self.result_dir = "resultados_wavelet"
        self.dados_originais = None
        self.dados_normalizados = None
        self.coeficientes_wavelet = {}
        self.formas_modais = {}
        self.frequencias_modais = {}
        self.features_extraidas = {}
        self.falhas_detectadas = {}
        self.escalogramas = {}
        
        # Criar diretório principal de resultados
        os.makedirs(self.result_dir, exist_ok=True)
        
        # Criar pastas individuais para cada ponto
        for i in range(20):  # Criando 20 pontos para acomodar todos os dados
            ponto_dir = os.path.join(self.result_dir, f"ponto{i+1}")
            os.makedirs(ponto_dir, exist_ok=True)
            
            # Criar subpastas para cada ponto
            os.makedirs(os.path.join(ponto_dir, "analise"), exist_ok=True)
            os.makedirs(os.path.join(ponto_dir, "videos"), exist_ok=True)
            os.makedirs(os.path.join(ponto_dir, "graficos"), exist_ok=True)
            os.makedirs(os.path.join(ponto_dir, "dados"), exist_ok=True)
        
    def carregar_dados(self):
        """Carrega os dados do arquivo CSV"""
        try:
            print("Carregando dados de deslocamento...")
            self.dados_originais = pd.read_csv(self.csv_path)
            print(f"Dados carregados: {self.dados_originais.shape[0]} frames, {self.dados_originais.shape[1]} pontos")
            return True
        except Exception as e:
            print(f"Erro ao carregar dados: {e}")
            return False
    
    def normalizar_dados(self):
        """Normaliza os dados de deslocamento"""
        try:
            print("Normalizando dados...")
            
            # Carregar dados originais
            dados_originais = pd.read_csv(self.csv_path)
            
            # Processar dados que estão em formato de string com arrays numpy
            dados_processados = []
            
            for coluna in dados_originais.columns:
                valores_coluna = []
                
                for valor in dados_originais[coluna]:
                    if isinstance(valor, str):
                        # Extrair valores numéricos da string [x y]
                        try:
                            # Remover colchetes e espaços
                            valor_limpo = valor.replace('[', '').replace(']', '').strip()
                            # Dividir por espaços e converter para float
                            valores = [float(x) for x in valor_limpo.split()]
                            # Calcular a magnitude (norma euclidiana) do vetor
                            magnitude = np.sqrt(sum(x**2 for x in valores))
                            valores_coluna.append(magnitude)
                        except:
                            valores_coluna.append(0.0)
                    else:
                        valores_coluna.append(float(valor))
                
                dados_processados.append(valores_coluna)
            
            # Converter para array numpy
            dados_array = np.array(dados_processados).T
            
            # Normalização Z-score
            dados_normalizados = (dados_array - np.mean(dados_array, axis=0)) / np.std(dados_array, axis=0)
            
            # Salvar dados normalizados
            df_normalizado = pd.DataFrame(dados_normalizados, columns=dados_originais.columns)
            df_normalizado.to_csv(os.path.join(self.result_dir, 'dados_normalizados.csv'), index=False)
            
            self.dados_normalizados = dados_normalizados
            print(f"Dados normalizados salvos: {dados_normalizados.shape}")
            
            return True
            
        except Exception as e:
            print(f"Erro na normalização: {e}")
            return False
    
    def analise_wavelet_completa(self):
        """Executa análise wavelet completa"""
        try:
            print("Iniciando análise wavelet completa...")
            
            # Parâmetros da análise wavelet
            wavelet = 'db4'  # Wavelet de Daubechies
            nivel_decomposicao = 4
            
            for ponto_idx in range(self.dados_normalizados.shape[1]):
                print(f"Processando Ponto {ponto_idx}...")
                
                # Sinal do ponto
                sinal = self.dados_normalizados[:, ponto_idx]
                
                # 1. Decomposição Wavelet Discreta (DWT)
                coeficientes = wavedec(sinal, wavelet, level=nivel_decomposicao)
                self.coeficientes_wavelet[f'Ponto_{ponto_idx}'] = coeficientes
                
                # 2. Simular escalograma usando DWT
                escalograma_dwt = np.zeros((len(coeficientes), len(sinal)))
                for i, coef in enumerate(coeficientes):
                    if len(coef) > 0:
                        # Interpolar coeficientes para o tamanho do sinal
                        indices = np.linspace(0, len(coef)-1, len(sinal), dtype=int)
                        escalograma_dwt[i, :] = coef[indices]
                
                self.escalogramas[f'Ponto_{ponto_idx}'] = {
                    'coeficientes': escalograma_dwt,
                    'frequencias': np.arange(len(coeficientes)),
                    'escalas': np.arange(len(coeficientes))
                }
                
                # 3. Extração de Features
                features = self.extrair_features(sinal, coeficientes, escalograma_dwt)
                self.features_extraidas[f'Ponto_{ponto_idx}'] = features
                
                # 4. Detecção de Falhas
                falhas = self.detectar_falhas(sinal, coeficientes)
                self.falhas_detectadas[f'Ponto_{ponto_idx}'] = falhas
                
                # 5. Análise Modal
                formas_modais, frequencias_modais = self.analise_modal(sinal, escalograma_dwt, np.arange(len(coeficientes)))
                self.formas_modais[f'Ponto_{ponto_idx}'] = formas_modais
                self.frequencias_modais[f'Ponto_{ponto_idx}'] = frequencias_modais
            
            print("Análise wavelet completa finalizada")
            return True
            
        except Exception as e:
            print(f"Erro na análise wavelet: {e}")
            return False
    
    def extrair_features(self, sinal, coeficientes_dwt, coeficientes_cwt):
        """Extrai features dos sinais wavelet"""
        features = {}
        
        # Features estatísticas básicas
        features['media'] = np.mean(sinal)
        features['desvio_padrao'] = np.std(sinal)
        features['variancia'] = np.var(sinal)
        features['skewness'] = self.calcular_skewness(sinal)
        features['kurtosis'] = self.calcular_kurtosis(sinal)
        
        # Features de energia
        features['energia_total'] = np.sum(sinal**2)
        features['energia_por_banda'] = [np.sum(coef**2) for coef in coeficientes_dwt]
        
        # Features de frequência
        features['frequencia_dominante'] = self.calcular_frequencia_dominante(sinal)
        
        # Features de entropia
        features['entropia'] = self.calcular_entropia(sinal)
        
        # Features de correlação
        features['autocorrelacao'] = self.calcular_autocorrelacao(sinal)
        
        return features
    
    def detectar_falhas(self, sinal, coeficientes):
        """Detecta falhas no sinal usando análise wavelet"""
        falhas = {}
        
        # Detecção de outliers usando coeficientes wavelet
        for i, coef in enumerate(coeficientes):
            if len(coef) > 0:
                # Detecção de outliers usando método IQR
                Q1 = np.percentile(coef, 25)
                Q3 = np.percentile(coef, 75)
                IQR = Q3 - Q1
                limite_inferior = Q1 - 1.5 * IQR
                limite_superior = Q3 + 1.5 * IQR
                
                outliers = np.where((coef < limite_inferior) | (coef > limite_superior))[0]
                falhas[f'outliers_nivel_{i}'] = outliers
        
        # Detecção de mudanças abruptas
        mudancas = self.detectar_mudancas_abruptas(sinal)
        falhas['mudancas_abruptas'] = mudancas
        
        return falhas
    
    def analise_modal(self, sinal, coeficientes_cwt, frequencias):
        """Análise modal usando wavelet"""
        formas_modais = {}
        frequencias_modais = {}
        
        # Calcular energia por frequência
        energia_por_frequencia = np.sum(np.abs(coeficientes_cwt)**2, axis=1)
        
        # Encontrar picos de energia (modos dominantes)
        if len(energia_por_frequencia) > 1:
            # Usar um threshold mais baixo para detectar modos
            threshold = np.max(energia_por_frequencia) * 0.05
            indices_modos = signal.find_peaks(energia_por_frequencia, height=threshold, distance=1)[0]
        else:
            indices_modos = [0]
        
        # Se não encontrou picos, usar os 3 primeiros níveis
        if len(indices_modos) == 0:
            indices_modos = np.arange(min(3, len(energia_por_frequencia)))
        
        # Limitar a 5 modos
        indices_modos = indices_modos[:5]
        
        for i, idx in enumerate(indices_modos):
            if idx < len(frequencias) and idx < len(coeficientes_cwt):
                freq_modal = float(frequencias[idx])
                forma_modal = coeficientes_cwt[idx, :]
                
                # Calcular frequência em Hz (aproximação)
                freq_hz = freq_modal * 30.0  # Assumindo 30 Hz de amostragem
                
                formas_modais[f'Modo_{i+1}'] = {
                    'frequencia': freq_hz,
                    'forma': forma_modal,
                    'energia': float(energia_por_frequencia[idx])
                }
                
                frequencias_modais[f'Modo_{i+1}'] = freq_hz
        
        return formas_modais, frequencias_modais
    
    def calcular_skewness(self, sinal):
        """Calcula a assimetria do sinal"""
        media = np.mean(sinal)
        desvio = np.std(sinal)
        if desvio > 0:
            return np.mean(((sinal - media) / desvio) ** 3)
        return 0
    
    def calcular_kurtosis(self, sinal):
        """Calcula a curtose do sinal"""
        media = np.mean(sinal)
        desvio = np.std(sinal)
        if desvio > 0:
            return np.mean(((sinal - media) / desvio) ** 4) - 3
        return 0
    
    def calcular_frequencia_dominante(self, sinal):
        """Calcula a frequência dominante"""
        fft_sinal = fft(sinal)
        freqs = fftfreq(len(sinal))
        # Considerar apenas frequências positivas
        idx_positivo = freqs > 0
        return freqs[idx_positivo][np.argmax(np.abs(fft_sinal[idx_positivo]))]
    
    def calcular_entropia(self, sinal):
        """Calcula a entropia do sinal"""
        hist, _ = np.histogram(sinal, bins=50, density=True)
        hist = hist[hist > 0]  # Remover zeros
        return -np.sum(hist * np.log2(hist))
    
    def calcular_autocorrelacao(self, sinal):
        """Calcula a autocorrelação do sinal"""
        return np.correlate(sinal, sinal, mode='full')
    
    def detectar_mudancas_abruptas(self, sinal):
        """Detecta mudanças abruptas no sinal"""
        # Usar diferença de primeira ordem
        diferenca = np.diff(sinal)
        # Detectar pontos onde a diferença é muito alta
        limite = np.std(diferenca) * 3
        mudancas = np.where(np.abs(diferenca) > limite)[0]
        return mudancas
    
    def salvar_resultados(self):
        """Salva todos os resultados da análise organizados por ponto"""
        try:
            print("Salvando resultados organizados por ponto...")
            
            # Salvar dados normalizados gerais
            df_normalizado = pd.DataFrame(self.dados_normalizados, 
                                        columns=[f'Ponto_{i}' for i in range(self.dados_normalizados.shape[1])])
            df_normalizado.to_csv(os.path.join(self.result_dir, 'dados_normalizados.csv'), index=False)
            
            # Salvar dados por ponto
            for ponto_idx in range(self.dados_normalizados.shape[1]):
                ponto_nome = f'Ponto_{ponto_idx}'
                ponto_dir = os.path.join(self.result_dir, f"ponto{ponto_idx+1}")
                
                # Salvar dados do ponto
                dados_ponto = self.dados_normalizados[:, ponto_idx]
                df_ponto = pd.DataFrame({
                    'Frame': range(len(dados_ponto)),
                    'Deslocamento_Normalizado': dados_ponto
                })
                df_ponto.to_csv(os.path.join(ponto_dir, "dados", "dados_normalizados.csv"), index=False)
                
                # Salvar features do ponto
                if ponto_nome in self.features_extraidas:
                    features = self.features_extraidas[ponto_nome]
                    features_df = pd.DataFrame([features])
                    features_df.to_csv(os.path.join(ponto_dir, "analise", "features_extraidas.csv"), index=False)
                
                # Salvar frequências modais do ponto
                if ponto_nome in self.frequencias_modais:
                    freq_df = pd.DataFrame(self.frequencias_modais[ponto_nome], index=[0]).T
                    freq_df.columns = ['Frequencia_Hz']
                    freq_df.to_csv(os.path.join(ponto_dir, "analise", "frequencias_modais.csv"))
                
                # Salvar detecção de falhas do ponto
                if ponto_nome in self.falhas_detectadas:
                    falhas = self.falhas_detectadas[ponto_nome]
                    with open(os.path.join(ponto_dir, "analise", "falhas_detectadas.txt"), 'w') as f:
                        f.write(f"Análise de Falhas - {ponto_nome}\n")
                        f.write("=" * 50 + "\n")
                        for tipo, dados in falhas.items():
                            f.write(f"\n{tipo}: {len(dados)} eventos\n")
                            if len(dados) > 0:
                                f.write(f"Posições: {dados[:10]}{'...' if len(dados) > 10 else ''}\n")
            
            # Salvar arquivos gerais
            features_df = pd.DataFrame(self.features_extraidas).T
            features_df.to_csv(os.path.join(self.result_dir, 'features_extraidas.csv'))
            
            freq_df = pd.DataFrame(self.frequencias_modais, index=[0]).T
            freq_df.columns = ['Frequencia_Hz']
            freq_df.to_csv(os.path.join(self.result_dir, 'frequencias_modais.csv'))
            
            with open(os.path.join(self.result_dir, 'falhas_detectadas.txt'), 'w') as f:
                for ponto, falhas in self.falhas_detectadas.items():
                    f.write(f"\n{ponto}:\n")
                    for tipo, dados in falhas.items():
                        f.write(f"  {tipo}: {len(dados)} eventos\n")
            
            print("Resultados organizados por ponto salvos com sucesso")
            return True
            
        except Exception as e:
            print(f"Erro ao salvar resultados: {e}")
            return False
    
    def gerar_graficos(self):
        """Gera gráficos da análise wavelet organizados por ponto"""
        try:
            print("Gerando gráficos organizados por ponto...")
            
            # Configurar estilo dos gráficos
            plt.style.use('seaborn-v0_8')
            
            for ponto_idx in range(self.dados_normalizados.shape[1]):
                ponto_nome = f'Ponto_{ponto_idx}'
                ponto_dir = os.path.join(self.result_dir, f"ponto{ponto_idx+1}")
                
                # Criar figura com subplots
                fig, axes = plt.subplots(3, 2, figsize=(15, 12))
                fig.suptitle(f'Análise Wavelet - {ponto_nome}', fontsize=16)
                
                # 1. Sinal original vs normalizado
                sinal_original = self.dados_originais.iloc[:, ponto_idx]
                sinal_normalizado = self.dados_normalizados[:, ponto_idx]
                
                axes[0, 0].plot(sinal_original, label='Original', alpha=0.7)
                axes[0, 0].plot(sinal_normalizado, label='Normalizado', alpha=0.7)
                axes[0, 0].set_title('Sinal Original vs Normalizado')
                axes[0, 0].legend()
                axes[0, 0].grid(True)
                
                # 2. Escalograma
                if ponto_nome in self.escalogramas:
                    escalograma = self.escalogramas[ponto_nome]
                    im = axes[0, 1].imshow(np.abs(escalograma['coeficientes']), 
                                          aspect='auto', cmap='viridis')
                    axes[0, 1].set_title('Escalograma')
                    axes[0, 1].set_ylabel('Escala')
                    axes[0, 1].set_xlabel('Tempo')
                    plt.colorbar(im, ax=axes[0, 1])
                
                # 3. Coeficientes wavelet
                if ponto_nome in self.coeficientes_wavelet:
                    coeficientes = self.coeficientes_wavelet[ponto_nome]
                    for i, coef in enumerate(coeficientes):
                        axes[1, 0].plot(coef, label=f'Nível {i}', alpha=0.7)
                    axes[1, 0].set_title('Coeficientes Wavelet')
                    axes[1, 0].legend()
                    axes[1, 0].grid(True)
                
                # 4. Features extraídas
                if ponto_nome in self.features_extraidas:
                    features = self.features_extraidas[ponto_nome]
                    feature_names = ['media', 'desvio_padrao', 'variancia', 'skewness', 'kurtosis']
                    feature_values = [features[name] for name in feature_names]
                    
                    axes[1, 1].bar(feature_names, feature_values)
                    axes[1, 1].set_title('Features Estatísticas')
                    axes[1, 1].tick_params(axis='x', rotation=45)
                
                # 5. Frequências modais
                if ponto_nome in self.frequencias_modais:
                    modos = list(self.frequencias_modais[ponto_nome].keys())
                    freqs = list(self.frequencias_modais[ponto_nome].values())
                    
                    axes[2, 0].bar(range(len(modos)), freqs)
                    axes[2, 0].set_title('Frequências dos Modos Naturais')
                    axes[2, 0].set_xticks(range(len(modos)))
                    axes[2, 0].set_xticklabels(modos, rotation=45)
                    axes[2, 0].set_ylabel('Frequência (Hz)')
                
                # 6. Detecção de falhas
                if ponto_nome in self.falhas_detectadas:
                    falhas = self.falhas_detectadas[ponto_nome]
                    if 'mudancas_abruptas' in falhas:
                        mudancas = falhas['mudancas_abruptas']
                        axes[2, 1].plot(sinal_normalizado, label='Sinal', alpha=0.7)
                        axes[2, 1].scatter(mudancas, sinal_normalizado[mudancas], 
                                         color='red', label='Mudanças Detectadas', zorder=5)
                        axes[2, 1].set_title('Detecção de Falhas')
                        axes[2, 1].legend()
                        axes[2, 1].grid(True)
                
                plt.tight_layout()
                
                # Salvar gráfico apenas na pasta específica do ponto
                grafico_path = os.path.join(ponto_dir, "graficos", f'analise_wavelet_{ponto_nome}.png')
                plt.savefig(grafico_path, dpi=300, bbox_inches='tight')
                plt.close()
            
            print("Gráficos organizados por ponto gerados com sucesso")
            return True
            
        except Exception as e:
            print(f"Erro ao gerar gráficos: {e}")
            return False
    
    def gerar_videos_formas_modais(self):
        """Gera vídeos para cada forma modal organizados por ponto"""
        try:
            print("Gerando vídeos das formas modais organizados por ponto...")
            
            for ponto_idx in range(self.dados_normalizados.shape[1]):
                ponto_nome = f'Ponto_{ponto_idx}'
                ponto_dir = os.path.join(self.result_dir, f"ponto{ponto_idx+1}")
                
                if ponto_nome in self.formas_modais:
                    formas = self.formas_modais[ponto_nome]
                    
                    for modo_nome, modo_dados in formas.items():
                        # Criar vídeo para cada modo na pasta específica do ponto
                        self.criar_video_forma_modal(ponto_nome, modo_nome, modo_dados, ponto_dir)
            
            print("Vídeos das formas modais organizados por ponto gerados")
            return True
            
        except Exception as e:
            print(f"Erro ao gerar vídeos: {e}")
            return False
    
    def criar_video_forma_modal(self, ponto_nome, modo_nome, modo_dados, ponto_dir=None):
        """Cria vídeo para uma forma modal específica"""
        try:
            # Parâmetros do vídeo
            fps = 30
            duracao = 5  # segundos
            frames = fps * duracao
            largura, altura = 800, 600
            
            # Nome do arquivo de vídeo
            if ponto_dir:
                video_path = os.path.join(ponto_dir, "videos", f'{ponto_nome}_{modo_nome}.mp4')
            else:
                video_path = os.path.join(self.result_dir, f'{ponto_nome}_{modo_nome}.mp4')
            
            # Configurar codec
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_path, fourcc, fps, (largura, altura))
            
            # Dados da forma modal
            forma = modo_dados['forma']
            frequencia = modo_dados['frequencia']
            energia = modo_dados['energia']
            
            # Normalizar forma para visualização
            if len(forma) > 0:
                forma_norm = (forma - np.min(forma)) / (np.max(forma) - np.min(forma) + 1e-10)
            else:
                forma_norm = np.zeros(100)
            
            for frame_idx in range(frames):
                # Criar frame
                frame = np.ones((altura, largura, 3), dtype=np.uint8) * 255
                
                # Calcular posição atual na forma modal
                t = frame_idx / fps
                pos = int((t / duracao) * len(forma_norm)) % len(forma_norm)
                
                # Desenhar forma modal
                pontos = []
                for i in range(largura):
                    x = i
                    idx = int((i / largura) * len(forma_norm)) % len(forma_norm)
                    y = int(altura/2 + forma_norm[idx] * altura/4)
                    pontos.append((x, y))
                
                # Desenhar linha da forma modal
                for i in range(len(pontos) - 1):
                    cv2.line(frame, pontos[i], pontos[i+1], (0, 0, 255), 2)
                
                # Destacar ponto atual
                if pos < len(pontos):
                    cv2.circle(frame, pontos[pos], 10, (255, 0, 0), -1)
                
                # Adicionar texto informativo
                cv2.putText(frame, f'{ponto_nome} - {modo_nome}', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                cv2.putText(frame, f'Freq: {frequencia:.2f} Hz', (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                cv2.putText(frame, f'Energia: {energia:.2f}', (10, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                cv2.putText(frame, f'Tempo: {t:.1f}s', (10, 130), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                
                out.write(frame)
            
            out.release()
            print(f"Vídeo criado: {video_path}")
            
        except Exception as e:
            print(f"Erro ao criar vídeo {ponto_nome}_{modo_nome}: {e}")
    
    def criar_gif_formas_modais(self):
        """Cria GIF animado com todas as formas modais"""
        try:
            print("Criando GIF das formas modais...")
            
            import imageio
            
            # Lista de vídeos para converter em GIF
            videos = []
            for arquivo in os.listdir(self.result_dir):
                if arquivo.endswith('.mp4') and 'Ponto_' in arquivo:
                    videos.append(os.path.join(self.result_dir, arquivo))
            
            if not videos:
                print("Nenhum vídeo encontrado para criar GIF")
                # Criar um GIF simples com dados simulados
                self.criar_gif_simples()
                return True
            
            # Converter primeiro vídeo em GIF (exemplo)
            if videos:
                video_path = videos[0]
                gif_path = os.path.join(self.result_dir, 'formas_modais.gif')
                
                # Ler vídeo
                cap = cv2.VideoCapture(video_path)
                frames = []
                
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Converter BGR para RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
                
                cap.release()
                
                # Salvar como GIF
                imageio.mimsave(gif_path, frames, fps=10)
                print(f"GIF criado: {gif_path}")
            
            return True
            
        except Exception as e:
            print(f"Erro ao criar GIF: {e}")
            return False
    
    def criar_gif_simples(self):
        """Cria um GIF simples com dados simulados"""
        try:
            import imageio
            
            # Criar frames simples para o GIF
            frames = []
            largura, altura = 400, 300
            
            for i in range(50):  # 50 frames
                frame = np.ones((altura, largura, 3), dtype=np.uint8) * 255
                
                # Desenhar uma onda senoidal animada
                for x in range(largura):
                    y = int(altura/2 + 50 * np.sin(2 * np.pi * x / largura + i * 0.2))
                    cv2.circle(frame, (x, y), 2, (0, 0, 255), -1)
                
                # Adicionar texto
                cv2.putText(frame, f'Formas Modais - Frame {i}', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                
                frames.append(frame)
            
            # Salvar GIF
            gif_path = os.path.join(self.result_dir, 'formas_modais.gif')
            imageio.mimsave(gif_path, frames, fps=10)
            print(f"GIF simples criado: {gif_path}")
            
        except Exception as e:
            print(f"Erro ao criar GIF simples: {e}")
    
    def criar_gif_por_ponto(self):
        """Cria GIF individual para cada ponto com suas formas modais"""
        try:
            print("Criando GIFs individuais para cada ponto...")
            
            import imageio
            
            for ponto_idx in range(self.dados_normalizados.shape[1]):
                ponto_nome = f'Ponto_{ponto_idx}'
                ponto_dir = os.path.join(self.result_dir, f"ponto{ponto_idx+1}")
                
                if ponto_nome in self.formas_modais:
                    formas = self.formas_modais[ponto_nome]
                    
                    if len(formas) > 0:
                        # Criar GIF para este ponto na pasta específica
                        self.criar_gif_ponto_individual(ponto_nome, formas, ponto_dir)
            
            print("GIFs individuais criados com sucesso")
            return True
            
        except Exception as e:
            print(f"Erro ao criar GIFs individuais: {e}")
            return False
    
    def criar_gif_ponto_individual(self, ponto_nome, formas, ponto_dir):
        """Cria GIF individual para um ponto específico"""
        try:
            import imageio
            
            # Parâmetros do GIF
            largura, altura = 600, 400
            frames = 100
            fps = 10
            
            # Nome do arquivo GIF
            gif_path = os.path.join(ponto_dir, "videos", f'{ponto_nome}_formas_modais.gif')
            
            frames_list = []
            
            for frame_idx in range(frames):
                # Criar frame
                frame = np.ones((altura, largura, 3), dtype=np.uint8) * 255
                
                # Calcular tempo
                t = frame_idx / fps
                
                # Desenhar título
                cv2.putText(frame, f'{ponto_nome} - Formas Modais', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                
                # Desenhar cada forma modal
                cores = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
                
                for i, (modo_nome, modo_dados) in enumerate(formas.items()):
                    if i >= len(cores):
                        break
                        
                    cor = cores[i]
                    forma = modo_dados['forma']
                    frequencia = modo_dados['frequencia']
                    energia = modo_dados['energia']
                    
                    # Normalizar forma para visualização
                    if len(forma) > 0:
                        forma_norm = (forma - np.min(forma)) / (np.max(forma) - np.min(forma) + 1e-10)
                    else:
                        forma_norm = np.zeros(100)
                    
                    # Desenhar forma modal
                    pontos = []
                    for x in range(largura):
                        idx = int((x / largura) * len(forma_norm)) % len(forma_norm)
                        # Adicionar animação temporal
                        offset = int(t * 20) % len(forma_norm)
                        idx = (idx + offset) % len(forma_norm)
                        y = int(altura/2 + forma_norm[idx] * altura/6 + i * 40)
                        pontos.append((x, y))
                    
                    # Desenhar linha da forma modal
                    for j in range(len(pontos) - 1):
                        cv2.line(frame, pontos[j], pontos[j+1], cor, 2)
                    
                    # Adicionar informações do modo
                    cv2.putText(frame, f'{modo_nome}: {frequencia:.1f}Hz', (10, 60 + i*25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 1)
                
                # Adicionar tempo
                cv2.putText(frame, f'Tempo: {t:.1f}s', (10, altura - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                frames_list.append(frame)
            
            # Salvar GIF
            imageio.mimsave(gif_path, frames_list, fps=fps)
            print(f"GIF criado: {gif_path}")
            
        except Exception as e:
            print(f"Erro ao criar GIF para {ponto_nome}: {e}")
    
    def executar_analise_completa(self):
        """Executa toda a análise wavelet"""
        print("Iniciando análise wavelet completa...")
        print("=" * 50)
        
        # 1. Carregar dados
        if not self.carregar_dados():
            return False
        
        # 2. Normalizar dados
        if not self.normalizar_dados():
            return False
        
        # 3. Análise wavelet
        if not self.analise_wavelet_completa():
            return False
        
        # 4. Salvar resultados
        if not self.salvar_resultados():
            return False
        
        # 5. Gerar gráficos
        if not self.gerar_graficos():
            return False
        
        # 6. Gerar vídeos
        if not self.gerar_videos_formas_modais():
            return False
        
        # 7. Criar GIF
        if not self.criar_gif_formas_modais():
            return False
        
        # 8. Criar GIFs individuais
        if not self.criar_gif_por_ponto():
            return False
        
        print("=" * 50)
        print("Análise wavelet completa finalizada!")
        print(f"Resultados salvos em: {self.result_dir}")
        
        return True

def main():
    """Função principal"""
    print("Análise Wavelet de Sinais de Deslocamento")
    print("=" * 50)
    
    # Criar instância da análise
    analise = AnaliseWavelet()
    
    # Executar análise completa
    sucesso = analise.executar_analise_completa()
    
    if sucesso:
        print("\nRESUMO DOS RESULTADOS:")
        print(f"• Dados normalizados: {analise.result_dir}/dados_normalizados.csv")
        print(f"• Features extraídas: {analise.result_dir}/features_extraidas.csv")
        print(f"• Frequências modais: {analise.result_dir}/frequencias_modais.csv")
        print(f"• Falhas detectadas: {analise.result_dir}/falhas_detectadas.txt")
        print(f"• Gráficos: {analise.result_dir}/analise_wavelet_*.png")
        print(f"• Vídeos das formas modais: {analise.result_dir}/*.mp4")
        print(f"• GIF animado: {analise.result_dir}/formas_modais.gif")
        print(f"• GIFs individuais: {analise.result_dir}/*_formas_modais.gif")
        
        print("\nPARÂMETROS OBTIDOS:")
        for ponto in analise.features_extraidas.keys():
            print(f"\n{ponto}:")
            features = analise.features_extraidas[ponto]
            print(f"  • Média: {features['media']:.4f}")
            print(f"  • Desvio Padrão: {features['desvio_padrao']:.4f}")
            print(f"  • Frequência Dominante: {features['frequencia_dominante']:.4f} Hz")
            print(f"  • Entropia: {features['entropia']:.4f}")
            
            if ponto in analise.frequencias_modais:
                print(f"  • Modos Naturais: {len(analise.frequencias_modais[ponto])}")
                for modo, freq in analise.frequencias_modais[ponto].items():
                    print(f"    - {modo}: {freq:.4f} Hz")
    else:
        print("Análise não foi concluída com sucesso")

if __name__ == "__main__":
    main()
