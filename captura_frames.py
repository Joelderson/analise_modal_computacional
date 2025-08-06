import cv2
import numpy as np
import os
import threading
import time
from typing import List, Optional, Tuple
import pickle
import json

class FrameCapturer:
    """
    Classe para captura e processamento de frames de vídeo.
    
    Funcionalidades:
    - Carregamento de vídeo
    - Conversão para grayscale
    - Aplicação de suavização (GaussianBlur)
    - Armazenamento de frames em lista
    - Salvamento em disco
    """
    
    def __init__(self, video_path: str = "", output_dir: str = "frames_capturados"):
        """
        Inicializa o capturador de frames.
        
        Args:
            video_path (str): Caminho para o vídeo
            output_dir (str): Diretório de saída para os frames
        """
        self.video_path = video_path
        self.output_dir = output_dir
        self.cap = None
        self.frames = []
        self.gray_frames = []
        self.blurred_frames = []
        self.total_frames = 0
        self.fps = 0
        self.width = 0
        self.height = 0
        self.processing = False
        self.progress_callback = None
        self.log_callback = None
        
        # Criar diretório de saída se não existir
        self._create_output_directory()
    
    def _create_output_directory(self):
        """Cria o diretório de saída se não existir"""
        try:
            if not os.path.exists(self.output_dir):
                os.makedirs(self.output_dir)
                if self.log_callback:
                    self.log_callback(f"📁 Diretório criado: {self.output_dir}")
        except Exception as e:
            if self.log_callback:
                self.log_callback(f"❌ Erro ao criar diretório: {str(e)}")
    
    def set_callbacks(self, progress_callback=None, log_callback=None):
        """
        Define callbacks para progresso e log.
        
        Args:
            progress_callback: Função para atualizar progresso (percent)
            log_callback: Função para log de mensagens
        """
        self.progress_callback = progress_callback
        self.log_callback = log_callback
    
    def log_message(self, message: str):
        """Envia mensagem para o callback de log"""
        if self.log_callback:
            self.log_callback(message)
        else:
            print(message)
    
    def update_progress(self, percent: float):
        """Atualiza o progresso via callback"""
        if self.progress_callback:
            self.progress_callback(percent)
    
    def load_video(self, video_path: str = None) -> bool:
        """
        Carrega um vídeo para processamento.
        
        Args:
            video_path (str): Caminho para o vídeo (opcional se já definido)
            
        Returns:
            bool: True se carregado com sucesso, False caso contrário
        """
        try:
            if video_path:
                self.video_path = video_path
            
            if not self.video_path:
                self.log_message("❌ Nenhum caminho de vídeo fornecido")
                return False
            
            if not os.path.exists(self.video_path):
                self.log_message(f"❌ Arquivo não encontrado: {self.video_path}")
                return False
            
            # Fechar vídeo anterior se existir
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            
            # Carregar o vídeo
            self.log_message(f"📁 Carregando vídeo: {os.path.basename(self.video_path)}")
            self.cap = cv2.VideoCapture(self.video_path)
            
            if not self.cap.isOpened():
                self.log_message(f"❌ Erro ao abrir vídeo: {self.video_path}")
                return False
            
            # Obter informações do vídeo
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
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
            
            # Limpar frames anteriores
            self.frames.clear()
            self.gray_frames.clear()
            self.blurred_frames.clear()
            
            self.log_message(f"✅ Vídeo carregado com sucesso!")
            self.log_message(f"📊 Informações do vídeo:")
            self.log_message(f"   • Nome: {os.path.basename(self.video_path)}")
            self.log_message(f"   • Resolução: {self.width}x{self.height}")
            self.log_message(f"   • FPS: {self.fps:.2f}")
            self.log_message(f"   • Total de frames: {self.total_frames}")
            self.log_message(f"   • Duração: {self.total_frames / self.fps if self.fps > 0 else 0:.2f} segundos")
            
            return True
            
        except Exception as e:
            self.log_message(f"❌ Erro ao carregar vídeo: {str(e)}")
            return False
    
    def capture_frames(self, apply_blur: bool = True, blur_kernel: Tuple[int, int] = (5, 5)) -> bool:
        """
        Captura todos os frames do vídeo e aplica processamento.
        
        Args:
            apply_blur (bool): Se deve aplicar suavização GaussianBlur
            blur_kernel (tuple): Tamanho do kernel para blur (width, height)
            
        Returns:
            bool: True se capturado com sucesso, False caso contrário
        """
        try:
            if self.cap is None or not self.cap.isOpened():
                self.log_message("❌ Nenhum vídeo carregado")
                return False
            
            if self.processing:
                self.log_message("⚠️ Processamento já em andamento")
                return False
            
            self.processing = True
            self.log_message("🎬 Iniciando captura de frames...")
            
            # Reiniciar vídeo para o início
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            # Limpar listas
            self.frames.clear()
            self.gray_frames.clear()
            self.blurred_frames.clear()
            
            frame_count = 0
            success_count = 0
            error_count = 0
            
            while True:
                # Ler frame
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                try:
                    # Armazenar frame original
                    self.frames.append(frame.copy())
                    
                    # Converter para grayscale
                    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    self.gray_frames.append(gray_frame)
                    
                    # Aplicar suavização se solicitado
                    if apply_blur:
                        blurred_frame = cv2.GaussianBlur(gray_frame, blur_kernel, 0)
                        self.blurred_frames.append(blurred_frame)
                    else:
                        self.blurred_frames.append(gray_frame.copy())
                    
                    success_count += 1
                    
                    # Atualizar progresso a cada 10 frames
                    if frame_count % 10 == 0:
                        progress = (frame_count / self.total_frames) * 100
                        self.update_progress(progress)
                        self.log_message(f"📊 Processando frame {frame_count}/{self.total_frames} ({progress:.1f}%)")
                
                except Exception as e:
                    error_count += 1
                    self.log_message(f"⚠️ Erro ao processar frame {frame_count}: {str(e)}")
                    continue
            
            self.processing = False
            
            # Relatório final
            self.log_message(f"✅ Captura de frames concluída!")
            self.log_message(f"📊 Estatísticas:")
            self.log_message(f"   • Frames processados: {success_count}")
            self.log_message(f"   • Frames com erro: {error_count}")
            self.log_message(f"   • Total de frames: {len(self.frames)}")
            self.log_message(f"   • Frames em grayscale: {len(self.gray_frames)}")
            self.log_message(f"   • Frames suavizados: {len(self.blurred_frames)}")
            
            self.update_progress(100.0)
            return True
            
        except Exception as e:
            self.processing = False
            self.log_message(f"❌ Erro durante captura de frames: {str(e)}")
            return False
    
    def save_frames(self, save_original: bool = True, save_gray: bool = True, 
                   save_blurred: bool = True, format: str = "png") -> bool:
        """
        Salva os frames processados em disco.
        
        Args:
            save_original (bool): Salvar frames originais
            save_gray (bool): Salvar frames em grayscale
            save_blurred (bool): Salvar frames suavizados
            format (str): Formato de imagem (png, jpg, etc.)
            
        Returns:
            bool: True se salvo com sucesso, False caso contrário
        """
        try:
            if not self.frames:
                self.log_message("❌ Nenhum frame para salvar")
                return False
            
            self.log_message("💾 Salvando frames em disco...")
            
            # Criar subdiretórios
            if save_original:
                original_dir = os.path.join(self.output_dir, "original")
                os.makedirs(original_dir, exist_ok=True)
            
            if save_gray:
                gray_dir = os.path.join(self.output_dir, "grayscale")
                os.makedirs(gray_dir, exist_ok=True)
            
            if save_blurred:
                blurred_dir = os.path.join(self.output_dir, "blurred")
                os.makedirs(blurred_dir, exist_ok=True)
            
            total_saved = 0
            
            for i, frame in enumerate(self.frames):
                try:
                    # Salvar frame original
                    if save_original:
                        original_path = os.path.join(original_dir, f"frame_{i:06d}.{format}")
                        cv2.imwrite(original_path, frame)
                    
                    # Salvar frame em grayscale
                    if save_gray and i < len(self.gray_frames):
                        gray_path = os.path.join(gray_dir, f"frame_{i:06d}.{format}")
                        cv2.imwrite(gray_path, self.gray_frames[i])
                    
                    # Salvar frame suavizado
                    if save_blurred and i < len(self.blurred_frames):
                        blurred_path = os.path.join(blurred_dir, f"frame_{i:06d}.{format}")
                        cv2.imwrite(blurred_path, self.blurred_frames[i])
                    
                    total_saved += 1
                    
                    # Atualizar progresso a cada 50 frames
                    if (i + 1) % 50 == 0:
                        progress = ((i + 1) / len(self.frames)) * 100
                        self.update_progress(progress)
                        self.log_message(f"💾 Salvando frame {i + 1}/{len(self.frames)} ({progress:.1f}%)")
                
                except Exception as e:
                    self.log_message(f"⚠️ Erro ao salvar frame {i}: {str(e)}")
                    continue
            
            # Salvar metadados
            self._save_metadata()
            
            self.log_message(f"✅ Frames salvos com sucesso!")
            self.log_message(f"📊 Frames salvos: {total_saved}")
            self.log_message(f"📁 Diretório: {self.output_dir}")
            
            return True
            
        except Exception as e:
            self.log_message(f"❌ Erro ao salvar frames: {str(e)}")
            return False
    
    def _save_metadata(self):
        """Salva metadados do processamento"""
        try:
            metadata = {
                "video_path": self.video_path,
                "total_frames": self.total_frames,
                "fps": self.fps,
                "width": self.width,
                "height": self.height,
                "frames_processed": len(self.frames),
                "gray_frames": len(self.gray_frames),
                "blurred_frames": len(self.blurred_frames),
                "processing_date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "output_directory": self.output_dir
            }
            
            metadata_path = os.path.join(self.output_dir, "metadata.json")
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            self.log_message(f"📄 Metadados salvos: {metadata_path}")
            
        except Exception as e:
            self.log_message(f"⚠️ Erro ao salvar metadados: {str(e)}")
    
    def get_frame_info(self) -> dict:
        """
        Retorna informações sobre os frames capturados.
        
        Returns:
            dict: Informações dos frames
        """
        return {
            "total_frames": len(self.frames),
            "gray_frames": len(self.gray_frames),
            "blurred_frames": len(self.blurred_frames),
            "video_info": {
                "path": self.video_path,
                "fps": self.fps,
                "width": self.width,
                "height": self.height,
                "duration": self.total_frames / self.fps if self.fps > 0 else 0
            }
        }
    
    def get_frame(self, index: int, frame_type: str = "original") -> Optional[np.ndarray]:
        """
        Retorna um frame específico.
        
        Args:
            index (int): Índice do frame
            frame_type (str): Tipo do frame ("original", "gray", "blurred")
            
        Returns:
            np.ndarray: Frame solicitado ou None se não encontrado
        """
        try:
            if frame_type == "original" and index < len(self.frames):
                return self.frames[index]
            elif frame_type == "gray" and index < len(self.gray_frames):
                return self.gray_frames[index]
            elif frame_type == "blurred" and index < len(self.blurred_frames):
                return self.blurred_frames[index]
            else:
                return None
        except Exception as e:
            self.log_message(f"❌ Erro ao obter frame {index}: {str(e)}")
            return None
    
    def clear_frames(self):
        """Limpa todos os frames da memória"""
        self.frames.clear()
        self.gray_frames.clear()
        self.blurred_frames.clear()
        self.log_message("🗑️ Frames limpos da memória")
    
    def release(self):
        """Libera recursos do vídeo"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.clear_frames()
        self.log_message("🔒 Recursos liberados")

# Função de conveniência para uso direto
def capture_video_frames(video_path: str, output_dir: str = "frames_capturados", 
                        apply_blur: bool = True, blur_kernel: Tuple[int, int] = (5, 5),
                        progress_callback=None, log_callback=None) -> bool:
    """
    Função de conveniência para capturar frames de um vídeo.
    
    Args:
        video_path (str): Caminho para o vídeo
        output_dir (str): Diretório de saída
        apply_blur (bool): Aplicar suavização
        blur_kernel (tuple): Kernel para blur
        progress_callback: Callback para progresso
        log_callback: Callback para log
        
    Returns:
        bool: True se bem-sucedido, False caso contrário
    """
    capturer = FrameCapturer(video_path, output_dir)
    capturer.set_callbacks(progress_callback, log_callback)
    
    # Carregar vídeo
    if not capturer.load_video():
        return False
    
    # Capturar frames
    if not capturer.capture_frames(apply_blur, blur_kernel):
        return False
    
    # Salvar frames
    if not capturer.save_frames():
        return False
    
    capturer.release()
    return True
