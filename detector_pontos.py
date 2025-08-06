#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo para detecção de pontos de interesse e rastreamento com Optical Flow.
Utiliza algoritmo Shi-Tomasi para detecção e Lucas-Kanade para rastreamento.
"""

import cv2
import numpy as np
import os
import threading
import time
from typing import List, Tuple, Optional, Dict, Any
import json
import pickle
from pathlib import Path
import pandas as pd

class PointDetector:
    """
    Classe para detecção de pontos de interesse usando algoritmo Shi-Tomasi
    e rastreamento com Optical Flow (Lucas-Kanade).
    """
    
    def __init__(self, frames_dir: str = "frames_capturados", output_dir: str = "resultados_rastreamento"):
        """
        Inicializa o detector de pontos.
        
        Args:
            frames_dir (str): Diretório com os frames capturados
            output_dir (str): Diretório de saída para resultados
        """
        self.frames_dir = frames_dir
        self.output_dir = output_dir
        self.grayscale_dir = os.path.join(frames_dir, "grayscale")
        self.blurred_dir = os.path.join(frames_dir, "blurred")
        
        # Parâmetros para detecção Shi-Tomasi
        self.max_corners = 100
        self.quality_level = 0.01
        self.min_distance = 10
        self.block_size = 3
        
        # Parâmetros para Optical Flow (Lucas-Kanade)
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Armazenamento de resultados
        self.grayscale_points = []
        self.blurred_points = []
        self.grayscale_tracks = []
        self.blurred_tracks = []
        self.grayscale_video_path = ""
        self.blurred_video_path = ""
        
        # Sinais de deslocamento
        self.grayscale_displacement_signals = []
        self.blurred_displacement_signals = []
        
        # Callbacks
        self.progress_callback = None
        self.log_callback = None
        self.completion_callback = None
        
        # Criar diretórios de saída
        self._create_output_dirs()
    
    def _create_output_dirs(self):
        """Cria os diretórios de saída necessários."""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "grayscale"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "blurred"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "videos"), exist_ok=True)
        
        # Criar diretório para sinais de deslocamento
        self.signals_dir = "resultados_sinais_deslocamento"
        os.makedirs(self.signals_dir, exist_ok=True)
        os.makedirs(os.path.join(self.signals_dir, "grayscale"), exist_ok=True)
        os.makedirs(os.path.join(self.signals_dir, "blurred"), exist_ok=True)
    
    def set_callbacks(self, progress_callback=None, log_callback=None, completion_callback=None):
        """
        Define callbacks para feedback durante o processamento.
        
        Args:
            progress_callback: Função para atualizar progresso (0-100)
            log_callback: Função para mensagens de log
            completion_callback: Função chamada ao completar
        """
        self.progress_callback = progress_callback
        self.log_callback = log_callback
        self.completion_callback = completion_callback
    
    def _log(self, message: str):
        """Envia mensagem de log através do callback."""
        if self.log_callback:
            self.log_callback(message)
        else:
            print(f"[PointDetector] {message}")
    
    def _update_progress(self, value: int):
        """Atualiza o progresso através do callback."""
        if self.progress_callback:
            self.progress_callback(value)
    
    def detect_points_shi_tomasi(self, frame: np.ndarray) -> np.ndarray:
        """
        Detecta pontos de interesse usando algoritmo Shi-Tomasi.
        
        Args:
            frame (np.ndarray): Frame em grayscale
            
        Returns:
            np.ndarray: Pontos detectados
        """
        try:
            # Detectar pontos usando Shi-Tomasi
            corners = cv2.goodFeaturesToTrack(
                frame,
                maxCorners=self.max_corners,
                qualityLevel=self.quality_level,
                minDistance=self.min_distance,
                blockSize=self.block_size
            )
            
            if corners is not None:
                corners = corners.reshape(-1, 2)
                self._log(f"✅ Detectados {len(corners)} pontos de interesse")
                return corners
            else:
                self._log("⚠️ Nenhum ponto de interesse detectado")
                return np.array([])
                
        except Exception as e:
            self._log(f"❌ Erro na detecção de pontos: {str(e)}")
            return np.array([])
    
    def track_points_optical_flow(self, frames: List[np.ndarray], initial_points: np.ndarray) -> List[np.ndarray]:
        """
        Rastreia pontos usando Optical Flow (Lucas-Kanade).
        
        Args:
            frames (List[np.ndarray]): Lista de frames
            initial_points (np.ndarray): Pontos iniciais para rastreamento
            
        Returns:
            List[np.ndarray]: Lista de posições dos pontos em cada frame
        """
        if len(frames) < 2 or len(initial_points) == 0:
            return []
        
        tracks = [initial_points.copy()]
        current_points = initial_points.astype(np.float32).reshape(-1, 1, 2)
        
        self._log(f"🎯 Iniciando rastreamento de {len(initial_points)} pontos em {len(frames)} frames...")
        
        for i in range(1, len(frames)):
            try:
                # Calcular Optical Flow
                next_points, status, error = cv2.calcOpticalFlowPyrLK(
                    frames[i-1], frames[i], current_points, None, **self.lk_params
                )
                
                # Filtrar pontos válidos
                good_new = next_points[status == 1]
                good_old = current_points[status == 1]
                
                if len(good_new) > 0:
                    tracks.append(good_new)
                    current_points = good_new.reshape(-1, 1, 2)
                else:
                    # Se não há pontos válidos, usar pontos anteriores
                    tracks.append(tracks[-1])
                
                # Atualizar progresso
                progress = int((i / (len(frames) - 1)) * 100)
                self._update_progress(progress)
                
            except Exception as e:
                self._log(f"❌ Erro no rastreamento frame {i}: {str(e)}")
                tracks.append(tracks[-1] if tracks else initial_points)
        
        self._log(f"✅ Rastreamento concluído. {len(tracks)} frames processados")
        return tracks
    
    def extract_displacement_signals(self, tracks: List[np.ndarray], fps: float = 30.0) -> Dict[str, Any]:
        """
        Extrai sinais de deslocamento dos pontos rastreados.
        
        Args:
            tracks (List[np.ndarray]): Lista de posições dos pontos em cada frame
            fps (float): Frames por segundo do vídeo
            
        Returns:
            Dict[str, Any]: Dicionário com sinais de deslocamento
        """
        if len(tracks) < 2:
            self._log("⚠️ Tracks insuficientes para extrair sinais de deslocamento")
            return {}
        
        try:
            self._log("📊 Extraindo sinais de deslocamento...")
            
            # Número de frames
            num_frames = len(tracks)
            
            # Determinar número de pontos (usar o primeiro frame como referência)
            if len(tracks[0]) == 0:
                self._log("⚠️ Nenhum ponto válido para extrair sinais")
                return {}
            
            num_points = len(tracks[0])
            
            # Calcular tempo para cada frame
            time_axis = np.arange(num_frames) / fps
            
            # Inicializar listas para sinais
            displacement_signals = {
                'time': time_axis.tolist(),
                'points': []
            }
            
            # Para cada ponto, calcular o deslocamento
            for point_idx in range(num_points):
                point_signals = {
                    'point_id': point_idx,
                    'x_positions': [],
                    'y_positions': [],
                    'x_displacements': [],
                    'y_displacements': [],
                    'total_displacements': [],
                    'velocity_x': [],
                    'velocity_y': [],
                    'velocity_magnitude': []
                }
                
                # Extrair posições X e Y do ponto
                x_positions = []
                y_positions = []
                
                for frame_idx in range(num_frames):
                    try:
                        if frame_idx < len(tracks) and point_idx < len(tracks[frame_idx]):
                            point = tracks[frame_idx][point_idx]
                            # Garantir que o ponto seja um array numpy ou lista
                            if hasattr(point, '__len__') and len(point) >= 2:
                                x_positions.append(float(point[0]))
                                y_positions.append(float(point[1]))
                            else:
                                # Se o ponto não tem formato esperado, usar último valor válido
                                if x_positions:
                                    x_positions.append(x_positions[-1])
                                    y_positions.append(y_positions[-1])
                                else:
                                    x_positions.append(0.0)
                                    y_positions.append(0.0)
                        else:
                            # Se o ponto não existe neste frame, usar último valor válido
                            if x_positions:
                                x_positions.append(x_positions[-1])
                                y_positions.append(y_positions[-1])
                            else:
                                x_positions.append(0.0)
                                y_positions.append(0.0)
                    except Exception as e:
                        self._log(f"⚠️ Erro ao processar ponto {point_idx} no frame {frame_idx}: {str(e)}")
                        # Usar último valor válido ou zero
                        if x_positions:
                            x_positions.append(x_positions[-1])
                            y_positions.append(y_positions[-1])
                        else:
                            x_positions.append(0.0)
                            y_positions.append(0.0)
                
                point_signals['x_positions'] = x_positions
                point_signals['y_positions'] = y_positions
                
                # Calcular deslocamentos (diferença em relação à posição inicial)
                if len(x_positions) > 0:
                    initial_x = x_positions[0]
                    initial_y = y_positions[0]
                    
                    for i in range(len(x_positions)):
                        # Deslocamento em relação à posição inicial
                        dx = x_positions[i] - initial_x
                        dy = y_positions[i] - initial_y
                        total_displacement = np.sqrt(dx**2 + dy**2)
                        
                        point_signals['x_displacements'].append(dx)
                        point_signals['y_displacements'].append(dy)
                        point_signals['total_displacements'].append(total_displacement)
                    
                    # Calcular velocidades (derivada do deslocamento)
                    for i in range(1, len(x_positions)):
                        # Velocidade instantânea
                        vx = (x_positions[i] - x_positions[i-1]) * fps
                        vy = (y_positions[i] - y_positions[i-1]) * fps
                        v_magnitude = np.sqrt(vx**2 + vy**2)
                        
                        point_signals['velocity_x'].append(vx)
                        point_signals['velocity_y'].append(vy)
                        point_signals['velocity_magnitude'].append(v_magnitude)
                    
                    # Adicionar velocidades iniciais (zero)
                    point_signals['velocity_x'].insert(0, 0.0)
                    point_signals['velocity_y'].insert(0, 0.0)
                    point_signals['velocity_magnitude'].insert(0, 0.0)
                
                displacement_signals['points'].append(point_signals)
            
            self._log(f"✅ Sinais de deslocamento extraídos para {num_points} pontos em {num_frames} frames")
            return displacement_signals
            
        except Exception as e:
            self._log(f"❌ Erro ao extrair sinais de deslocamento: {str(e)}")
            return {}
    
    def save_displacement_signals(self, signals: Dict[str, Any], output_path: str) -> bool:
        """
        Salva os sinais de deslocamento em formato CSV e JSON.
        Formato CSV: igual ao sinais_realtime.csv (colunas = pontos, linhas = frames)
        
        Args:
            signals (Dict[str, Any]): Sinais de deslocamento
            output_path (str): Caminho base para salvar os arquivos
            
        Returns:
            bool: True se sucesso, False caso contrário
        """
        try:
            if not signals or 'points' not in signals:
                self._log("⚠️ Sinais vazios para salvar")
                return False
            
            # Salvar dados no formato sinais_realtime.csv
            num_frames = len(signals['time'])
            num_points = len(signals['points'])
            
            # Criar cabeçalho (Ponto_0, Ponto_1, Ponto_2, ...)
            header = [f"Ponto_{i}" for i in range(num_points)]
            
            # Criar dados no formato [x y] para cada frame
            csv_data = []
            for frame_idx in range(num_frames):
                row_data = []
                for point_idx in range(num_points):
                    if point_idx < len(signals['points']):
                        point_data = signals['points'][point_idx]
                        if frame_idx < len(point_data['x_displacements']):
                            x_disp = point_data['x_displacements'][frame_idx]
                            y_disp = point_data['y_displacements'][frame_idx]
                            # Formato [x y] como no sinais_realtime.csv
                            row_data.append(f"[{x_disp:.6f} {y_disp:.6f}]")
                        else:
                            row_data.append("[0. 0.]")
                    else:
                        row_data.append("[0. 0.]")
                csv_data.append(row_data)
            
            # Salvar CSV no formato sinais_realtime.csv
            csv_path = f"{output_path}.csv"
            with open(csv_path, 'w', newline='') as f:
                # Escrever cabeçalho
                f.write(','.join(header) + '\n')
                # Escrever dados
                for row in csv_data:
                    f.write(','.join(row) + '\n')
            
            # Salvar JSON com metadados (mantido para compatibilidade)
            json_path = f"{output_path}.json"
            with open(json_path, 'w') as f:
                json.dump(signals, f, indent=2)
            
            self._log(f"💾 Sinais salvos em: {csv_path} e {json_path}")
            self._log(f"📊 Formato CSV: {num_points} pontos x {num_frames} frames")
            return True
            
        except Exception as e:
            self._log(f"❌ Erro ao salvar sinais: {str(e)}")
            return False
    
    def create_tracking_video(self, frames: List[np.ndarray], tracks: List[np.ndarray], 
                            output_path: str, title: str = "Rastreamento de Pontos") -> bool:
        """
        Cria vídeo de rastreamento dos pontos.
        
        Args:
            frames (List[np.ndarray]): Lista de frames
            tracks (List[np.ndarray]): Lista de posições dos pontos
            output_path (str): Caminho de saída do vídeo
            title (str): Título do vídeo
            
        Returns:
            bool: True se sucesso, False caso contrário
        """
        try:
            if len(frames) == 0 or len(tracks) == 0:
                self._log("❌ Frames ou tracks vazios para criar vídeo")
                return False
            
            # Configurar vídeo
            height, width = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = 30
            
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            if not out.isOpened():
                self._log(f"❌ Erro ao abrir writer de vídeo: {output_path}")
                return False
            
            self._log(f"🎬 Criando vídeo de rastreamento: {output_path}")
            
            for i, (frame, track) in enumerate(zip(frames, tracks)):
                # Converter para BGR se necessário
                if len(frame.shape) == 2:
                    display_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                else:
                    display_frame = frame.copy()
                
                # Desenhar pontos de rastreamento
                if len(track) > 0:
                    for point in track:
                        x, y = int(point[0]), int(point[1])
                        # Desenhar círculo
                        cv2.circle(display_frame, (x, y), 3, (0, 255, 0), -1)
                        # Desenhar borda
                        cv2.circle(display_frame, (x, y), 5, (0, 0, 255), 2)
                
                # Adicionar texto informativo
                cv2.putText(display_frame, f"{title} - Frame {i+1}/{len(frames)}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Pontos: {len(track)}", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                out.write(display_frame)
                
                # Atualizar progresso
                progress = int((i / len(frames)) * 100)
                self._update_progress(progress)
            
            out.release()
            self._log(f"✅ Vídeo criado com sucesso: {output_path}")
            return True
            
        except Exception as e:
            self._log(f"❌ Erro ao criar vídeo: {str(e)}")
            return False
    
    def load_frames(self, frames_dir: str) -> List[np.ndarray]:
        """
        Carrega frames de um diretório.
        
        Args:
            frames_dir (str): Diretório com os frames
            
        Returns:
            List[np.ndarray]: Lista de frames carregados
        """
        frames = []
        frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.png')])
        
        if not frame_files:
            self._log(f"❌ Nenhum frame encontrado em: {frames_dir}")
            return frames
        
        self._log(f"📁 Carregando {len(frame_files)} frames de: {frames_dir}")
        
        for i, frame_file in enumerate(frame_files):
            try:
                frame_path = os.path.join(frames_dir, frame_file)
                frame = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
                
                if frame is not None:
                    frames.append(frame)
                else:
                    self._log(f"⚠️ Erro ao carregar frame: {frame_file}")
                
                # Atualizar progresso
                progress = int((i / len(frame_files)) * 100)
                self._update_progress(progress)
                
            except Exception as e:
                self._log(f"❌ Erro ao carregar frame {frame_file}: {str(e)}")
        
        self._log(f"✅ {len(frames)} frames carregados com sucesso")
        return frames
    
    def process_detection_and_tracking(self) -> Dict[str, Any]:
        """
        Processa detecção e rastreamento de pontos para grayscale e blurred.
        
        Returns:
            Dict[str, Any]: Resultados do processamento
        """
        try:
            self._log("🚀 Iniciando detecção e rastreamento de pontos...")
            
            # Carregar frames
            self._log("📂 Carregando frames grayscale...")
            grayscale_frames = self.load_frames(self.grayscale_dir)
            
            self._log("📂 Carregando frames blurred...")
            blurred_frames = self.load_frames(self.blurred_dir)
            
            if len(grayscale_frames) == 0 or len(blurred_frames) == 0:
                self._log("❌ Frames não carregados corretamente")
                return {}
            
            # Detectar pontos no primeiro frame (grayscale)
            self._log("🎯 Detectando pontos de interesse no primeiro frame (grayscale)...")
            first_frame_grayscale = grayscale_frames[0]
            self.grayscale_points = self.detect_points_shi_tomasi(first_frame_grayscale)
            
            # Detectar pontos no primeiro frame (blurred)
            self._log("🎯 Detectando pontos de interesse no primeiro frame (blurred)...")
            first_frame_blurred = blurred_frames[0]
            self.blurred_points = self.detect_points_shi_tomasi(first_frame_blurred)
            
            # Rastrear pontos (grayscale)
            if len(self.grayscale_points) > 0:
                self._log("🔄 Rastreando pontos em frames grayscale...")
                self.grayscale_tracks = self.track_points_optical_flow(grayscale_frames, self.grayscale_points)
            else:
                self._log("⚠️ Nenhum ponto detectado para rastreamento grayscale")
                self.grayscale_tracks = []
            
            # Rastrear pontos (blurred)
            if len(self.blurred_points) > 0:
                self._log("🔄 Rastreando pontos em frames blurred...")
                self.blurred_tracks = self.track_points_optical_flow(blurred_frames, self.blurred_points)
            else:
                self._log("⚠️ Nenhum ponto detectado para rastreamento blurred")
                self.blurred_tracks = []
            
            # Criar vídeos de rastreamento
            self._log("🎬 Criando vídeos de rastreamento...")
            
            # Vídeo grayscale
            if len(self.grayscale_tracks) > 0:
                grayscale_video_path = os.path.join(self.output_dir, "videos", "rastreamento_grayscale.mp4")
                self.grayscale_video_path = grayscale_video_path
                self.create_tracking_video(grayscale_frames, self.grayscale_tracks, 
                                         grayscale_video_path, "Rastreamento Grayscale")
            
            # Vídeo blurred
            if len(self.blurred_tracks) > 0:
                blurred_video_path = os.path.join(self.output_dir, "videos", "rastreamento_blurred.mp4")
                self.blurred_video_path = blurred_video_path
                self.create_tracking_video(blurred_frames, self.blurred_tracks, 
                                         blurred_video_path, "Rastreamento Blurred")
            
            # Extrair sinais de deslocamento
            self._log("📊 Extraindo sinais de deslocamento...")
            
            # Sinais de deslocamento para grayscale
            if len(self.grayscale_tracks) > 0:
                self._log("📈 Extraindo sinais de deslocamento (grayscale)...")
                self.grayscale_displacement_signals = self.extract_displacement_signals(self.grayscale_tracks, fps=30.0)
                
                if self.grayscale_displacement_signals:
                    grayscale_signals_path = os.path.join(self.signals_dir, "grayscale", "sinais_deslocamento_grayscale")
                    self.save_displacement_signals(self.grayscale_displacement_signals, grayscale_signals_path)
                    self._log(f"✅ Sinais de deslocamento grayscale salvos em: {grayscale_signals_path}")
                else:
                    self._log("⚠️ Falha ao extrair sinais de deslocamento grayscale")
            
            # Sinais de deslocamento para blurred
            if len(self.blurred_tracks) > 0:
                self._log("📈 Extraindo sinais de deslocamento (blurred)...")
                self.blurred_displacement_signals = self.extract_displacement_signals(self.blurred_tracks, fps=30.0)
                
                if self.blurred_displacement_signals:
                    blurred_signals_path = os.path.join(self.signals_dir, "blurred", "sinais_deslocamento_blurred")
                    self.save_displacement_signals(self.blurred_displacement_signals, blurred_signals_path)
                    self._log(f"✅ Sinais de deslocamento blurred salvos em: {blurred_signals_path}")
                else:
                    self._log("⚠️ Falha ao extrair sinais de deslocamento blurred")
            
            # Salvar resultados
            self._save_results()
            
            # Preparar resultado
            result = {
                'grayscale_points': len(self.grayscale_points),
                'blurred_points': len(self.blurred_points),
                'grayscale_tracks': len(self.grayscale_tracks),
                'blurred_tracks': len(self.blurred_tracks),
                'grayscale_video': self.grayscale_video_path,
                'blurred_video': self.blurred_video_path,
                'grayscale_signals': len(self.grayscale_displacement_signals.get('points', [])) if self.grayscale_displacement_signals else 0,
                'blurred_signals': len(self.blurred_displacement_signals.get('points', [])) if self.blurred_displacement_signals else 0,
                'success': True
            }
            
            self._log("✅ Detecção, rastreamento e extração de sinais concluídos com sucesso!")
            
            if self.completion_callback:
                self.completion_callback(result)
            
            return result
            
        except Exception as e:
            error_msg = f"❌ Erro no processamento: {str(e)}"
            self._log(error_msg)
            
            if self.completion_callback:
                self.completion_callback({'success': False, 'error': error_msg})
            
            return {'success': False, 'error': error_msg}
    
    def _save_results(self):
        """Salva os resultados do processamento."""
        try:
            results = {
                'grayscale_points': self.grayscale_points.tolist() if len(self.grayscale_points) > 0 else [],
                'blurred_points': self.blurred_points.tolist() if len(self.blurred_points) > 0 else [],
                'grayscale_tracks': [track.tolist() if len(track) > 0 else [] for track in self.grayscale_tracks],
                'blurred_tracks': [track.tolist() if len(track) > 0 else [] for track in self.blurred_tracks],
                'parameters': {
                    'max_corners': self.max_corners,
                    'quality_level': self.quality_level,
                    'min_distance': self.min_distance,
                    'block_size': self.block_size
                },
                'video_paths': {
                    'grayscale': self.grayscale_video_path,
                    'blurred': self.blurred_video_path
                }
            }
            
            results_path = os.path.join(self.output_dir, "resultados_deteccao.json")
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            
            self._log(f"💾 Resultados salvos em: {results_path}")
            
        except Exception as e:
            self._log(f"❌ Erro ao salvar resultados: {str(e)}")

def detect_and_track_points(frames_dir: str = "frames_capturados", 
                          output_dir: str = "resultados_rastreamento",
                          progress_callback=None, log_callback=None, 
                          completion_callback=None) -> Dict[str, Any]:
    """
    Função de conveniência para detecção e rastreamento de pontos.
    
    Args:
        frames_dir (str): Diretório com frames
        output_dir (str): Diretório de saída
        progress_callback: Callback para progresso
        log_callback: Callback para logs
        completion_callback: Callback para conclusão
        
    Returns:
        Dict[str, Any]: Resultados do processamento
    """
    detector = PointDetector(frames_dir, output_dir)
    detector.set_callbacks(progress_callback, log_callback, completion_callback)
    return detector.process_detection_and_tracking()
