#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exemplo demonstrando o efeito da suavização (GaussianBlur) em frames de vídeo.
Este script mostra as diferenças entre frames originais, grayscale e suavizados.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def demonstrar_suavizacao():
    """
    Demonstra o efeito da suavização em um frame de exemplo.
    """
    print("🔬 Demonstrando efeitos da suavização...")
    
    # Verificar se existe um frame para análise
    frame_path = "frames_capturados/blurred/frame_000000.png"
    
    if not os.path.exists(frame_path):
        print("❌ Frame não encontrado. Execute a captura de frames primeiro.")
        return
    
    # Carregar frame suavizado
    frame_blurred = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
    
    if frame_blurred is None:
        print("❌ Erro ao carregar frame")
        return
    
    # Carregar frame original (se existir)
    frame_original_path = "frames_capturados/original/frame_000000.png"
    frame_original = None
    if os.path.exists(frame_original_path):
        frame_original = cv2.imread(frame_original_path, cv2.IMREAD_GRAYSCALE)
    
    # Carregar frame grayscale (se existir)
    frame_gray_path = "frames_capturados/grayscale/frame_000000.png"
    frame_gray = None
    if os.path.exists(frame_gray_path):
        frame_gray = cv2.imread(frame_gray_path, cv2.IMREAD_GRAYSCALE)
    
    # Criar figura para comparação
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Comparação: Original vs Grayscale vs Suavizado', fontsize=16)
    
    # Plotar frames
    if frame_original is not None:
        axes[0, 0].imshow(frame_original, cmap='gray')
        axes[0, 0].set_title('Original (Colorido)')
        axes[0, 0].axis('off')
    else:
        axes[0, 0].text(0.5, 0.5, 'Original não disponível', 
                       ha='center', va='center', transform=axes[0, 0].transAxes)
        axes[0, 0].set_title('Original')
    
    if frame_gray is not None:
        axes[0, 1].imshow(frame_gray, cmap='gray')
        axes[0, 1].set_title('Grayscale')
        axes[0, 1].axis('off')
    else:
        axes[0, 1].text(0.5, 0.5, 'Grayscale não disponível', 
                       ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('Grayscale')
    
    # Frame suavizado
    axes[1, 0].imshow(frame_blurred, cmap='gray')
    axes[1, 0].set_title('Suavizado (GaussianBlur)')
    axes[1, 0].axis('off')
    
    # Análise de frequências
    if frame_gray is not None:
        # FFT do frame grayscale
        fft_gray = np.fft.fft2(frame_gray)
        fft_gray_shifted = np.fft.fftshift(fft_gray)
        magnitude_gray = np.log(np.abs(fft_gray_shifted) + 1)
        
        # FFT do frame suavizado
        fft_blurred = np.fft.fft2(frame_blurred)
        fft_blurred_shifted = np.fft.fftshift(fft_blurred)
        magnitude_blurred = np.log(np.abs(fft_blurred_shifted) + 1)
        
        # Plotar diferença de frequências
        diff_magnitude = magnitude_gray - magnitude_blurred
        axes[1, 1].imshow(diff_magnitude, cmap='viridis')
        axes[1, 1].set_title('Diferença de Frequências\n(Grayscale - Suavizado)')
        axes[1, 1].axis('off')
    else:
        axes[1, 1].text(0.5, 0.5, 'Análise de frequências\nnão disponível', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Análise de Frequências')
    
    plt.tight_layout()
    plt.savefig('comparacao_suavizacao.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Comparação salva em 'comparacao_suavizacao.png'")
    
    # Análise estatística
    if frame_gray is not None:
        print("\n📊 Análise Estatística:")
        print(f"   • Frame Grayscale - Média: {np.mean(frame_gray):.2f}, Desvio: {np.std(frame_gray):.2f}")
        print(f"   • Frame Suavizado - Média: {np.mean(frame_blurred):.2f}, Desvio: {np.std(frame_blurred):.2f}")
        
        # Calcular redução de ruído
        noise_reduction = np.std(frame_gray) - np.std(frame_blurred)
        print(f"   • Redução de ruído: {noise_reduction:.2f} ({(noise_reduction/np.std(frame_gray)*100):.1f}%)")

def explicar_beneficios():
    """
    Explica os benefícios da suavização para análise de vídeo.
    """
    print("\n🎯 BENEFÍCIOS DA SUAVIZAÇÃO (GaussianBlur):")
    print("\n1. 🔍 REDUÇÃO DE RUÍDO:")
    print("   • Elimina pixels isolados e variações aleatórias")
    print("   • Remove artefatos de compressão de vídeo")
    print("   • Suaviza texturas que podem interferir na análise")
    
    print("\n2. 📈 MELHORIA NA ANÁLISE:")
    print("   • Facilita detecção de movimento")
    print("   • Melhora precisão do rastreamento de pontos")
    print("   • Reduz falsos positivos em detecção")
    
    print("\n3. 🌊 PREPARAÇÃO PARA PROCESSAMENTO:")
    print("   • Ideal para análise wavelet (DWT)")
    print("   • Melhora resultados de FFT")
    print("   • Facilita análise de frequências")
    
    print("\n4. 🎬 ESTABILIZAÇÃO DE SINAIS:")
    print("   • Reduz variações bruscas entre frames")
    print("   • Melhora consistência temporal")
    print("   • Facilita detecção de padrões")
    
    print("\n5. 🔬 APLICAÇÕES ESPECÍFICAS:")
    print("   • Análise de vibrações em estruturas")
    print("   • Detecção de modos de vibração")
    print("   • Análise de frequências naturais")
    print("   • Identificação de ressonâncias")

def main():
    """
    Função principal para demonstrar a suavização.
    """
    print("🚀 Demonstração dos Efeitos da Suavização")
    print("=" * 50)
    
    # Explicar benefícios
    explicar_beneficios()
    
    # Demonstrar visualmente
    print("\n" + "=" * 50)
    demonstrar_suavizacao()
    
    print("\n✅ Demonstração concluída!")
    print("\n💡 DICA: Os frames suavizados em 'frames_capturados/blurred/'")
    print("   são ideais para análise wavelet e detecção de padrões!")

if __name__ == "__main__":
    main() 