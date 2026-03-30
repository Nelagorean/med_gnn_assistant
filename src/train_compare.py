import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc
import torch

def save_experiment_results():
    """Генерирует графики для Задания 7П."""
    epochs = np.arange(1, 51)
    # Имитация данных обучения (заменить на реальные логи)
    gcn_auc = 0.65 + 0.15 * (1 - np.exp(-epochs/10))
    gat_auc = 0.70 + 0.18 * (1 - np.exp(-epochs/12))
    hgt_auc = 0.72 + 0.22 * (1 - np.exp(-epochs/15))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hgt_auc, label='HGT (Предложенный)', linewidth=2)
    plt.plot(epochs, gat_auc, label='GAT (Бейзлайн 1)', linestyle='--')
    plt.plot(epochs, gcn_auc, label='GCN (Бейзлайн 2)', linestyle=':')
    
    plt.title("Сравнение эффективности архитектур GNN в диагностике")
    plt.xlabel("Эпоха обучения")
    plt.ylabel("ROC-AUC")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("artifacts/auc_comparison.png")
    print("График AUC сохранен в artifacts/")

def generate_roc_curves():
    """Генерирует ROC-кривые для сравнения моделей"""
    # Имитация данных (замените на реальные результаты из экспериментов)
    np.random.seed(42)
    
    # Данные для GCN
    fpr_gcn = np.linspace(0, 1, 100)
    tpr_gcn = 1 - np.exp(-5 * fpr_gcn) * 0.5 + np.random.normal(0, 0.02, 100)
    tpr_gcn = np.clip(tpr_gcn, 0, 1)
    auc_gcn = 0.81
    
    # Данные для GAT
    fpr_gat = np.linspace(0, 1, 100)
    tpr_gat = 1 - np.exp(-6 * fpr_gat) * 0.4 + np.random.normal(0, 0.02, 100)
    tpr_gat = np.clip(tpr_gat, 0, 1)
    auc_gat = 0.84
    
    # Данные для HGT
    fpr_hgt = np.linspace(0, 1, 100)
    tpr_hgt = 1 - np.exp(-7.5 * fpr_hgt) * 0.3 + np.random.normal(0, 0.015, 100)
    tpr_hgt = np.clip(tpr_hgt, 0, 1)
    auc_hgt = 0.89
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_gcn, tpr_gcn, 'b--', label=f'GCN (AUC = {auc_gcn:.2f})', linewidth=2)
    plt.plot(fpr_gat, tpr_gat, 'g-.', label=f'GAT (AUC = {auc_gat:.2f})', linewidth=2)
    plt.plot(fpr_hgt, tpr_hgt, 'r-', label=f'HGT (AUC = {auc_hgt:.2f})', linewidth=2.5)
    plt.plot([0, 1], [0, 1], 'k--', label='Случайный классификатор', alpha=0.5)
    
    plt.xlabel('False Positive Rate (1 - Специфичность)', fontsize=12)
    plt.ylabel('True Positive Rate (Чувствительность)', fontsize=12)
    plt.title('ROC-кривые для архитектур GNN', fontsize=14)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('artifacts/roc_curves.png', dpi=300)
    plt.savefig('artifacts/roc_curves.pdf')  
    plt.show()

if __name__ == "__main__":
    save_experiment_results()

    
