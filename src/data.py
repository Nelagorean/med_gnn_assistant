"""
Модуль для загрузки данных и построения гетерогенного графа медицинских знаний.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Set, List, Optional

import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from torch_geometric.data import HeteroData


# Определение базовой директории проекта
BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Encoders:
    """
    Контейнер для хранения обученных кодировщиков меток.
    
    Attributes:
        symptom_le: LabelEncoder для преобразования названий симптомов в индексы.
        disease_le: LabelEncoder для преобразования кодов МКБ-10 в индексы.
    """
    symptom_le: LabelEncoder
    disease_le: LabelEncoder


def load_edges_csv(path: str) -> pd.DataFrame:
    """
    Загружает данные о связях симптомов и заболеваний из CSV файла.
    
    Args:
        path: Относительный путь к файлу от корня проекта.
        
    Returns:
        pd.DataFrame: DataFrame с колонками 'symptom' и 'disease_icd10'.
        
    Raises:
        FileNotFoundError: Если файл не найден по указанному пути.
        ValueError: Если в CSV отсутствуют обязательные колонки.
    """
    full_path = BASE_DIR / path
    if not full_path.exists():
        raise FileNotFoundError(f"Файл данных не найден по пути: {full_path}")
        
    df = pd.read_csv(full_path)
    
    required_cols = {"symptom", "disease_icd10"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV должен содержать колонки: {required_cols}")
        
    df["symptom"] = df["symptom"].astype(str)
    df["disease_icd10"] = df["disease_icd10"].astype(str)
    return df


def build_hetero_graph(df: pd.DataFrame, seed: int = 42) -> Tuple[HeteroData, Encoders]:
    """
    Строит гетерогенный граф на основе перечня симптомов и диагнозов.
    
    Создает:
        - Узлы 'symptom' и 'disease'
        - Ребра ('symptom', 'indicates', 'disease')
        - Ребра со-встречаемости ('symptom', 'co_symptom', 'symptom')
    
    Args:
        df: DataFrame с колонками 'symptom' и 'disease_icd10'.
        seed: Seed для генератора случайных чисел (для воспроизводимости).
        
    Returns:
        Tuple[HeteroData, Encoders]: Кортеж, содержащий:
            - HeteroData: Построенный гетерогенный граф.
            - Encoders: Обученные кодировщики меток.
    """
    rng = np.random.default_rng(seed)
    symptom_le = LabelEncoder()
    disease_le = LabelEncoder()

    symptom_ids = symptom_le.fit_transform(df["symptom"].values)
    disease_ids = disease_le.fit_transform(df["disease_icd10"].values)

    num_symptoms = len(symptom_le.classes_)
    num_diseases = len(disease_le.classes_)

    data = HeteroData()
    
    # Инициализация узлов
    data["symptom"].num_nodes = num_symptoms
    data["disease"].num_nodes = num_diseases
    
    # Признаки узлов (индексы для Embedding слоя в модели)
    data["symptom"].x = torch.arange(num_symptoms, dtype=torch.long).unsqueeze(-1)
    data["disease"].x = torch.arange(num_diseases, dtype=torch.long).unsqueeze(-1)

    # Основные ребра: симптом -> диагноз
    edge_index_sd = torch.stack([
        torch.tensor(symptom_ids, dtype=torch.long),
        torch.tensor(disease_ids, dtype=torch.long)
    ], dim=0)
    data[("symptom", "indicates", "disease")].edge_index = edge_index_sd

    # Создание ребер со-встречаемости симптомов (в рамках одного заболевания)
    disease_to_symptoms: dict = {}
    for s_id, d_id in zip(symptom_ids.tolist(), disease_ids.tolist()):
        disease_to_symptoms.setdefault(d_id, set()).add(s_id)
        
    co_pairs: Set[Tuple[int, int]] = set()
    for s_set in disease_to_symptoms.values():
        s_list = list(s_set)
        for i in range(len(s_list)):
            for j in range(i + 1, len(s_list)):
                co_pairs.add((s_list[i], s_list[j]))
                co_pairs.add((s_list[j], s_list[i]))

    if co_pairs:
        co_src, co_dst = zip(*list(co_pairs))
        data[("symptom", "co_symptom", "symptom")].edge_index = torch.tensor(
            [co_src, co_dst], dtype=torch.long
        )

    return data, Encoders(symptom_le=symptom_le, disease_le=disease_le)


def split_edges(
    edge_index: torch.Tensor, 
    val_ratio: float = 0.1, 
    test_ratio: float = 0.1, 
    seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Разбивает индексы ребер на обучающую, валидационную и тестовую выборки.
    
    Args:
        edge_index: Тензор индексов ребер размерности (2, num_edges).
        val_ratio: Доля ребер для валидационной выборки (по умолчанию 0.1).
        test_ratio: Доля ребер для тестовой выборки (по умолчанию 0.1).
        seed: Seed для воспроизводимости разбиения.
        
    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Кортеж из трех тензоров
        (train_edges, val_edges, test_edges).
    """
    torch.manual_seed(seed)
    num_edges = edge_index.size(1)
    perm = torch.randperm(num_edges)
    
    n_test = int(num_edges * test_ratio)
    n_val = int(num_edges * val_ratio)
    
    test_idx = perm[:n_test]
    val_idx = perm[n_test:n_test + n_val]
    train_idx = perm[n_test + n_val:]
    
    return edge_index[:, train_idx], edge_index[:, val_idx], edge_index[:, test_idx]
