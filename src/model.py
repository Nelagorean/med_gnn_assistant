"""
Модуль, реализующий архитектуру Heterogeneous Graph Transformer (HGT) 
для задачи предсказания диагнозов.
"""

from __future__ import annotations

from typing import Dict, Tuple, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear


class HGTLinkPred(nn.Module):
    """
    Энкодер на основе Heterogeneous Graph Transformer для предсказания связей.
    
    Использует механизм внимания, специфичный для типов узлов и связей,
    для эффективной обработки гетерогенного медицинского графа знаний.
    
    Attributes:
        num_symptoms: Количество уникальных симптомов.
        num_diseases: Количество уникальных заболеваний.
        emb_dim: Размерность эмбеддингов.
        dropout: Вероятность dropout.
        sym_emb: Embedding слой для симптомов.
        dis_emb: Embedding слой для заболеваний.
        lin_sym: Линейный слой для симптомов.
        lin_dis: Линейный слой для заболеваний.
        convs: Список слоев HGTConv.
        out_sym: Выходной линейный слой для симптомов.
        out_dis: Выходной линейный слой для заболеваний.
    """
    
    def __init__(
        self,
        metadata: Tuple[List[str], List[Tuple[str, str, str]]],
        num_symptoms: int,
        num_diseases: int,
        emb_dim: int = 64,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        """
        Инициализирует модель HGTLinkPred.
        
        Args:
            metadata: Метаданные графа (типы узлов и типы ребер).
            num_symptoms: Количество уникальных симптомов.
            num_diseases: Количество уникальных заболеваний.
            emb_dim: Размерность эмбеддингов (по умолчанию 64).
            hidden_dim: Размерность скрытого слоя (по умолчанию 128).
            num_heads: Количество голов внимания (по умолчанию 4).
            num_layers: Количество слоев HGT (по умолчанию 2).
            dropout: Вероятность dropout (по умолчанию 0.2).
        """
        super().__init__()
        self.num_symptoms = num_symptoms
        self.num_diseases = num_diseases
        self.emb_dim = emb_dim
        self.dropout = dropout

        # Инициализация эмбеддингов
        self.sym_emb = nn.Embedding(num_symptoms, emb_dim)
        self.dis_emb = nn.Embedding(num_diseases, emb_dim)

        self.lin_sym = Linear(emb_dim, hidden_dim)
        self.lin_dis = Linear(emb_dim, hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(HGTConv(hidden_dim, hidden_dim, metadata, heads=num_heads))

        self.out_sym = Linear(hidden_dim, emb_dim)
        self.out_dis = Linear(hidden_dim, emb_dim)

    def encode(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Преобразует индексы узлов в латентные представления.
        
        Args:
            data: Гетерогенный граф в формате HeteroData.
            
        Returns:
            Dict[str, torch.Tensor]: Словарь с эмбеддингами для типов узлов
            'symptom' и 'disease'.
        """
        sym_idx = data["symptom"].x.squeeze(-1)
        dis_idx = data["disease"].x.squeeze(-1)
        
        x_dict = {
            "symptom": self.lin_sym(self.sym_emb(sym_idx)),
            "disease": self.lin_dis(self.dis_emb(dis_idx)),
        }

        for conv in self.convs:
            x_dict = conv(x_dict, data.edge_index_dict)
            x_dict = {
                k: F.dropout(F.relu(v), p=self.dropout, training=self.training) 
                for k, v in x_dict.items()
            }

        return {
            "symptom": self.out_sym(x_dict["symptom"]),
            "disease": self.out_dis(x_dict["disease"]),
        }

    def decode_dot(self, z_src: torch.Tensor, z_dst: torch.Tensor) -> torch.Tensor:
        """
        Скалярное произведение для оценки вероятности связи.
        
        Args:
            z_src: Эмбеддинги узлов-источников.
            z_dst: Эмбеддинги узлов-целей.
            
        Returns:
            torch.Tensor: Вероятности наличия связи после сигмоиды.
        """
        return torch.sigmoid((z_src * z_dst).sum(dim=-1))

    def forward(self, data: HeteroData, edge_index_sd: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход модели.
        
        Args:
            data: Гетерогенный граф.
            edge_index_sd: Индексы ребер между симптомами и заболеваниями.
            
        Returns:
            torch.Tensor: Вероятности наличия связей.
        """
        z = self.encode(data)
        return self.decode_dot(
            z["symptom"][edge_index_sd[0]], 
            z["disease"][edge_index_sd[1]]
        )
