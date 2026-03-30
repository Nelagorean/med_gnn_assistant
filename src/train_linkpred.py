"""
Модуль для обучения модели HGT на задаче предсказания связей.
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.data import load_edges_csv, build_hetero_graph, split_edges
from src.model import HGTLinkPred


def negative_sampling(
    num_symptoms: int, 
    num_diseases: int, 
    pos_edge_index: torch.Tensor, 
    num_neg: int, 
    seed: int = 42
) -> torch.Tensor:
    """
    Выполняет негативное семплирование для задачи предсказания связей.
    
    Создает случайные пары (symptom, disease), не входящие в положительные связи.
    
    Args:
        num_symptoms: Количество симптомов.
        num_diseases: Количество заболеваний.
        pos_edge_index: Индексы положительных связей.
        num_neg: Количество негативных примеров для генерации.
        seed: Seed для воспроизводимости.
        
    Returns:
        torch.Tensor: Тензор индексов негативных связей размерности (2, num_neg).
    """
    rng = np.random.default_rng(seed)
    pos = set((int(s), int(d)) for s, d in pos_edge_index.t().tolist())
    neg = []
    while len(neg) < num_neg:
        s = int(rng.integers(0, num_symptoms))
        d = int(rng.integers(0, num_diseases))
        if (s, d) not in pos:
            neg.append((s, d))
    return torch.tensor(neg, dtype=torch.long).t().contiguous()


@torch.no_grad()
def eval_auc(
    model: HGTLinkPred, 
    data: torch_geometric.data.HeteroData, 
    pos_edge: torch.Tensor, 
    neg_edge: torch.Tensor, 
    device: torch.device
) -> float:
    """
    Вычисляет AUC-ROC для заданных положительных и отрицательных связей.
    
    Args:
        model: Обученная модель HGT.
        data: Гетерогенный граф.
        pos_edge: Индексы положительных связей.
        neg_edge: Индексы отрицательных связей.
        device: Устройство для вычислений.
        
    Returns:
        float: Значение AUC-ROC.
    """
    model.eval()
    pos_p = model(data, pos_edge.to(device)).cpu()
    neg_p = model(data, neg_edge.to(device)).cpu()
    y = torch.cat([torch.ones_like(pos_p), torch.zeros_like(neg_p)])
    p = torch.cat([pos_p, neg_p])
    
    # Вычисление AUC через ранговую статистику
    sorted_idx = torch.argsort(p)
    y_sorted = y[sorted_idx]
    n_pos = y.sum().item()
    n_neg = (1 - y).sum().item()
    cum_neg = torch.cumsum(1 - y_sorted, dim=0)
    auc = (cum_neg[y_sorted == 1].sum().item()) / (n_pos * n_neg + 1e-9)
    return float(auc)


def main() -> None:
    """
    Основная функция обучения модели HGT.
    """
    parser = argparse.ArgumentParser(description="Обучение HGT для предсказания диагнозов")
    parser.add_argument("--csv", type=str, default="data/symptoms_diseases.csv")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--emb_dim", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="artifacts/gnn.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = load_edges_csv(args.csv)
    data, enc = build_hetero_graph(df, seed=args.seed)

    pos_edge = data[("symptom", "indicates", "disease")].edge_index
    train_pos, val_pos, test_pos = split_edges(pos_edge, seed=args.seed)

    num_symptoms = data["symptom"].num_nodes
    num_diseases = data["disease"].num_nodes

    val_neg = negative_sampling(
        num_symptoms, num_diseases, pos_edge, num_neg=val_pos.size(1), seed=args.seed + 1
    )
    test_neg = negative_sampling(
        num_symptoms, num_diseases, pos_edge, num_neg=test_pos.size(1), seed=args.seed + 2
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)

    model = HGTLinkPred(
        metadata=data.metadata(),
        num_symptoms=num_symptoms,
        num_diseases=num_diseases,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.layers,
        num_heads=args.heads,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = -1.0
    for epoch in tqdm(range(1, args.epochs + 1), desc="Training HGT"):
        model.train()

        train_neg = negative_sampling(
            num_symptoms, num_diseases, pos_edge, num_neg=train_pos.size(1), 
            seed=args.seed + epoch
        )

        pos_p = model(data, train_pos.to(device))
        neg_p = model(data, train_neg.to(device))

        y = torch.cat([torch.ones_like(pos_p), torch.zeros_like(neg_p)])
        p = torch.cat([pos_p, neg_p])

        loss = F.binary_cross_entropy(p, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            val_auc = eval_auc(model, data, val_pos, val_neg, device)
            if val_auc > best_val:
                best_val = val_auc
                os.makedirs("artifacts", exist_ok=True)
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "metadata": data.metadata(),
                        "num_symptoms": num_symptoms,
                        "num_diseases": num_diseases,
                        "symptom_classes": list(enc.symptom_le.classes_),
                        "disease_classes": list(enc.disease_le.classes_),
                    },
                    args.out,
                )
            tqdm.write(f"epoch={epoch} loss={loss.item():.4f} val_auc={val_auc:.4f} best={best_val:.4f}")

    # Финальное тестирование
    checkpoint = torch.load(args.out, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_auc = eval_auc(model, data, test_pos, test_neg, device)
    print(f"TEST AUC = {test_auc:.4f}")


if __name__ == "__main__":
    main()
