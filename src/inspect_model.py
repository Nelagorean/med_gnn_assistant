"""
  1. Печатает таблицу torchinfo (слои, параметры, размерности)
  2. Экспортирует модель в формат ONNX — для просмотра в Netron.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear

# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------

class HGTLinkPred(nn.Module):
    def __init__(self, metadata, num_symptoms, num_diseases,
                 emb_dim=64, hidden_dim=128, num_heads=4,
                 num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.sym_emb = nn.Embedding(num_symptoms, emb_dim)
        self.dis_emb = nn.Embedding(num_diseases, emb_dim)
        self.lin_sym = Linear(emb_dim, hidden_dim)
        self.lin_dis = Linear(emb_dim, hidden_dim)
        self.convs = nn.ModuleList([
            HGTConv(hidden_dim, hidden_dim, metadata, heads=num_heads)
            for _ in range(num_layers)
        ])
        self.out_sym = Linear(hidden_dim, emb_dim)
        self.out_dis = Linear(hidden_dim, emb_dim)

    def encode(self, data):
        x_dict = {
            "symptom": self.lin_sym(self.sym_emb(data["symptom"].x.squeeze(-1))),
            "disease": self.lin_dis(self.dis_emb(data["disease"].x.squeeze(-1))),
        }
        for conv in self.convs:
            x_dict = conv(x_dict, data.edge_index_dict)
            x_dict = {k: F.dropout(F.relu(v), p=self.dropout, training=self.training)
                      for k, v in x_dict.items()}
        return {
            "symptom": self.out_sym(x_dict["symptom"]),
            "disease": self.out_dis(x_dict["disease"]),
        }

    def forward(self, data, edge_index_sd):
        z = self.encode(data)
        return torch.sigmoid(
            (z["symptom"][edge_index_sd[0]] * z["disease"][edge_index_sd[1]]).sum(-1)
        )


# ---------------------------------------------------------------------------
# Загрузка чекпоинта
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_PATH = BASE_DIR / "artifacts" / "hgt_best.pt"

if not CKPT_PATH.exists():
    print(f"Файл модели не найден: {CKPT_PATH}")
    print("Сначала обучение: python src/train_linkpred.py")
    sys.exit(1)

print(f"Загрузка модели из {CKPT_PATH} ...")
ckpt = torch.load(CKPT_PATH, map_location="cpu")

num_sym = ckpt["num_symptoms"]
num_dis = ckpt["num_diseases"]
metadata = ckpt["metadata"]

model = HGTLinkPred(
    metadata=metadata,
    num_symptoms=num_sym,
    num_diseases=num_dis,
)
model.load_state_dict(ckpt["model_state"])
model.eval()
print(f"  Симптомов: {num_sym}, болезней: {num_dis}\n")


# ---------------------------------------------------------------------------
# Часть 1: torchinfo — таблица архитектуры
# ---------------------------------------------------------------------------

try:
    from torchinfo import summary
except ImportError:
    print("torchinfo: pip install torchinfo")
    sys.exit(1)

# Создаём минимальный граф для прогона через сеть
def make_dummy_data(num_sym, num_dis, metadata):
    data = HeteroData()
    data["symptom"].x = torch.arange(num_sym, dtype=torch.long).unsqueeze(-1)
    data["disease"].x  = torch.arange(num_dis,  dtype=torch.long).unsqueeze(-1)
    data["symptom"].num_nodes = num_sym
    data["disease"].num_nodes = num_dis

    # Несколько рёбер для прогона
    src = torch.arange(min(20, num_sym), dtype=torch.long)
    dst = torch.arange(min(20, num_dis),  dtype=torch.long)
    data[("symptom", "indicates", "disease")].edge_index = torch.stack([src, dst])

    # co_symptom
    if ("symptom", "co_symptom", "symptom") in metadata[1]:
        co_src = torch.arange(min(10, num_sym), dtype=torch.long)
        co_dst = torch.arange(min(10, num_sym), dtype=torch.long)
        data[("symptom", "co_symptom", "symptom")].edge_index = torch.stack([co_src, co_dst])

    return data

dummy_data = make_dummy_data(num_sym, num_dis, metadata)
dummy_edge = torch.stack([
    torch.arange(min(10, num_sym), dtype=torch.long),
    torch.arange(min(10, num_dis),  dtype=torch.long),
])

print("=" * 70)
print("АРХИТЕКТУРА МОДЕЛИ HGTLinkPred (torchinfo)")
print("=" * 70)

# torchinfo не умеет автоматически работать с HeteroData,
# выводим сводку вручную через именованные модули
summary(model, depth=3, verbose=1,
        row_settings=["var_names"],
        col_names=["num_params", "trainable"])

# Ручной подсчёт параметров по блокам
print("\n" + "=" * 70)
print("ПАРАМЕТРЫ ПО БЛОКАМ")
print("=" * 70)
blocks = {
    "sym_emb (Embedding симптомов)":  model.sym_emb,
    "dis_emb (Embedding болезней)":   model.dis_emb,
    "lin_sym (Linear вход симптомы)": model.lin_sym,
    "lin_dis (Linear вход болезни)":  model.lin_dis,
    "convs[0] (HGTConv слой 1)":      model.convs[0],
    "convs[1] (HGTConv слой 2)":      model.convs[1],
    "out_sym  (Linear выход симптомы)":model.out_sym,
    "out_dis  (Linear выход болезни)": model.out_dis,
}

total = 0
for name, module in blocks.items():
    n = sum(p.numel() for p in module.parameters())
    total += n
    print(f"  {name:<42} {n:>8,} параметров")

print("-" * 70)
print(f"  {'ИТОГО':<42} {total:>8,} параметров")
print("=" * 70)


# ---------------------------------------------------------------------------
# Часть 2: экспорт в ONNX для Netron
# ---------------------------------------------------------------------------

print("\nЭкспорт в ONNX для Netron...")

# Для ONNX нужна простая wrapper-модель без HeteroData
class HGTWrapperForONNX(nn.Module):
    """
    Показывает только «линейную» часть (без графовых свёрток),
    но этого достаточно для визуализации архитектуры в Netron.
    """
    def __init__(self, orig_model: HGTLinkPred):
        super().__init__()
        self.sym_emb = orig_model.sym_emb
        self.dis_emb = orig_model.dis_emb
        self.lin_sym = orig_model.lin_sym
        self.lin_dis = orig_model.lin_dis
        self.out_sym = orig_model.out_sym
        self.out_dis = orig_model.out_dis

    def forward(self, sym_idx: torch.Tensor, dis_idx: torch.Tensor,
                edge_src: torch.Tensor, edge_dst: torch.Tensor) -> torch.Tensor:
        z_sym = self.out_sym(self.lin_sym(self.sym_emb(sym_idx)))
        z_dis = self.out_dis(self.lin_dis(self.dis_emb(dis_idx)))
        return torch.sigmoid((z_sym[edge_src] * z_dis[edge_dst]).sum(-1))


wrapper = HGTWrapperForONNX(model)
wrapper.eval()

sym_idx  = torch.arange(num_sym, dtype=torch.long)
dis_idx  = torch.arange(num_dis,  dtype=torch.long)
edge_src = torch.arange(min(10, num_sym), dtype=torch.long)
edge_dst = torch.arange(min(10, num_dis),  dtype=torch.long)

onnx_path = BASE_DIR / "artifacts" / "hgt_model.onnx"
torch.onnx.export(
    wrapper,
    (sym_idx, dis_idx, edge_src, edge_dst),
    str(onnx_path),
    input_names=["symptom_idx", "disease_idx", "edge_src", "edge_dst"],
    output_names=["link_probability"],
    dynamic_axes={
        "symptom_idx":    {0: "num_symptoms"},
        "disease_idx":    {0: "num_diseases"},
        "edge_src":       {0: "num_edges"},
        "edge_dst":       {0: "num_edges"},
        "link_probability": {0: "num_edges"},
    },
    opset_version=17,
)

print(f"  ONNX-файл сохранён: {onnx_path}")
print()
print("Готово!")