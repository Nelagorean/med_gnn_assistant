"""
Интерактивный медицинский ассистент
"""

import sys
import torch
import numpy as np
from pathlib import Path
from src.data import load_edges_csv, build_hetero_graph
from src.model import HGTLinkPred

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = "data/symptoms_diseases.csv"
GNN_CKPT = "artifacts/hgt_best.pt"

TEMPERATURE = 0.75   # можно менять от 0.6 до 1.0


def entropy(probs: np.ndarray) -> float:
    probs = np.clip(probs, 1e-8, 1.0)
    return -np.sum(probs * np.log(probs))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Загрузка данных и модели...")
    df = load_edges_csv(CSV_PATH)
    data, encoders = build_hetero_graph(df)
    data = data.to(device)

    symptom_names = list(encoders.symptom_le.classes_)
    disease_names = list(encoders.disease_le.classes_)

    checkpoint = torch.load(BASE_DIR / GNN_CKPT, map_location=device)
    model = HGTLinkPred(
        metadata=data.metadata(),
        num_symptoms=len(symptom_names),
        num_diseases=len(disease_names)
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print("\n=== ИНТЕЛЛЕКТУАЛЬНЫЙ МЕДИЦИНСКИЙ АССИСТЕНТ ===")
    print("Стратегия: активный выбор симптомов по энтропии\n")

    known_symptoms = set()      # симптомы с ответом "да"
    asked_symptoms = set()      # все заданные симптомы

    while True:
        with torch.no_grad():
            z = model.encode(data)

            if known_symptoms:
                pos_idx = torch.tensor(list(known_symptoms), dtype=torch.long, device=device)
                patient_vec = z["symptom"][pos_idx].mean(dim=0, keepdim=True)
                logits = (patient_vec * z["disease"]).sum(dim=-1)
                probs = torch.softmax(logits / TEMPERATURE, dim=0).cpu().numpy()
            else:
                probs = np.full(len(disease_names), 1.0 / len(disease_names))

        current_entropy = entropy(probs)
        top3_idx = np.argsort(probs)[-3:][::-1]

        print("\n" + "=" * 75)
        print("Текущие вероятности:")
        for i in top3_idx:
            print(f"  {disease_names[i]:<35} {probs[i]*100:6.1f}%")
        print(f"Неопределённость (энтропия): {current_entropy:.3f}")
        print("=" * 75)

        # Условие остановки — стало мягче
        if len(known_symptoms) >= 2 and current_entropy < 0.70:
            print("\n Диагноз поставлен с высокой уверенностью!")
            break
        if len(known_symptoms) >= 4:   # защита от слишком длинного опроса
            print("\n Диагностика завершена (достигнуто максимальное количество симптомов)")
            break

        # Выбор следующего симптома
        candidates = [i for i in range(len(symptom_names)) if i not in asked_symptoms]
        if not candidates:
            break

        best_symptom = None
        best_expected_h = float('inf')

        for s_idx in candidates[:60]:   # увеличил количество кандидатов
            # Симуляция "да"
            temp_known = known_symptoms | {s_idx}
            pos_idx_yes = torch.tensor(list(temp_known), dtype=torch.long, device=device)
            patient_vec_yes = z["symptom"][pos_idx_yes].mean(dim=0, keepdim=True)
            logits_yes = (patient_vec_yes * z["disease"]).sum(dim=-1)
            probs_yes = torch.softmax(logits_yes / TEMPERATURE, dim=0).cpu().numpy()

            probs_no = probs.copy()

            expected_h = 0.5 * entropy(probs_yes) + 0.5 * entropy(probs_no)

            if expected_h < best_expected_h:
                best_expected_h = expected_h
                best_symptom = s_idx

        sym_name = symptom_names[best_symptom]

        # Вопрос пользователю
        while True:
            ans = input(f"\nЕсть ли у пациента '{sym_name}'? (да/нет/выход): ").strip().lower()
            if ans in ('да', 'yes', 'y'):
                known_symptoms.add(best_symptom)
                asked_symptoms.add(best_symptom)
                break
            elif ans in ('нет', 'no', 'n'):
                asked_symptoms.add(best_symptom)
                break
            elif ans in ('выход', 'exit', 'quit'):
                print("Выход из программы.")
                return
            else:
                print("Пожалуйста, введите 'да', 'нет' или 'выход'.")

    # Финальный вывод
    print("\n" + "="*75)
    print("ФИНАЛЬНЫЙ ДИАГНОЗ")
    print("="*75)
    for i in np.argsort(probs)[-5:][::-1]:   # топ-5
        print(f"  {disease_names[i]:<35} {probs[i]*100:6.1f}%")
    print("="*75)


if __name__ == "__main__":
    main()
