#!/usr/bin/env python3
"""Entrena un MLP y un árbol de decisión con partidas exportadas del juego."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


FEATURE_COLUMNS = [
    "ball1_dx",
    "ball1_dy",
    "ball1_vx",
    "ball1_vy",
    "ball2_dx",
    "ball2_dy",
    "ball2_vx",
    "ball2_vy",
    "chase_dx",
    "chase_dy",
    "player_x",
    "player_y",
]

ACTION_NAMES = {
    0: "quieto",
    1: "arriba",
    2: "abajo",
    3: "izq",
    4: "der",
    5: "arr-izq",
    6: "arr-der",
    7: "aba-izq",
    8: "aba-der",
}

REQUIRED_COLUMNS = [*FEATURE_COLUMNS, "move_dx", "move_dy", "accion", "episodio"]


def cargar_datos(csv_path: Path) -> tuple[list[list[float]], list[int], list[int]]:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"No se encontró {csv_path}. Primero juega y exporta el CSV con la tecla C."
        )

    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        missing = [column for column in REQUIRED_COLUMNS if column not in columns]
        if missing:
            raise ValueError(
                "El CSV no tiene las columnas necesarias: "
                + ", ".join(missing)
                + ". Ejecuta la versión actual del juego y vuelve a exportar los datos."
            )

        features: list[list[float]] = []
        actions: list[int] = []
        episodes: list[int] = []
        for row_number, row in enumerate(reader, start=2):
            try:
                features.append([float(row[column]) for column in FEATURE_COLUMNS])
                actions.append(int(row["accion"]))
                episodes.append(int(row["episodio"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"La fila {row_number} contiene un valor vacío o no numérico."
                ) from exc

    if not features:
        raise ValueError("El CSV no contiene partidas. Juega antes de entrenar.")
    invalid_actions = sorted(set(actions) - set(ACTION_NAMES))
    if invalid_actions:
        raise ValueError(f"Hay etiquetas de acción no reconocidas: {invalid_actions}.")
    if len(set(episodes)) < 2:
        raise ValueError(
            "Se necesitan al menos dos episodios completos para separar entrenamiento "
            "y prueba sin mezclar fotogramas de la misma partida. Juega hasta tener "
            "más de una colisión y vuelve a exportar."
        )
    return features, actions, episodes


def separar_por_episodio(
    features: list[list[float]], actions: list[int], episodes: list[int]
) -> tuple[list[int], list[int]]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_indices, test_indices = next(
        splitter.split(features, actions, groups=episodes)
    )
    train_classes = {actions[index] for index in train_indices}
    if len(train_classes) < 2:
        raise ValueError(
            "Los episodios de entrenamiento solo contienen una acción. Juega usando "
            "varias direcciones y registra más partidas antes de entrenar."
        )
    return train_indices.tolist(), test_indices.tolist()


def subconjunto(values: list[Any], indices: list[int]) -> list[Any]:
    return [values[index] for index in indices]


def evaluar(
    nombre: str,
    modelo: Any,
    x_train: list[list[float]],
    y_train: list[int],
    x_test: list[list[float]],
    y_test: list[int],
    output_dir: Path,
) -> dict[str, Any]:
    modelo.fit(x_train, y_train)
    predictions = modelo.predict(x_test).tolist()
    label_ids = list(ACTION_NAMES)
    label_names = [ACTION_NAMES[label] for label in label_ids]
    report = classification_report(
        y_test,
        predictions,
        labels=label_ids,
        target_names=label_names,
        zero_division=0,
        output_dict=True,
    )

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "f1_macro": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "classification_report": report,
    }

    model_path = output_dir / f"{nombre}.joblib"
    joblib.dump(
        {
            "modelo": modelo,
            "caracteristicas": FEATURE_COLUMNS,
            "acciones": ACTION_NAMES,
        },
        model_path,
    )

    print(f"\n=== {nombre.replace('_', ' ').title()} ===")
    print(f"Accuracy:          {metrics['accuracy']:.3f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.3f}")
    print(f"F1 macro:          {metrics['f1_macro']:.3f}")
    print(
        classification_report(
            y_test,
            predictions,
            labels=label_ids,
            target_names=label_names,
            zero_division=0,
        )
    )
    print(f"Modelo guardado en: {model_path}")
    return metrics


def main() -> int:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Entrena y compara un MLP y un árbol con el CSV del juego."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        default=str(project_dir / "datos_esquivar.csv"),
        help="CSV exportado desde el juego (predeterminado: datos_esquivar.csv)",
    )
    parser.add_argument(
        "--salida",
        default=str(project_dir / "modelos"),
        help="carpeta donde guardar modelos y métricas (predeterminado: modelos/)",
    )
    args = parser.parse_args()

    try:
        features, actions, episodes = cargar_datos(Path(args.csv).expanduser())
        train_indices, test_indices = separar_por_episodio(features, actions, episodes)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    x_train = subconjunto(features, train_indices)
    y_train = subconjunto(actions, train_indices)
    x_test = subconjunto(features, test_indices)
    y_test = subconjunto(actions, test_indices)
    train_episodes = sorted({episodes[index] for index in train_indices})
    test_episodes = sorted({episodes[index] for index in test_indices})
    output_dir = Path(args.salida).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fotogramas: {len(features)}")
    print(f"Episodios de entrenamiento: {train_episodes}")
    print(f"Episodios de prueba: {test_episodes}")
    print(f"Acciones registradas: {dict(sorted(Counter(actions).items()))}")
    print("La separación se hace por episodio para no mezclar fotogramas cercanos.")

    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=42,
        ),
    )
    tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=12,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
    )

    all_metrics = {
        "mlp": evaluar(
            "mlp", mlp, x_train, y_train, x_test, y_test, output_dir
        ),
        "arbol_decision": evaluar(
            "arbol_decision", tree, x_train, y_train, x_test, y_test, output_dir
        ),
        "filas": len(features),
        "episodios_entrenamiento": train_episodes,
        "episodios_prueba": test_episodes,
        "acciones_registradas": {
            ACTION_NAMES[action]: count for action, count in sorted(Counter(actions).items())
        },
    }
    metrics_path = output_dir / "resultados.json"
    metrics_path.write_text(
        json.dumps(all_metrics, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    print(f"Resumen de evaluación guardado en: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
