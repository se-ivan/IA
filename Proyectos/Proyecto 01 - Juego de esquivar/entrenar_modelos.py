#!/usr/bin/env python3
"""Entrena el MLP y el árbol de decisión con tus partidas guardadas.

Los hiperparámetros (capas, tasa de aprendizaje, profundidad, etc.) están en
configuracion.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from caracteristicas import NOMBRES_CARACTERISTICAS, calcular_caracteristicas
from configuracion import (
    ACCIONES,
    AJUSTE_ARBOL_MUESTRAS_HOJA,
    AJUSTE_MARGEN_MINIMO,
    AJUSTE_MLP_PENALIZACION,
    AJUSTE_PLIEGUES,
    ARBOL_CRITERIO,
    ARBOL_MUESTRAS_MINIMAS_HOJA,
    ARBOL_PROFUNDIDAD_MAXIMA,
    AVISO_FRACCION_EN_PARED,
    AVISO_FRACCION_MINIMA_ACCION,
    AVISO_FRACCION_UNA_PARTIDA,
    AVISO_PARTIDAS_MINIMAS,
    CARPETA_DATOS,
    CARPETA_MODELOS,
    COLUMNAS_ESTADO,
    FOTOGRAMAS_POR_BLOQUE,
    MARGEN_PARED,
    MAXIMA_FRACCION_UNA_PARTIDA,
    MLP_ACTIVACION,
    MLP_CAPAS_OCULTAS,
    MLP_EPOCAS_MAXIMAS,
    MLP_EPOCAS_SIN_MEJORA,
    MLP_FRACCION_VALIDACION,
    MLP_OPTIMIZADOR,
    MLP_PARADA_TEMPRANA,
    MLP_PENALIZACION_PESOS,
    MLP_TAMANO_LOTE,
    MLP_TASA_APRENDIZAJE,
    NUCLEOS_VALIDACION,
    PLIEGUES_VALIDACION,
    POCOS_DATOS,
    POCOS_DATOS_ARBOL_MUESTRAS_HOJA,
    POCOS_DATOS_MLP_PENALIZACION,
    SEMILLA,
    VERSION_FORMATO_MODELO,
)

PROJECT_DIR = Path(__file__).resolve().parent
MODELOS_DISPONIBLES = ("mlp", "arbol_decision")
COLUMNAS_REQUERIDAS = [*COLUMNAS_ESTADO, "accion", "episodio"]

# Valores que se prueban en el ajuste automático, por modelo.
AJUSTES = {
    "mlp": [{"mlpclassifier__alpha": a} for a in AJUSTE_MLP_PENALIZACION],
    "arbol_decision": [{"min_samples_leaf": h} for h in AJUSTE_ARBOL_MUESTRAS_HOJA],
}
AJUSTE_POCOS_DATOS = {
    "mlp": {"mlpclassifier__alpha": POCOS_DATOS_MLP_PENALIZACION},
    "arbol_decision": {"min_samples_leaf": POCOS_DATOS_ARBOL_MUESTRAS_HOJA},
}

# Avisos de sklearn que no indican ningún problema.
warnings.filterwarnings("ignore", message=".*y_pred contains classes not in y_true.*")
warnings.filterwarnings("ignore", message=".*batch_size.*")


# ==========================================================================
# 1. Archivos de datos
# ==========================================================================
def todos_los_csvs(project_dir: Path = PROJECT_DIR) -> list[Path]:
    """Todos los archivos de partidas guardados."""
    return sorted((project_dir / CARPETA_DATOS).glob("*.csv"))


def ultimo_csv(project_dir: Path = PROJECT_DIR) -> list[Path]:
    """El archivo de la partida más reciente (por la fecha de su nombre)."""
    csvs = todos_los_csvs(project_dir)
    if not csvs:
        return []

    def fecha(ruta: Path) -> str:
        partes = ruta.stem.split("_")  # partida_AAAAMMDD_HHMMSS
        if len(partes) >= 3 and partes[1].isdigit() and partes[2].isdigit():
            return partes[1] + partes[2]
        return time.strftime("%Y%m%d%H%M%S", time.localtime(ruta.stat().st_mtime))

    return [max(csvs, key=lambda ruta: (fecha(ruta), ruta.name))]


def buscar_csvs(rutas: Iterable[str]) -> list[Path]:
    encontrados: list[Path] = []
    for texto in rutas:
        ruta = Path(texto).expanduser()
        encontrados.extend(sorted(ruta.glob("*.csv")) if ruta.is_dir() else [ruta])
    return encontrados


def _contar_filas(ruta: Path) -> int:
    with ruta.open("rb") as archivo:
        return max(0, sum(1 for _ in archivo) - 1)


def _interpretar_eleccion(texto: str, csvs: list[Path]) -> list[Path]:
    texto = texto.strip().lower()
    if texto in ("", "t", "todos", "todo"):
        return csvs
    elegidos: list[int] = []
    for parte in texto.replace(",", " ").split():
        if "-" in parte:
            desde, hasta = parte.split("-", 1)
            elegidos.extend(range(int(desde), int(hasta) + 1))
        else:
            elegidos.append(int(parte))
    if not elegidos or any(i < 1 or i > len(csvs) for i in elegidos):
        raise ValueError("número fuera de la lista")
    return [csvs[i - 1] for i in dict.fromkeys(elegidos)]


def elegir_csvs(project_dir: Path = PROJECT_DIR) -> list[Path]:
    """Menú en la terminal para elegir con qué archivos entrenar."""
    csvs = todos_los_csvs(project_dir)
    if not csvs:
        return []
    print("Archivos de datos:\n")
    for numero, ruta in enumerate(csvs, start=1):
        print(f"  {numero:>3}. {ruta.name:<34} {_contar_filas(ruta):>8} filas")
    print("\nEscribe números (ej.: 1 3 5-8) o presiona Enter para usar todos.")
    while True:
        try:
            texto = input("¿Con qué archivos entreno? ")
        except EOFError:
            texto = ""
        try:
            return _interpretar_eleccion(texto, csvs)
        except ValueError:
            print(f"No entendí '{texto}'. Usa números del 1 al {len(csvs)} o Enter.")


# ==========================================================================
# 2. Carga y preparación de los datos
# ==========================================================================
def cargar_un_csv(ruta: Path) -> pd.DataFrame:
    df = pd.read_csv(ruta)
    faltan = [c for c in COLUMNAS_REQUERIDAS if c not in df.columns]
    if faltan:
        raise ValueError(f"{ruta.name}: faltan columnas {faltan}.")
    df = df.dropna(subset=COLUMNAS_REQUERIDAS)

    # Los CSV viejos no guardaban el tamaño de la ventana. El centro del jugador
    # va de medio sprite a (ancho - medio sprite), así que min + max = ancho.
    if "ancho" not in df.columns:
        df["ancho"] = df["player_x"].min() + df["player_x"].max()
    if "alto" not in df.columns:
        df["alto"] = df["player_y"].min() + df["player_y"].max()
    if "frame" not in df.columns:
        df["frame"] = df.groupby("episodio").cumcount()

    df["archivo"] = ruta.name
    return df


def ordenar_por_partida(df: pd.DataFrame) -> pd.DataFrame:
    """Deja cada partida junta y en orden de fotograma."""
    partidas = [partida.sort_values("frame") for _, partida in df.groupby(["archivo", "episodio"], sort=False)]
    ordenado = pd.concat(partidas, ignore_index=True)
    ordenado["accion"] = ordenado["accion"].astype(int)
    return ordenado


def grupos_por_bloque(df: pd.DataFrame, largo_bloque: int) -> np.ndarray:
    """Corta cada partida en bloques de tiempo para la validación cruzada."""
    clave = (
        df["archivo"].astype(str)
        + "|"
        + df["episodio"].astype(str)
        + "|"
        + (df["frame"] // largo_bloque).astype(str)
    )
    return pd.factorize(clave)[0]


def grupos_para_ajuste(df: pd.DataFrame, grupos_bloque: np.ndarray) -> np.ndarray:
    """Grupos por partida; si son pocas o una domina, se usan los bloques de tiempo."""
    grupos_partida = pd.factorize(df["archivo"].astype(str) + "|" + df["episodio"].astype(str))[0]
    tamanos = np.bincount(grupos_partida)
    if len(tamanos) < 3 or tamanos.max() > MAXIMA_FRACCION_UNA_PARTIDA * len(grupos_partida):
        return grupos_bloque
    return grupos_partida


def diagnostico(df: pd.DataFrame, conteo: Counter, partidas: pd.Series) -> list[str]:
    """Avisos sobre la calidad de los datos."""
    avisos = []
    total = sum(conteo.values())
    if len(partidas) < AVISO_PARTIDAS_MINIMAS:
        avisos.append(f"Solo {len(partidas)} partidas: intenta llegar a 20 o más.")
    if partidas.max() / total > AVISO_FRACCION_UNA_PARTIDA:
        avisos.append("Una sola partida domina los datos: juega más partidas y más variadas.")
    for accion, nombre in ACCIONES.items():
        if conteo.get(accion, 0) / total < AVISO_FRACCION_MINIMA_ACCION:
            avisos.append(f"Pocos ejemplos de '{nombre}' ({conteo.get(accion, 0)}).")
    jugador_x = df["player_x"] / df["ancho"]
    jugador_y = df["player_y"] / df["alto"]
    en_pared = (
        (jugador_x < MARGEN_PARED) | (jugador_x > 1 - MARGEN_PARED)
        | (jugador_y < MARGEN_PARED) | (jugador_y > 1 - MARGEN_PARED)
    ).mean()
    if en_pared > AVISO_FRACCION_EN_PARED:
        avisos.append(f"El {en_pared:.0%} del tiempo estás pegado a una pared.")
    return avisos


# ==========================================================================
# 3. Modelos
# ==========================================================================
def crear_modelos() -> dict[str, Any]:
    mlp = make_pipeline(
        StandardScaler(),  # pone cada característica en media 0 y desviación 1
        MLPClassifier(
            hidden_layer_sizes=MLP_CAPAS_OCULTAS,
            activation=MLP_ACTIVACION,
            solver=MLP_OPTIMIZADOR,
            learning_rate_init=MLP_TASA_APRENDIZAJE,
            alpha=MLP_PENALIZACION_PESOS,
            batch_size=MLP_TAMANO_LOTE,
            max_iter=MLP_EPOCAS_MAXIMAS,
            early_stopping=MLP_PARADA_TEMPRANA,
            validation_fraction=MLP_FRACCION_VALIDACION,
            n_iter_no_change=MLP_EPOCAS_SIN_MEJORA,
            random_state=SEMILLA,
        ),
    )
    arbol = DecisionTreeClassifier(
        criterion=ARBOL_CRITERIO,
        max_depth=ARBOL_PROFUNDIDAD_MAXIMA,
        min_samples_leaf=ARBOL_MUESTRAS_MINIMAS_HOJA,
        random_state=SEMILLA,
    )
    return {"mlp": mlp, "arbol_decision": arbol}


def elegir_ajuste(nombre, modelo, X, y, grupos, log):
    """Prueba los valores de AJUSTES y se queda con el que mejor predice partidas no vistas."""
    if len(X) < POCOS_DATOS:
        log(f"  Pocos datos ({len(X)} fotogramas): ajuste fijo, sin comparar.")
        return clone(modelo).set_params(**AJUSTE_POCOS_DATOS[nombre])
    n_pliegues = min(AJUSTE_PLIEGUES, len(np.unique(grupos)))
    if n_pliegues < 2:
        return modelo

    mejor_modelo, mejor_acierto = None, -1.0
    for ajuste in AJUSTES[nombre]:
        candidato = clone(modelo).set_params(**ajuste)
        aciertos = [
            accuracy_score(y[prueba], clone(candidato).fit(X[entreno], y[entreno]).predict(X[prueba]))
            for entreno, prueba in GroupKFold(n_splits=n_pliegues).split(X, y, grupos)
        ]
        acierto = float(np.mean(aciertos))
        texto = ", ".join(f"{param.split('__')[-1]}={valor}" for param, valor in ajuste.items())
        log(f"  {nombre} {texto}: acierto {acierto:.3f}")
        if acierto > mejor_acierto + AJUSTE_MARGEN_MINIMO:
            mejor_modelo, mejor_acierto = candidato, acierto
    return mejor_modelo


# ==========================================================================
# 4. Validación cruzada
# ==========================================================================
def metricas(y_real, y_predicho) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_real, y_predicho)),
        "balanced_accuracy": float(balanced_accuracy_score(y_real, y_predicho)),
        "f1_macro": float(
            f1_score(y_real, y_predicho, labels=list(ACCIONES), average="macro", zero_division=0)
        ),
    }


def _entrenar_pliegue(modelo, X_entreno, y_entreno, X_prueba, indices_prueba):
    entrenado = clone(modelo).fit(X_entreno, y_entreno)
    return indices_prueba, entrenado.predict(X_prueba)


def validacion_cruzada(modelo, X, y, grupos, n_pliegues, n_nucleos):
    n_pliegues = min(n_pliegues, len(np.unique(grupos)))
    predicciones = np.empty_like(y)
    salidas = joblib.Parallel(n_jobs=n_nucleos)(
        joblib.delayed(_entrenar_pliegue)(modelo, X[entreno], y[entreno], X[prueba], prueba)
        for entreno, prueba in GroupKFold(n_splits=n_pliegues).split(X, y, grupos)
    )
    por_pliegue = []
    for indices_prueba, predicho in salidas:
        predicciones[indices_prueba] = predicho
        por_pliegue.append(metricas(y[indices_prueba], predicho))
    resumen = {
        nombre: {
            "media": float(np.mean([p[nombre] for p in por_pliegue])),
            "desv": float(np.std([p[nombre] for p in por_pliegue])),
        }
        for nombre in por_pliegue[0]
    }
    return {"resumen": resumen, "predicciones": predicciones, "pliegues": n_pliegues}


# ==========================================================================
# 5. Guardado de versiones
# ==========================================================================
def nombre_de_version(carpeta: Path, pedido: str | None) -> str:
    """Nombre de la carpeta de la versión; nunca reutiliza una que ya existe."""
    nombre = pedido or time.strftime("%Y%m%d_%H%M%S")
    nombre = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in nombre)
    final, numero = nombre, 2
    while (carpeta / final).exists():
        final, numero = f"{nombre}_{numero}", numero + 1
    return final


def guardar_modelo(modelo, nombre: str, nombre_version: str, version_dir: Path, salida: Path, archivos: list[str]) -> None:
    ruta = version_dir / f"{nombre}.joblib"
    paquete = {
        "version": VERSION_FORMATO_MODELO,
        "modelo": modelo,
        "caracteristicas": NOMBRES_CARACTERISTICAS,
        "acciones": ACCIONES,
        "nombre_version": nombre_version,
        "archivos": archivos,
    }
    joblib.dump(paquete, ruta)
    # Copia como "actual" (la que carga el juego con 1/2).
    shutil.copyfile(ruta, salida / f"{nombre}.joblib")


# ==========================================================================
# 6. Entrenamiento
# ==========================================================================
def entrenar(
    csvs: list[Path],
    *,
    salida: Path = PROJECT_DIR / CARPETA_MODELOS,
    version: str | None = None,
    modelos: Iterable[str] = MODELOS_DISPONIBLES,
    validar: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Entrena, guarda una versión nueva y la deja como la actual.

    Devuelve un resumen con el nombre de la versión y las métricas.
    Lanza ValueError si los datos no alcanzan para entrenar.
    """
    # --- Datos ---
    if not csvs:
        raise ValueError("No hay archivos de datos. Juega, vuelve al menú y presiona C.")
    df = ordenar_por_partida(pd.concat([cargar_un_csv(ruta) for ruta in csvs], ignore_index=True))
    if df["accion"].nunique() < 2:
        raise ValueError(
            "Los datos solo tienen una acción. Un clasificador necesita "
            "al menos dos acciones distintas para aprender algo."
        )

    # X: una fila por fotograma con las 40 características. y: la acción que tomaste.
    X = calcular_caracteristicas(df, df["ancho"].to_numpy(), df["alto"].to_numpy())
    y = df["accion"].to_numpy()
    grupos = grupos_por_bloque(df, FOTOGRAMAS_POR_BLOQUE)
    if validar and len(np.unique(grupos)) < 2:
        log("(Pocos datos para validación cruzada: se entrena sin validar.)")
        validar = False

    conteo = Counter(y.tolist())
    partidas = df.groupby(["archivo", "episodio"]).size()
    log(f"Archivos: {', '.join(ruta.name for ruta in csvs)}")
    log(f"Fotogramas: {len(df)}   Partidas: {len(partidas)}")
    log("Acciones: " + ", ".join(f"{ACCIONES[a]} {c / len(y):.0%}" for a, c in sorted(conteo.items())))
    for aviso in diagnostico(df, conteo, partidas):
        log("  ! " + aviso)

    # --- Carpeta de la versión ---
    salida = Path(salida)
    versiones_dir = salida / "versiones"
    nombre_version = nombre_de_version(versiones_dir, version)
    version_dir = versiones_dir / nombre_version
    version_dir.mkdir(parents=True)
    resultados: dict[str, Any] = {
        "version_nombre": nombre_version,
        "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
        "archivos": [ruta.name for ruta in csvs],
        "fotogramas": len(df),
        "partidas": int(len(partidas)),
        "acciones": {ACCIONES[a]: c for a, c in sorted(conteo.items())},
        "modelos": {},
    }

    # --- Entrenar cada modelo ---
    modelos_base = crear_modelos()
    grupos_ajuste = grupos_para_ajuste(df, grupos)
    for nombre in modelos:
        inicio = time.perf_counter()
        log(f"Entrenando {nombre} ...")
        modelo = elegir_ajuste(nombre, modelos_base[nombre], X, y, grupos_ajuste, log)
        ajuste = {
            param.split("__")[-1]: valor
            for param, valor in modelo.get_params().items()
            if param.split("__")[-1] in ("alpha", "min_samples_leaf")
        }
        log(f"  Elegido: {ajuste}")
        resultados["modelos"][nombre] = {"ajuste": ajuste}

        if validar:
            cv = validacion_cruzada(modelo, X, y, grupos, PLIEGUES_VALIDACION, NUCLEOS_VALIDACION)
            resumen = cv["resumen"]
            log(f"=== {nombre} (validación cruzada, {cv['pliegues']} pliegues) ===")
            for metrica in ("accuracy", "balanced_accuracy", "f1_macro"):
                log(f"{metrica:<18} {resumen[metrica]['media']:.3f} ± {resumen[metrica]['desv']:.3f}")
            log(classification_report(
                y, cv["predicciones"], labels=list(ACCIONES), target_names=list(ACCIONES.values()),
                zero_division=0,
            ))
            resultados["modelos"][nombre]["validacion_cruzada"] = resumen

        modelo.fit(X, y)
        guardar_modelo(modelo, nombre, nombre_version, version_dir, salida, resultados["archivos"])
        log(f"{nombre} listo ({time.perf_counter() - inicio:.0f} s)")

    texto = json.dumps(resultados, ensure_ascii=False, indent=2, default=str)
    (version_dir / "info.json").write_text(texto, encoding="utf-8")
    if validar:
        (salida / "resultados.json").write_text(texto, encoding="utf-8")
    log(f"Versión '{nombre_version}' guardada en {version_dir}")
    return resultados


# ==========================================================================
# 7. Línea de comandos
# ==========================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="Entrena el MLP y el árbol de decisión.")
    parser.add_argument("csv", nargs="*", help="CSV o carpetas con CSV (sin nada: el más reciente)")
    parser.add_argument("--todos", action="store_true", help="usar todos los archivos")
    parser.add_argument("--elegir", action="store_true", help="elegir archivos de una lista")
    parser.add_argument("--salida", default=str(PROJECT_DIR / CARPETA_MODELOS))
    parser.add_argument("--version", help="nombre de la versión (predeterminado: fecha y hora)")
    parser.add_argument("--modelos", nargs="+", choices=MODELOS_DISPONIBLES)
    parser.add_argument("--rapido", action="store_true", help="sin validación cruzada")
    args = parser.parse_args()

    if args.csv:
        csvs = buscar_csvs(args.csv)
    elif args.todos:
        csvs = todos_los_csvs()
    elif args.elegir and sys.stdin.isatty():
        csvs = elegir_csvs()
    else:
        csvs = ultimo_csv()

    try:
        entrenar(
            csvs,
            salida=Path(args.salida).expanduser(),
            version=args.version,
            modelos=args.modelos or MODELOS_DISPONIBLES,
            validar=not args.rapido,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print("En el juego: 1 = MLP, 2 = árbol, V = elegir otra versión. También puedes entrenar con T.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
