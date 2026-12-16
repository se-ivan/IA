#!/usr/bin/env python3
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
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from caracteristicas import (
    ACCION_A_DIRS,
    ACCIONES,
    COLUMNAS_CRUDAS,
    DIRS_A_ACCION,
    NOMBRES_CARACTERISTICAS,
    ModeloFactorizado,
    calcular_caracteristicas,
)

PROJECT_DIR = Path(__file__).resolve().parent
VERSION_MODELO = 2
MODELOS_DISPONIBLES = ("mlp", "arbol_decision")
COLUMNAS_REQUERIDAS = [*COLUMNAS_CRUDAS, "accion", "episodio"]
# Avisos de sklearn cuando una acción rara no aparece en un pliegue de prueba.
warnings.filterwarnings("ignore", message=".*y_pred contains classes not in y_true.*")


# --------------------------------------------------------------------------
# Archivos de datos
# --------------------------------------------------------------------------
def todos_los_csvs(project_dir: Path = PROJECT_DIR) -> list[Path]:
    """Todos los archivos de partidas guardados, en una sola lista."""
    encontrados: list[Path] = []
    for carpeta in ("datos", "datos_experto"):
        encontrados += sorted((project_dir / carpeta).glob("*.csv"))
    viejo = project_dir / "datos_esquivar.csv"
    if viejo.is_file():
        encontrados.append(viejo)
    return encontrados


def buscar_csvs(rutas: Iterable[str]) -> list[Path]:
    encontrados: list[Path] = []
    for r in rutas:
        p = Path(r).expanduser()
        encontrados.extend(sorted(p.glob("*.csv")) if p.is_dir() else [p])
    return encontrados


def _filas(ruta: Path) -> int:
    with ruta.open("rb") as f:
        return max(0, sum(1 for _ in f) - 1)


def _interpretar_eleccion(texto: str, csvs: list[Path]) -> list[Path]:
    texto = texto.strip().lower()
    if texto in ("", "t", "todos", "todo"):
        return csvs
    elegidos: list[int] = []
    for parte in texto.replace(",", " ").split():
        if "-" in parte:
            a, b = parte.split("-", 1)
            elegidos.extend(range(int(a), int(b) + 1))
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
    for i, c in enumerate(csvs, start=1):
        print(f"  {i:>3}. {c.name:<34} {_filas(c):>8} filas")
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


# --------------------------------------------------------------------------
# Carga y preparación
# --------------------------------------------------------------------------
def cargar_un_csv(ruta: Path) -> pd.DataFrame:
    df = pd.read_csv(ruta)
    faltan = [c for c in COLUMNAS_REQUERIDAS if c not in df.columns]
    if faltan:
        raise ValueError(f"{ruta.name}: faltan columnas {faltan}.")
    df = df.dropna(subset=COLUMNAS_REQUERIDAS)

    # Los CSV viejos no guardaban el tamaño de la ventana. El centro del jugador
    # va de medio sprite a (ancho - medio sprite), así que min + max
    # reconstruye el ancho y el alto de la ventana.
    if "ancho" not in df.columns:
        df["ancho"] = df["player_x"].min() + df["player_x"].max()
    if "alto" not in df.columns:
        df["alto"] = df["player_y"].min() + df["player_y"].max()
    if "frame" not in df.columns:
        df["frame"] = df.groupby("episodio").cumcount()
    if "termino_en_choque" not in df.columns:
        ultimo = df["episodio"].max()
        df["termino_en_choque"] = (df["episodio"] != ultimo).astype(int)

    df["archivo"] = ruta.name
    return df


def limpiar(df: pd.DataFrame, inicio: int, antes_choque: int, retraso: int) -> pd.DataFrame:
    """Recortes opcionales por partida. Con todo en 0 se usan todos los fotogramas."""
    partes = []
    for _, g in df.groupby(["archivo", "episodio"], sort=False):
        g = g.sort_values("frame").copy()
        if retraso > 0:
            # Reaccionas unos fotogramas después de ver el peligro: emparejamos
            # el estado de hace `retraso` fotogramas con la acción de ahora.
            g["accion"] = g["accion"].shift(-retraso)
            g = g.iloc[:-retraso] if len(g) > retraso else g.iloc[0:0]
        n = len(g)
        choque = bool(g["termino_en_choque"].iloc[0]) if n else False
        fin = n - antes_choque if choque else n
        partes.append(g.iloc[inicio:max(inicio, fin)])
    limpio = pd.concat(partes, ignore_index=True)
    limpio["accion"] = limpio["accion"].astype(int)
    return limpio


def espejo(df: pd.DataFrame, horizontal: bool, vertical: bool) -> pd.DataFrame:
    """Refleja las partidas como en un espejo (el juego es simétrico)."""
    e = df.copy()
    dirs = np.array([ACCION_A_DIRS[int(a)] for a in e["accion"]])
    if horizontal:
        for c in ("ball1_dx", "ball1_vx", "ball2_dx", "ball2_vx", "chase_dx"):
            e[c] = -e[c]
        e["player_x"] = e["ancho"] - e["player_x"]
        dirs[:, 0] = -dirs[:, 0]
    if vertical:
        for c in ("ball1_dy", "ball1_vy", "ball2_dy", "ball2_vy", "chase_dy"):
            e[c] = -e[c]
        e["player_y"] = e["alto"] - e["player_y"]
        dirs[:, 1] = -dirs[:, 1]
    e["accion"] = [DIRS_A_ACCION[(int(a), int(b))] for a, b in dirs]
    return e


def grupos_por_bloque(df: pd.DataFrame, largo_bloque: int) -> np.ndarray:
    """Corta cada partida en bloques (~10 s) para la validación cruzada."""
    clave = (
        df["archivo"].astype(str)
        + "|"
        + df["episodio"].astype(str)
        + "|"
        + (df["frame"] // largo_bloque).astype(str)
    )
    return pd.factorize(clave)[0]


def diagnostico(df: pd.DataFrame, conteo: Counter, partidas: pd.Series) -> list[str]:
    """Avisos sobre la calidad de los datos."""
    avisos = []
    total = sum(conteo.values())
    if len(partidas) < 15:
        avisos.append(f"Solo {len(partidas)} partidas: intenta llegar a 20 o más.")
    if partidas.max() / total > 0.4:
        avisos.append("Una sola partida domina los datos: juega más partidas y más variadas.")
    for a, nombre in ACCIONES.items():
        if conteo.get(a, 0) / total < 0.03:
            avisos.append(f"Pocos ejemplos de '{nombre}' ({conteo.get(a, 0)}).")
    jx = df["player_x"] / df["ancho"]
    jy = df["player_y"] / df["alto"]
    borde = ((jx < 0.08) | (jx > 0.92) | (jy < 0.08) | (jy > 0.92)).mean()
    if borde > 0.4:
        avisos.append(f"El {borde:.0%} del tiempo estás pegado a una pared.")
    return avisos


# --------------------------------------------------------------------------
# Modelos
# --------------------------------------------------------------------------
def crear_modelos(factorizado: bool = False, balancear: bool = False) -> dict[str, Any]:
    # Balancear clases sube el F1 macro, pero el modelo deja de imitarte: lo
    # obliga a usar acciones raras "por cuota". Por eso está apagado.
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            # Regularización fuerte: sin ella, con pocos datos el MLP "inventa"
            # movimientos en estados que nunca vio (falla la prueba de quedarse
            # quieto). sklearn la divide entre el número de fotogramas, así que
            # con muchos datos casi no estorba.
            alpha=5.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            max_iter=400,
            batch_size=512,
            random_state=42,
        ),
    )
    arbol = DecisionTreeClassifier(
        max_depth=14,
        min_samples_leaf=10,
        class_weight="balanced" if balancear else None,
        random_state=42,
    )
    modelos = {"mlp": mlp, "arbol_decision": arbol}
    if factorizado:
        modelos = {k: ModeloFactorizado(v) for k, v in modelos.items()}
    return modelos


def metricas(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=list(ACCIONES), average="macro", zero_division=0)
        ),
    }


def _entrenar_pliegue(modelo, X_train, y_train, X_test, test):
    m = clone(modelo).fit(X_train, y_train)
    return test, m.predict(X_test)


def validacion_cruzada(modelo, X, y, grupos, k, n_jobs, X_aug=None, y_aug=None, grupos_aug=None):
    k = min(k, len(np.unique(grupos)))
    pred = np.empty_like(y)

    def pliegues():
        for train, test in GroupKFold(n_splits=k).split(X, y, grupos):
            X_train, y_train = X[train], y[train]
            if X_aug is not None:
                # Los espejos de una partida solo entran si esa partida está en
                # entrenamiento; si no, el modelo vería la prueba "reflejada".
                usar = np.isin(grupos_aug, grupos[train])
                X_train = np.vstack([X_train, X_aug[usar]])
                y_train = np.concatenate([y_train, y_aug[usar]])
            yield X_train, y_train, X[test], test

    salidas = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_entrenar_pliegue)(modelo, *d) for d in pliegues()
    )
    por_pliegue = []
    for test, p in salidas:
        pred[test] = p
        por_pliegue.append(metricas(y[test], p))
    resumen = {
        n: {
            "media": float(np.mean([p[n] for p in por_pliegue])),
            "desv": float(np.std([p[n] for p in por_pliegue])),
        }
        for n in por_pliegue[0]
    }
    return {"resumen": resumen, "predicciones": pred, "pliegues": k}


def nombre_de_version(base: Path, pedido: str | None) -> str:
    """Nombre de la carpeta de la versión; nunca reutiliza una que ya existe."""
    nombre = pedido or time.strftime("%Y%m%d_%H%M%S")
    nombre = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in nombre)
    final, n = nombre, 2
    while (base / final).exists():
        final, n = f"{nombre}_{n}", n + 1
    return final


# --------------------------------------------------------------------------
# Entrenamiento (lo usan la terminal, el juego y las pruebas)
# --------------------------------------------------------------------------
def entrenar(
    csvs: list[Path],
    *,
    salida: Path = PROJECT_DIR / "modelos",
    version: str | None = None,
    modelos: Iterable[str] = MODELOS_DISPONIBLES,
    validar: bool = True,
    descartar_inicio: int = 0,
    descartar_antes_choque: int = 0,
    retraso: int = 0,
    espejos: bool = False,
    factorizar: bool = False,
    balancear: bool = False,
    pliegues: int = 5,
    bloque: int = 450,
    nucleos: int = -1,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Entrena, guarda una versión nueva y la deja como la actual.

    Devuelve un resumen con el nombre de la versión y las métricas.
    Lanza ValueError si los datos no alcanzan para entrenar.
    """
    if not csvs:
        raise ValueError("No hay archivos de datos. Juega, vuelve al menú y presiona C.")
    df = pd.concat([cargar_un_csv(p) for p in csvs], ignore_index=True)
    crudo = len(df)
    df = limpiar(df, descartar_inicio, descartar_antes_choque, retraso)
    if df.empty or df["accion"].nunique() < 2:
        raise ValueError(
            "Los datos solo tienen una acción (o ninguna). Un clasificador necesita "
            "al menos dos acciones distintas para aprender algo."
        )

    X = calcular_caracteristicas(df, df["ancho"].to_numpy(), df["alto"].to_numpy())
    y = df["accion"].to_numpy()
    grupos = grupos_por_bloque(df, bloque)
    X_aug = y_aug = grupos_aug = None
    if espejos:
        copias = [espejo(df, h, v) for h, v in ((True, False), (False, True), (True, True))]
        X_aug = np.vstack(
            [calcular_caracteristicas(c, c["ancho"].to_numpy(), c["alto"].to_numpy()) for c in copias]
        )
        y_aug = np.concatenate([c["accion"].to_numpy() for c in copias])
        grupos_aug = np.tile(grupos, 3)
    if validar and len(np.unique(grupos)) < 2:
        log("(Pocos datos para validación cruzada: se entrena sin validar.)")
        validar = False

    conteo = Counter(y.tolist())
    partidas = df.groupby(["archivo", "episodio"]).size()
    log(f"Archivos: {', '.join(p.name for p in csvs)}")
    log(f"Fotogramas: {crudo} (usados: {len(df)})   Partidas: {len(partidas)}")
    log("Acciones: " + ", ".join(f"{ACCIONES[a]} {c / len(y):.0%}" for a, c in sorted(conteo.items())))
    for aviso in diagnostico(df, conteo, partidas):
        log("  ! " + aviso)

    salida = Path(salida)
    versiones_dir = salida / "versiones"
    previos = list(salida.glob("*.joblib")) if salida.is_dir() else []
    if previos and not versiones_dir.exists():
        anteriores = versiones_dir / "anteriores"
        anteriores.mkdir(parents=True)
        for p in previos:
            shutil.copy2(p, anteriores / p.name)
        log("Tus modelos anteriores se guardaron como la versión 'anteriores'.")
    nombre_version = nombre_de_version(versiones_dir, version)
    version_dir = versiones_dir / nombre_version
    version_dir.mkdir(parents=True)

    resultados: dict[str, Any] = {
        "version_nombre": nombre_version,
        "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
        "archivos": [p.name for p in csvs],
        "fotogramas": crudo,
        "fotogramas_usados": len(df),
        "partidas": int(len(partidas)),
        "acciones": {ACCIONES[a]: c for a, c in sorted(conteo.items())},
        "modelos": {},
    }

    todos = crear_modelos(factorizar, balancear)
    etiquetas, nombres = list(ACCIONES), list(ACCIONES.values())
    for nombre in modelos:
        modelo = todos[nombre]
        inicio = time.perf_counter()
        log(f"Entrenando {nombre} ...")
        if validar:
            cv = validacion_cruzada(modelo, X, y, grupos, pliegues, nucleos, X_aug, y_aug, grupos_aug)
            r = cv["resumen"]
            log(f"=== {nombre} (validación cruzada, {cv['pliegues']} pliegues) ===")
            for m in ("accuracy", "balanced_accuracy", "f1_macro"):
                log(f"{m:<18} {r[m]['media']:.3f} ± {r[m]['desv']:.3f}")
            log(
                classification_report(
                    y, cv["predicciones"], labels=etiquetas, target_names=nombres, zero_division=0
                )
            )
            resultados["modelos"][nombre] = {"validacion_cruzada": r}
        if X_aug is not None:
            modelo.fit(np.vstack([X, X_aug]), np.concatenate([y, y_aug]))
        else:
            modelo.fit(X, y)
        ruta = version_dir / f"{nombre}.joblib"
        joblib.dump(
            {
                "version": VERSION_MODELO,
                "modelo": modelo,
                "caracteristicas": NOMBRES_CARACTERISTICAS,
                "acciones": ACCIONES,
                "nombre_version": nombre_version,
                "archivos": resultados["archivos"],
            },
            ruta,
        )
        # Copia como "actual" (la que carga el juego con 1/2). Las versiones
        # anteriores siguen en modelos/versiones/.
        shutil.copyfile(ruta, salida / f"{nombre}.joblib")
        log(f"{nombre} listo ({time.perf_counter() - inicio:.0f} s)")

    texto = json.dumps(resultados, ensure_ascii=False, indent=2, default=str)
    (version_dir / "info.json").write_text(texto, encoding="utf-8")
    if validar:
        (salida / "resultados.json").write_text(texto, encoding="utf-8")
    log(f"Versión '{nombre_version}' guardada en {version_dir}")
    return resultados


# --------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("csv", nargs="*", help="CSV o carpetas con CSV (sin nada: menú)")
    parser.add_argument("--todos", action="store_true", help="usar todos los archivos sin menú")
    parser.add_argument("--salida", default=str(PROJECT_DIR / "modelos"))
    parser.add_argument("--version", help="nombre de la versión (predeterminado: fecha y hora)")
    parser.add_argument("--modelos", nargs="+", choices=MODELOS_DISPONIBLES)
    parser.add_argument("--rapido", action="store_true", help="sin validación cruzada")
    parser.add_argument("--descartar-inicio", type=int, default=0,
                        help="fotogramas a ignorar al inicio de cada partida (predeterminado: 0)")
    parser.add_argument("--descartar-antes-choque", type=int, default=0,
                        help="fotogramas a ignorar antes de cada choque (predeterminado: 0)")
    parser.add_argument("--retraso", type=int, default=0,
                        help="fotogramas de retraso de reacción a compensar")
    parser.add_argument("--espejo", action="store_true", help="x4 datos reflejando las partidas")
    parser.add_argument("--factorizar", action="store_true", help="predecir dx y dy por separado")
    parser.add_argument("--balancear", action="store_true", help="mismo peso a todas las acciones")
    parser.add_argument("--pliegues", type=int, default=5)
    parser.add_argument("--bloque", type=int, default=450)
    parser.add_argument("--nucleos", type=int, default=-1)
    args = parser.parse_args()

    if args.csv:
        csvs = buscar_csvs(args.csv)
    elif args.todos or not sys.stdin.isatty():
        csvs = todos_los_csvs()
    else:
        csvs = elegir_csvs()

    try:
        entrenar(
            csvs,
            salida=Path(args.salida).expanduser(),
            version=args.version,
            modelos=args.modelos or MODELOS_DISPONIBLES,
            validar=not args.rapido,
            descartar_inicio=args.descartar_inicio,
            descartar_antes_choque=args.descartar_antes_choque,
            retraso=args.retraso,
            espejos=args.espejo,
            factorizar=args.factorizar,
            balancear=args.balancear,
            pliegues=args.pliegues,
            bloque=args.bloque,
            nucleos=args.nucleos,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print("En el juego: 1 = MLP, 2 = árbol, V = elegir otra versión. También puedes entrenar con T.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
