"""
Práctica 08 — Procesamiento de Lenguaje Natural con NLTK: Corpus TXT y PDF.

Basada en https://ealcaraz85.github.io/IA.io/:
- NLTK — Cargar un corpus desde archivos de texto y PDF
- NLTK paso a paso — Análisis del corpus «no todos pueden votar»
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
from fpdf import FPDF
from nltk import FreqDist, bigrams
from nltk.classify import NaiveBayesClassifier
from nltk.corpus import stopwords
from nltk.corpus.reader.plaintext import PlaintextCorpusReader
from nltk.tokenize import word_tokenize
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus"
TXT_DIR = CORPUS_DIR / "txt"
PDF_DIR = CORPUS_DIR / "pdf"
OUT_DIR = BASE_DIR / "salidas"

for d in (TXT_DIR, PDF_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)


DOCUMENTOS_TXT = {
    "01_regla_voto_campus.txt": (
        "Reglamento oficial de la encuesta estudiantil del campus. "
        "Solo cuentas institucionales verificadas pueden votar en la encuesta del campus. "
        "Las cuentas nuevas sin correo institucional no pueden votar por seguridad contra bots "
        "y para evitar votos duplicados en la consulta estudiantil."
    ),
    "02_quejas_alumnos_voto.txt": (
        "Varios alumnos expresan quejas porque no todos pueden votar en la encuesta escolar. "
        "Un estudiante comenta que no le deja votar aunque está inscrito este semestre. "
        "Otros alumnos piden abrir el voto a todos sin restricción de cuenta nueva."
    ),
    "03_desmentido_restriccion_voto.txt": (
        "Comunicado de verificación: es falso el rumor de que se canceló el voto estudiantil. "
        "La restricción de voto aplica únicamente a cuentas sin verificar. "
        "Todo alumno con matrícula activa puede votar en la encuesta antes del viernes."
    ),
    "04_intro_agentes_ia.txt": (
        "En inteligencia artificial un agente racional percibe su entorno mediante sensores "
        "y actúa con actuadores para maximizar una medida de desempeño. "
        "La búsqueda heurística como el algoritmo A estrella guía la exploración del espacio de estados."
    ),
    "05_ml_clasico_modelos.txt": (
        "En aprendizaje automático supervisado los algoritmos clásicos como árboles de decisión, "
        "random forest, regresión logística y vecinos cercanos aprenden patrones a partir de datos etiquetados. "
        "Es fundamental separar entrenamiento y prueba y evaluar precisión, recall y matriz de confusión."
    ),
    "06_redes_neuronales_ia.txt": (
        "Las redes neuronales artificiales ajustan sus pesos mediante descenso por gradiente y retropropagación. "
        "Las redes convolucionales analizan imágenes y los modelos transformer emplean atención escalada "
        "para modelar lenguaje natural y secuencias largas."
    ),
}

DOCUMENTOS_PDF = {
    "01_boletin_encuesta_voto.pdf": (
        "Boletin oficial sobre la encuesta del campus. "
        "No todos pueden votar si no verifican primero su cuenta institucional. "
        "Esta medida evita que cuentas automatizadas alteren el resultado del voto estudiantil."
    ),
    "02_guia_rapida_ia_ml.pdf": (
        "Guia rapida de inteligencia artificial y aprendizaje automatico. "
        "Antes de entrenar modelos de clasificacion o regresion conviene realizar analisis exploratorio, "
        "escalar variables numericas y validar el desempeno con metricas adecuadas."
    ),
}


def asegurar_recursos_nltk():
    for rec in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.data.find(
                f"corpora/{rec}" if rec == "stopwords" else f"tokenizers/{rec}"
            )
        except LookupError:
            nltk.download(rec, quiet=True)


def generar_corpus_ejemplo():
    """Escribe archivos .txt en UTF-8 y genera PDFs reales con texto extraíble."""
    for nombre, texto in DOCUMENTOS_TXT.items():
        (TXT_DIR / nombre).write_text(texto + "\n", encoding="utf-8")

    for nombre, texto in DOCUMENTOS_PDF.items():
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 8, texto)
        pdf.output(str(PDF_DIR / nombre))


def pdf_a_texto(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def etiqueta_por_nombre(nombre: str) -> str:
    n = nombre.lower()
    if any(k in n for k in ("voto", "queja", "restric", "desment", "encuesta")):
        return "voto_campus"
    return "ia_ml"


def main():
    print("=" * 72)
    print("PRÁCTICA 08 — PLN CON NLTK: CORPUS EN DISCO (.TXT Y .PDF)")
    print("=" * 72)

    asegurar_recursos_nltk()
    generar_corpus_ejemplo()

    # Stopwords en español conservando 'no' (crucial para frases como 'no pueden votar')
    stop_es = set(stopwords.words("spanish"))
    stop_es.discard("no")

    def tokens_limpios(texto: str) -> list[str]:
        t = texto.lower()
        t = re.sub(r"[^a-záéíóúüñ\s]", " ", t)
        toks = word_tokenize(t, language="spanish")
        return [w for w in toks if w not in stop_es and (len(w) > 2 or w == "no")]

    # --- 1. Cargar .txt con PlaintextCorpusReader ---
    print("\n[1] Carga de corpus .txt con PlaintextCorpusReader")
    # NLTK 3.9+ exige que la carpeta del corpus esté registrada en nltk.data.path
    for ruta_permitida in (str(TXT_DIR.parent), str(TXT_DIR)):
        if ruta_permitida not in nltk.data.path:
            nltk.data.path.append(ruta_permitida)
    corpus_txt = PlaintextCorpusReader(str(TXT_DIR), r".*\.txt", encoding="utf-8")
    stats_txt = {}
    for fid in corpus_txt.fileids():
        n_w = len(corpus_txt.words(fid))
        n_s = len(corpus_txt.sents(fid))
        stats_txt[fid] = {"palabras": n_w, "oraciones": n_s}
        print(f"  {fid:34s} | palabras={n_w:3d} | oraciones={n_s}")

    # --- 2. Extraer texto de .pdf con pypdf ---
    print("\n[2] Extracción de texto desde archivos .pdf con pypdf")
    corpus_pdf = {}
    for ruta in sorted(PDF_DIR.glob("*.pdf")):
        txt = pdf_a_texto(ruta)
        corpus_pdf[ruta.name] = txt
        print(f"  {ruta.name:34s} | caracteres extraídos={len(txt)}")
    assert len(corpus_pdf) == len(DOCUMENTOS_PDF) and all(len(v) > 50 for v in corpus_pdf.values())

    # --- 3. Unificar TXT + PDF y calcular FreqDist + Bigramas ---
    print("\n[3] Corpus unificado (TXT + PDF): FreqDist y Bigramas")
    corpus_mixto: dict[str, str] = {}
    for fid in corpus_txt.fileids():
        corpus_mixto[f"txt:{fid}"] = corpus_txt.raw(fid)
    for nombre, txt in corpus_pdf.items():
        corpus_mixto[f"pdf:{nombre}"] = txt

    por_doc: dict[str, list[str]] = {}
    todos_tokens: list[str] = []
    todos_bigramas: list[tuple[str, str]] = []
    for clave, texto in corpus_mixto.items():
        toks = tokens_limpios(texto)
        por_doc[clave] = toks
        todos_tokens.extend(toks)
        todos_bigramas.extend(list(bigrams(toks)))

    fd_global = FreqDist(todos_tokens)
    fd_bi = FreqDist(todos_bigramas)
    top_palabras = fd_global.most_common(12)
    top_bigramas = [(" ".join(bg), n) for bg, n in fd_bi.most_common(10)]

    print(
        f"  Documentos totales: {len(corpus_mixto)} | "
        f"Tokens limpios: {len(todos_tokens)} | Vocabulario único: {len(fd_global)}"
    )
    print("  Top 10 palabras:")
    for w, n in top_palabras[:10]:
        print(f"    {w:18s} {n}")
    print("  Top 8 bigramas:")
    for bg, n in top_bigramas[:8]:
        print(f"    {bg:28s} {n}")

    # --- 4. Clasificador temático Naive Bayes ---
    print("\n[4] Clasificador temático Naive Bayes (voto_campus vs ia_ml)")

    def extraer_feats(texto: str) -> dict[str, bool]:
        return {f"w_{t}": True for t in tokens_limpios(texto)}

    etiquetados = [
        (extraer_feats(texto), etiqueta_por_nombre(clave))
        for clave, texto in corpus_mixto.items()
    ]
    clf = NaiveBayesClassifier.train(etiquetados)
    print("  Características más informativas:")
    clf.show_most_informative_features(8)

    pruebas = [
        ("no me deja votar en la encuesta del campus", "voto_campus"),
        ("las cuentas sin verificar tienen restricción de voto", "voto_campus"),
        ("entrenar un árbol de decisión con datos y descenso por gradiente", "ia_ml"),
        ("un agente racional usa búsqueda heurística en inteligencia artificial", "ia_ml"),
    ]
    resultados_pruebas = []
    aciertos = 0
    for frase, esperada in pruebas:
        pred = clf.classify(extraer_feats(frase))
        dist = clf.prob_classify(extraer_feats(frase))
        conf = float(dist.prob(pred))
        ok = pred == esperada
        aciertos += int(ok)
        resultados_pruebas.append(
            {"frase": frase, "esperada": esperada, "predicha": pred, "confianza": round(conf, 4), "ok": ok}
        )
        print(f"  [{'OK' if ok else 'ERR'}] '{frase}' -> {pred} (conf={conf:.2%})")

    assert aciertos == len(pruebas), "Todas las frases de prueba deben clasificarse correctamente"

    # --- Gráfica de frecuencias y bigramas ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    pals, cnts = zip(*top_palabras[::-1])
    axes[0].barh(pals, cnts, color="#2563eb")
    axes[0].set_title("Top 12 palabras del corpus unificado (TXT + PDF)")
    axes[0].set_xlabel("Frecuencia")
    axes[0].grid(True, axis="x", alpha=0.3)

    bgs, bcnts = zip(*top_bigramas[:8][::-1])
    axes[1].barh(bgs, bcnts, color="#0d9488")
    axes[1].set_title("Top 8 bigramas (NLTK)")
    axes[1].set_xlabel("Frecuencia")
    axes[1].grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "frecuencias_y_bigramas_nltk.png", dpi=150)
    plt.close(fig)

    resumen = {
        "documentos_txt": stats_txt,
        "documentos_pdf_chars": {k: len(v) for k, v in corpus_pdf.items()},
        "tokens_limpios_total": len(todos_tokens),
        "vocabulario_unico": len(fd_global),
        "top_palabras": [{"palabra": w, "frecuencia": n} for w, n in top_palabras],
        "top_bigramas": [{"bigrama": bg, "frecuencia": n} for bg, n in top_bigramas],
        "pruebas_naive_bayes": resultados_pruebas,
    }
    resumen_path = OUT_DIR / "resumen.json"
    resumen_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
