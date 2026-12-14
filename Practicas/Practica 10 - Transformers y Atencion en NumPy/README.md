# Práctica 10 — Transformers y Atención Escalada en NumPy

**Fuente en IA.io:**
- *Transformers — teoría y práctica* (`https://ealcaraz85.github.io/IA.io/#orge8ee45d` — Práctica P1, Máscara causal y Ejercicios)
- *Actividades — Transformers, árboles y redes* (`https://ealcaraz85.github.io/IA.io/#orgb9ce4f1` — Actividades 1, 2, 3, 4, 9 y 14)

## Objetivo

Implementar el núcleo matemático de los **Transformers** únicamente con **NumPy** (*Scaled Dot-Product Attention*, máscara causal, máscara de *padding* y *Multi-Head Attention*), y comprobar experimentalmente las propiedades clave de las actividades del curso: contexto dinámico de palabras ambiguas y escalado por $\sqrt{d_k}$.

## Actividades incluidas

1. **P1 — Atención escalada en NumPy (`scaled_dot_product_attention`):** Reproducción exacta con `T=6, d_k=8`, verificación de suma de filas = 1 y aplicación de máscara causal (`np.tril`).
2. **Actividades 1 y 3 — `EL GATO COME PESCADO`:** Comparación entre atención bidireccional (Encoder / estilo BERT) y atención causal (Decoder / estilo GPT, donde el triángulo superior es estrictamente 0).
3. **Actividad 2 — La palabra ambigua `BANCO` en dos contextos:**
   - Frase A: `FUIMOS AL BANCO DEL RIO` (atención concentrada en `RIO`).
   - Frase B: `FUIMOS AL BANCO A SACAR DINERO` (atención concentrada en `SACAR` y `DINERO`), midiendo cómo cambia el vector contextualizado resultante de `BANCO`.
4. **Actividad 4 — Multi-Head Attention (2 cabezas):** Dos proyecciones con criterios distintos (sintaxis vs semántica) concatenadas y proyectadas.
5. **Actividad 9 — Máscara de padding:** Anulación exacta de tokens `<PAD>` para frases de distinta longitud.
6. **Actividad 14 — Por qué dividir entre $\sqrt{d_k}$:** Experimento con $d_k \in \{4, 16, 64, 256, 512\}$ mostrando cómo sin escalado la entropía de `softmax` colapsa (saturación y gradientes casi nulos).

## Cómo ejecutar

```bash
cd "Inteligencia Artificial/Practicas/Practica 10 - Transformers y Atencion en NumPy"
../.venv/bin/python practica.py
```

## Salidas generadas

- `salidas/atencion_bidireccional_vs_causal.png` — Mapas de calor de atención bidireccional vs máscara causal en `EL GATO COME PESCADO`.
- `salidas/palabra_ambigua_banco.png` — Pesos de atención desde `BANCO` en los dos contextos (río vs dinero).
- `salidas/efecto_escala_sqrt_dk.png` — Entropía de `softmax` y peso máximo con y sin escalado por $\sqrt{d_k}$.
- `salidas/resumen.json` — Matrices, similitudes contextuales y métricas de saturación.
