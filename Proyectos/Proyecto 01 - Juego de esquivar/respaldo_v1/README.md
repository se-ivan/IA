# Juego de esquivar: entrenamiento de un MLP y un árbol de decisión

Esta guía explica cómo ejecutar el juego, guardar ejemplos de tus partidas y entrenar dos modelos de clasificación con esos ejemplos. El flujo aplica aprendizaje supervisado: las características describen el estado del juego (`X`) y la dirección que elegiste en ese fotograma es la etiqueta (`y`).

La guía sigue el flujo de aprendizaje supervisado de **Apuntes de Inteligencia Artificial.md**: preparar datos, separar entrenamiento y prueba, entrenar, evaluar y comparar. En esta versión se adapta la actividad al juego de Pygame que está en esta carpeta.

## 1. Qué aprenderán los modelos

Cada fotograma registrado contiene el estado de dos pelotas, el perseguidor y el jugador. La etiqueta es una de las nueve acciones que elegiste con el teclado.

| Etiqueta | Acción |
| ---: | --- |
| 0 | Quieto |
| 1 | Arriba |
| 2 | Abajo |
| 3 | Izquierda |
| 4 | Derecha |
| 5 | Arriba e izquierda |
| 6 | Arriba y derecha |
| 7 | Abajo e izquierda |
| 8 | Abajo y derecha |

El MLP y el árbol intentan **imitar tus movimientos** al observar estados parecidos. No aprenden por recompensa ni descubren por sí solos cuál es la estrategia óptima: aprenden de los ejemplos que registraste.

Las 12 características que reciben los modelos son:

- Distancia horizontal y vertical de cada pelota al jugador, y velocidad horizontal y vertical de cada pelota.
- Distancia horizontal y vertical del perseguidor al jugador.
- Posición horizontal y vertical del jugador.

El CSV también guarda `move_dx`, `move_dy` y `accion`, que describen la respuesta humana. Esos campos **no** se usan como entrada del modelo, porque revelarían directamente la respuesta. `episodio` identifica cada partida entre colisiones; se usa para separar entrenamiento y prueba, no como característica.

## 2. Requisitos

- Python 3.10 o posterior.
- Terminal (Terminal de macOS funciona bien).
- Los archivos del juego y la carpeta `assets/` de este proyecto.

Abre una terminal en la carpeta que contiene este `README.md`. Si estás un nivel arriba, entra a la carpeta del proyecto:

```bash
cd "proyecto1 (1)"
```

Comprueba que estás en la carpeta correcta:

```bash
ls
```

Debes ver `juego_pygame_esquivar_centro.py`, `entrenar_modelos.py` y `assets/`.

## 3. Crear el entorno e instalar dependencias

Se recomienda usar un entorno virtual para mantener separadas las dependencias del proyecto:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pygame-ce scikit-learn joblib
```

Este proyecto instala **pygame-ce**, una distribución compatible con el código de Pygame. El paquete se llama `pygame-ce`, pero los programas siguen importándolo con `import pygame`. Instala solo una de las dos distribuciones (`pygame` o `pygame-ce`) en cada entorno virtual.

Cuando el entorno esté activo, normalmente verás `(.venv)` al principio de la línea de la terminal. Si abres otra terminal, vuelve a activarlo con `source .venv/bin/activate` antes de ejecutar el juego o el entrenamiento.

## 4. Ejecutar y jugar

Inicia el juego:

```bash
python juego_pygame_esquivar_centro.py
```

En el menú, presiona **M** para iniciar una partida manual. Muévete con las flechas o con **W, A, S, D**. El juego registra la posición y el movimiento elegido en cada fotograma. Cuando haya una colisión, la partida se reinicia y el registro continúa con un nuevo número de episodio.

Controles principales:

| Tecla | Función |
| --- | --- |
| Flechas o W/A/S/D | Mover al jugador en ocho direcciones o quedarse quieto |
| Esc o P | Volver al menú |
| F | Activar o salir de pantalla completa |
| Q | Cerrar el juego |
| 1, desde el menú | Seleccionar y cargar el MLP |
| 2, desde el menú | Seleccionar y cargar el árbol de decisión |
| A, desde el menú | Ejecutar el modelo seleccionado (el predeterminado es MLP) |
| C, desde el menú | Exportar los datos recogidos a CSV |
| M, desde el menú | Iniciar modo manual y borrar el registro que está en memoria |

### Consejos para recopilar datos útiles

1. Juega varias partidas hasta que ocurran varias colisiones. Cada colisión inicia un episodio nuevo.
2. Practica movimientos diferentes, incluidos quedarse quieto y moverse en diagonal. Si solo usas dos o tres acciones, el modelo tendrá pocos ejemplos para aprender las demás.
3. Presiona **Esc** o **P** para volver al menú y luego **C** para guardar.
4. Confirma que apareció `datos_esquivar.csv` en la carpeta del proyecto.
5. Exporta antes de cerrar el juego. La tecla **M** borra los datos de la sesión actual y una nueva exportación reemplaza el CSV existente.

## 5. Entrenar ambos modelos

Desde la terminal, en esta carpeta y con el entorno virtual activado, ejecuta:

```bash
python entrenar_modelos.py
```

El script lee `datos_esquivar.csv`, separa los datos **por episodios** (aproximadamente 80 % para entrenamiento y 20 % para prueba), entrena ambos clasificadores y muestra sus métricas. Separar episodios completos evita evaluar con fotogramas casi idénticos a los que el modelo ya vio durante el entrenamiento.

Se crearán estos archivos:

```text
modelos/
├── mlp.joblib
├── arbol_decision.joblib
└── resultados.json
```

También puedes indicar otro CSV y otra carpeta de salida:

```bash
python entrenar_modelos.py ruta/a/datos_esquivar.csv --salida ruta/a/modelos
```

El CSV debe incluir la columna `episodio`. Si tienes un CSV de una versión anterior del juego, inicia el juego de nuevo, genera los datos y expórtalo otra vez.

Para que el juego encuentre los modelos al pulsar **A**, conserva la carpeta de salida predeterminada `modelos/` dentro de este proyecto. Si entrenas con `--salida` en otra ruta, copia los dos archivos `.joblib` a `modelos/`.

## 6. Probar los modelos dentro del juego

Después de entrenarlos, vuelve a iniciar el juego:

```bash
python juego_pygame_esquivar_centro.py
```

En el menú:

1. Presiona **A** para ejecutar el MLP, que es el modelo seleccionado por defecto; el juego lo carga desde `modelos/mlp.joblib`.
2. Para probar el árbol, presiona **2** y después **A**. El juego lo carga desde `modelos/arbol_decision.joblib`.
3. Confirma el modelo activo en la esquina superior izquierda: debe decir `AUTO MLP` o `AUTO árbol de decisión`.
4. Presiona **Esc** o **P** para volver al menú y cambiar de modelo. Presiona **Q** para cerrar el juego.

Si falta el archivo del modelo, el juego muestra un mensaje y permanece en el menú. Vuelve a ejecutar `python entrenar_modelos.py` y confirma que los archivos estén en `modelos/`.

El modelo decide una acción en cada fotograma usando el estado actual. En modo automático no se añaden muestras nuevas al CSV; para entrenar con más ejemplos, vuelve a jugar en modo manual y exporta los datos.

## 7. Qué hace cada modelo

### MLP (perceptrón multicapa)

El MLP usa una capa de entrada para las 12 características, dos capas ocultas de 64 y 32 neuronas con activación ReLU, y una salida multiclase. Durante el entrenamiento ajusta sus pesos para predecir la acción registrada. El script estandariza las características antes de entrenar, ya que las posiciones, velocidades y distancias tienen escalas distintas.

### Árbol de decisión

El árbol aprende reglas de división sobre las características y asigna una acción a cada hoja. Puede ser más fácil de interpretar que el MLP. El entrenamiento limita su profundidad y el mínimo de ejemplos por hoja para reducir el sobreajuste.

## 8. Interpretar la evaluación

El script muestra tres medidas sobre los episodios reservados para prueba y un informe por acción:

- **Accuracy:** proporción total de acciones que predijo correctamente.
- **Balanced accuracy:** promedio del acierto por clase; ayuda cuando registraste muchas más muestras de unas acciones que de otras.
- **F1 macro:** resume precisión y cobertura dando el mismo peso a cada acción.

Compara estas medidas junto con el informe por clase. Si el accuracy es alto pero el F1 macro es bajo, puede que el modelo esté imitando bien la acción más común y falle en las acciones menos frecuentes. En ese caso, juega más y procura registrar ejemplos variados. El informe completo queda en `modelos/resultados.json`.

## 9. Volver a entrenar

Para entrenar con una nueva sesión, inicia el juego, recopila datos y presiona **C** para exportar. El CSV se reemplaza al exportar; conserva una copia si quieres guardar la sesión anterior. Después vuelve a ejecutar:

```bash
python entrenar_modelos.py
```

Los archivos `.joblib` y `resultados.json` se actualizan con el nuevo entrenamiento.

## 10. Límites de esta versión

- El entrenamiento se ejecuta con `entrenar_modelos.py` desde la terminal. La tecla **T** muestra ese comando; no entrena dentro del juego.
- El modo automático carga y usa los modelos guardados, pero imita las acciones registradas. No calcula por sí mismo qué movimiento maximiza la supervivencia.
- La predicción reproduce decisiones humanas; no indica si una acción fue buena ni garantiza que el jugador sobreviva más tiempo.
- La calidad depende de la variedad y cantidad de partidas. Con pocas partidas, clases ausentes o acciones muy desbalanceadas, las métricas pueden ser bajas o engañosas.

## 11. Problemas frecuentes

| Problema | Solución |
| --- | --- |
| `ModuleNotFoundError: pygame` | Activa `.venv` e instala las dependencias con `python -m pip install pygame-ce scikit-learn joblib`. |
| `SDL.h file not found` al instalar Pygame con Python 3.14 | En este proyecto instala `pygame-ce` en vez de `pygame`: `python -m pip install pygame-ce`. `pygame-ce` publica paquetes precompilados para Python 3.14 en macOS; así no se intenta compilar Pygame localmente ni hace falta instalar SDL por separado. |
| No se encuentra `datos_esquivar.csv` | Juega en modo manual, vuelve al menú y presiona **C**. |
| Faltan columnas, como `episodio` | Ejecuta esta versión del juego y vuelve a exportar el CSV. |
| Se necesitan al menos dos episodios | Juega hasta que haya más de una colisión; después exporta otra vez. |
| El entrenamiento advierte que solo hay una acción | Registra partidas usando varias direcciones. Incluye quieto, verticales, horizontales y diagonales. |
| Al pulsar **A** no encuentra el modelo | Entrena primero y comprueba que exista `modelos/mlp.joblib` o `modelos/arbol_decision.joblib`. Para cambiar al árbol, presiona **2** antes de **A**. |

