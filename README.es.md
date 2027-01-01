# Robotics Teacher

Convierte materiales que has revisado en datos para entrenar modelos de lenguaje, visión, agentes y control. Un mismo episodio puede producir ejemplos de imitación y de aprendizaje por refuerzo. Las acciones, recompensas y preferencias proceden de la fuente. Cada ejemplo conserva el identificador de origen y se puede verificar contra el índice del lote.

**Versión 0.3.0 · local · Python 3.11 o posterior**. El compilador funciona sin dependencias externas, sin cuentas y sin conexión. Ningún producto personal se importa automáticamente.

## Demostración interactiva

Ejecuta `python3 -m robotics_teacher tour` para recorrer tablas, comprobar qué ocurre al retirar el consentimiento y contrastar modelos sin conexión. El menú está en inglés. `python3 -m robotics_teacher evaluate` reproduce la evaluación independiente sobre demanda horaria de 44 centros sintéticos. En los ocho centros de prueba el error absoluto medio fue de 0,2042 kW para la regresión y 0,3474 kW para la referencia de la misma hora del día anterior. Consulta el [protocolo y sus límites](docs/evaluation.md).

Usa `python3 -m examples.project_records` para proyectar solo las columnas autorizadas de una tabla en conversaciones. Con `compare ANTERIOR ACTUAL` puedes revisar un cambio de lote, detectar movimientos entre particiones y comprobar el historial desde las huellas externas. La propuesta Apache-2.0 espera revisión privada. Consulta [seguridad](SECURITY.md) y [próximos pasos](docs/roadmap.md).

## Primera prueba sin dispositivos

Ejecuta `python3 -m robotics_teacher showcase` desde el repositorio. Genera documentos y señales sintéticos, una conversación con herramienta y 18 episodios simulados. Crea y verifica el lote dos veces, exporta a LIBSVM, reimporta las filas y entrena por descenso de gradiente en CPU. Todos los datos temporales se eliminan al terminar. Para conservarlos usa un directorio nuevo.

```sh
python3 -m robotics_teacher showcase --output private/prueba
python3 -m robotics_teacher inspect private/prueba/sources/release.json
python3 -m robotics_teacher inspect private/prueba/bundle --table train/midtraining/forecast.jsonl --row 0 --manifest private/prueba/sources/release.json
```

La primera ventana apunta a `axis.json#/samples/0`. La entrada mide dos instantes y tres columnas. El objetivo es la fila siguiente, separada del contexto. Se comprueba también la máscara de la respuesta final del asistente. Los mensajes de la herramienta no son objetivos de ese ejemplo.

Se entrenó con 145 filas de 12 episodios. La selección de época usó 35 filas de tres episodios distintos. En los tres episodios de prueba restantes, con 33 filas, el error cuadrático medio fue 0,000295 frente a 0,119908 al predecir la media de entrenamiento. La [gráfica](docs/holdout.svg) muestra la señal simulada. La prueba acredita el recorrido con esta señal, sin inferir resultados para otros datos o robots.

`inspect` permite revisar un manifiesto antes de crear un lote permanente. Muestra rechazos, modalidades, licencias, particiones, vistas y procedencia por fuente. En una consulta de lote, añade `--manifest` para comprobar los originales. Conserva la huella del índice fuera de la carpeta. La distribución pública sigue pendiente de confirmar la titularidad y licencia del proyecto.

## Prueba de cinco minutos

Desde la raíz del proyecto, elige directorios nuevos para la entrada y la salida.

```sh
python3 -m robotics_teacher demo private/example
python3 -m robotics_teacher build private/example/release.json private/bundle
python3 -m robotics_teacher verify private/bundle
python3 -m examples.fit_scalar private/bundle
python3 -m unittest discover -s tests -v
```

La demo genera diez fuentes sintéticas. Se obtienen veinte filas, en once vistas de entrenamiento distintas y tres particiones. La misma observación puede alimentar varias vistas autorizadas.

El último ejemplo de entrenamiento ajusta por mínimos cuadrados una acción escalar a dos observaciones artificiales. Recupera pendiente 1, término independiente 1 y error cuadrático cero sobre esas dos observaciones. Es una prueba de integración, sin valor predictivo demostrado. No hay actuadores conectados.

## Qué produce cada receta

Cada tabla es un JSONL en `<split>/<fase>/<método>.jsonl`. Elige una vista concreta para cada experimento. Mezclar indiscriminadamente todas las tablas sobreponderaría observaciones repetidas.

| Fase | Método | Dato utilizado por el entrenador |
|---|---|---|
| Pretraining | `causal` | `text`, trozos de hasta 4096 bytes UTF-8, con índice del documento y desplazamiento en caracteres |
| Pretraining | `media` | `asset`, bytes originales con modalidad, ruta, tamaño y SHA-256 para un decodificador |
| Midtraining | `continuation` | `prompt` y `completion`, dos fragmentos consecutivos sin generar etiquetas |
| Midtraining | `alignment` | `asset` y `text` con tipo de vínculo para aprendizaje contrastivo o condicionado |
| Midtraining | `temporal_alignment` | Activo y segmento temporal asociado a un texto revisado |
| Midtraining | `forecast` | Contexto multicanal y ventana de futuro observada |
| Posttraining | `sft` | Conversación supervisada, incluidas llamadas y respuestas de herramientas |
| Posttraining | `visual_sft` | Activo y mensajes de pregunta y respuesta aportados |
| Posttraining | `dpo` | Preferencia explícita `prompt`, `chosen`, `rejected` |
| Posttraining | `behavior_cloning` | Observación, instante, índice de paso y acción demostrada |
| Posttraining | `offline_rl` | Transición con estado siguiente, recompensa y final de episodio |

Los métodos y fases son independientes dentro de las [combinaciones admitidas](docs/recipes.md). Puedes indicar por fuente `"phases":{"causal":"midtraining"}`. Los entrenadores pueden reutilizar una vista compatible según los permisos y el objetivo del experimento. El paquete entrega ejemplos previos a tokenización. En una conversación, el entrenador decide qué turnos supervisar y cómo representar cada llamada a herramienta.

## Fuentes propias

1. Crea una copia local revisada de cada fuente y retira contenido no autorizado. Comprueba los permisos, incluidas las personas que aparezcan en medios. La marca `consent` registra tu decisión. El programa no puede certificar derechos ni anonimizar el material.
2. Calcula la huella exacta mediante `python3 -m robotics_teacher fingerprint private/manual.md`.
3. Crea un manifiesto junto a los archivos. Este ejemplo necesita tu huella real y una licencia que corresponda a tu material.
4. Ejecuta `build` con ese manifiesto y una carpeta de salida nueva. Guarda el valor `index_sha256` fuera del lote y pásalo a `verify RUTA --expected-sha256 HUELLA` antes de entrenar.

```json
{
  "schema": "robotics-teacher/release-v1",
  "approved_licenses": ["authored"],
  "sources": [
    {
      "id": "manual-01",
      "group": "banco-A-sesion-01",
      "source_uri": "local:mis-notas/manual-01",
      "kind": "text",
      "path": "manual.md",
      "sha256": "<64 caracteres hexadecimales>",
      "license": "authored",
      "consent": true,
      "methods": ["causal", "continuation"],
      "split": "train"
    }
  ]
}
```

Cada entrada representa una unidad de permiso. `consent`, licencia, grupo y métodos abarcan también las anotaciones, fotogramas y adjuntos de esa entrada. Usa archivos separados cuando cambien los permisos. Evita información personal en los identificadores y las URI, que se conservan en el índice. La URI sirve para atribución y nunca se descarga.

### Importar una exportación de Real World Memory o Workbench

Elige **Exportar** en la ficha de un recuerdo o exporta un cuaderno de Workbench. Revisa antes el JSON que vas a compartir. El siguiente ejemplo supone que tienes autorización para ese contenido original y que todos los datos pertenecen a la misma sesión.

```sh
python3 -m robotics_teacher adapt private/recuerdo.json private/review \
  --consent --license authored --group sesion-01
python3 -m robotics_teacher build private/review/release.json private/review-bundle
python3 -m robotics_teacher verify private/review-bundle
```

Con fuentes sintéticas añade `--origin synthetic`. Para los demás casos usa `observed` o `inferred` según proceda. El valor predeterminado es `unspecified`. Separa los orígenes antes de exportar un conjunto de entrenamiento. El primer comando prepara archivos independientes y un manifiesto de revisión. Comprueba los archivos antes de ejecutar el segundo comando. El adaptador solo abre el JSON indicado. No consulta los datos del navegador. La huella del archivo original y la posición del registro quedan en `source_uri`. Conserva el original en un lugar privado para contrastar la evidencia.

- `memory/v1` selecciona la nota guardada y excluye ubicación, etiquetas, vectores y versiones anteriores. El texto sigue pudiendo contener datos personales.
- `workbench.v1` selecciona las notas registradas de los pasos y piezas y las medidas con su estado real. Excluye borradores, instrucciones y datos de interfaz. Las rectificaciones de piezas se conservan con el texto anterior y sus correcciones en orden. Se omite la alineación con las fotos de la pieza corregida. Con medios autorizados se incluyen las imágenes del antes y el después. No convierte un resultado dudoso en una acción ni en una recompensa.
- Por defecto se omiten los medios y se informa de cuántos se han excluido. Para autorizar también los adjuntos, añade `--include-media` a `adapt`. Se conservan los bytes de fotos y audios embebidos con su huella. Las notas asociadas son `event_note`, nunca una transcripción inferida. Una captura sin texto solo produce `media`.
- Los registros de la misma sesión deben usar el mismo `--group`. Si quieres comprobar solapamientos entre exportaciones, reúne sus declaraciones en un único manifiesto con rutas relativas corregidas antes de compilar. El control de fugas se aplica dentro de cada lote.

### Adaptadores incluidos

| `kind` | Formato de origen |
|---|---|
| `text`, `code` | UTF-8 con BOM opcional. Se conservan las sangrías y los saltos de línea, salvo trozos vacíos. |
| `docx` | Texto de los párrafos de `word/document.xml`. No incluye comentarios, gráficos ni cabeceras. |
| `csv`, `tsv` | Cabecera única y filas uniformes. Cada fila origina un objeto JSON con cadenas. |
| `json`, `jsonl` | JSON canónico por documento o por línea. Cualquier campo autorizado pasa a texto. |
| `toml` | Configuración con valores representables en JSON, hasta 2 MiB. |
| `pdf` | Texto seleccionable, cada página como documento. Instala `python3 -m pip install '.[pdf]'` en un entorno virtual y prueba `python3 -m robotics_teacher showcase --pdf`. Sin OCR, contraseña ni páginas vacías. |
| `timeline` | [Traza de eventos y señales](docs/recipes.md#timeline-example) con unidades, desfase explícito y coincidencia exacta. Los eventos futuros quedan fuera del contexto. |
| `signals` | CSV numérico con primera columna `t` estrictamente creciente. Añade `"context": 32, "horizon": 8` a la entrada. Ventanas sin solaparse, sin interpolar ni completar la cola. |
| `image`, `video`, `audio`, `binary` | Se conservan los bytes. Admite anotaciones en la entrada, descritas abajo. |
| `wearable` | Un evento JSON de Wearables Kit y, en su caso, un archivo cuyo uso se autoriza expresamente. |
| `chat`, `preference`, `episode` | Un objeto JSON por archivo. El generador de la demo ofrece ejemplos completos y editables. |

Para entrenar una continuación, el fragmento requiere al menos 16 caracteres y contenido a ambos lados de su punto medio. Si un método autorizado no puede producir ni una fila, se rechaza la publicación completa.

#### Medios y formatos nuevos

Con `media` se conservan los archivos en `assets/<sha256>`. Para imágenes PNG se leen las dimensiones, para WAV PCM el reloj y los canales, y para contenedores ISO-BMFF la marca de cabecera. Los formatos desconocidos viajan como bytes opacos. El entrenador debe elegir un decodificador adecuado. El tipo MIME es orientativo.

Para `alignment` añade a la fuente `"annotations": {"caption": "…"}` o `{"transcript": "…"}`. Para `visual_sft` aporta `question` y `answer`. Para `temporal_alignment` especifica `"annotations": {"intervals": [{"start_s": 0.25, "stop_s": 0.75, "text": "Se cierra la pinza"}]}`. Los intervalos son semiabiertos. Se verifica el final respecto a la duración en WAV, en los demás formatos el etiquetador debe revisar la duración. Las anotaciones se vinculan a la huella de la declaración.

Para introducir un formato propio añade un adaptador en la aplicación que llama al compilador. Un adaptador recibe bytes y produce documentos de texto. Esta ruta es útil para extraer campos de logs o transformar documentos con un analizador específico.

```python
from robotics_teacher import build

def log_text(raw):
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("OBS "):
            yield line[4:]

build("private/release.json", "private/run-01",
      text_adapters={"my-log-v1": log_text})
```

En la declaración se usaría `"kind": "my-log-v1"` y el método `causal`. Versiona la implementación de ese adaptador junto a los experimentos. El manifiesto nunca carga código por nombre.

#### Wearables, memoria y taller

Un evento puede contener `id`, `source`, `kind`, `occurredAt` en UTC, `text`, `asset` y `metadata`. Debe aportar texto o un archivo. Ejemplo simulado de una sesión que decides liberar.

```json
{"id":"e12","source":"workbench","kind":"snapshot","occurredAt":"2027-01-01T10:00:00Z","asset":"p12.png","text":"Tornillo corto a la izquierda"}
```

La entrada de tipo `wearable` tiene su propia huella para todo el JSON. Cuando el evento tiene `asset` se exige además `"attachment": {"path":"p12.png","kind":"image","sha256":"…"}` en esa misma entrada. La coincidencia de rutas y bytes es obligatoria. El compilador conserva solo el material requerido por los métodos elegidos. Las coordenadas de `metadata` y la hora del evento no se copian al conjunto de ejemplos. El contenido original de fotos, texto y cabeceras EXIF sí puede incluir información privada.

Una nota emitida junto a una captura se marca como `event_note`. El hecho de proceder del mismo evento no garantiza que describa correctamente el contenido visual. Revisa cada asociación antes de usarla como supervisión. No se conectan automáticamente las gafas ni los archivos de memoria.

#### Demostraciones y agentes

Cada paso de un episodio requiere `t`, `observation`, `action`, `next_observation` y `done`. Los tiempos crecen y el estado siguiente coincide exactamente con la siguiente observación. Solo el último paso es terminal. Las recompensas son opcionales para imitación y obligatorias en todos los pasos para RL offline. Si hay recompensas parciales, la entrada se rechaza. Los estados y acciones son JSON y aceptan señales, herramientas y datos discretos.

Para combinar visión y propiocepción se admite `"observation": {"frame_ref":"f1","angles":[0.1,0.2]}`. En la declaración de la fuente añade `"frames":{"f1":{"kind":"image","path":"f1.png","sha256":"…"}}`. Cada referencia emitida se resuelve en un archivo del lote. Un fotograma compartido entre pasos se guarda una sola vez. La comprobación de sincronización de sensores, unidades y calibración corresponde a quien genera la trayectoria.

El adaptador `chat` espera una lista de `messages` con `role` y `content`. Un turno del asistente con `tool` debe ir seguido de un resultado de rol `tool` con el mismo `name`. El último mensaje debe ser del asistente. Las preferencias DPO requieren dos alternativas distintas, proporcionadas por el anotador.

## Consumo y controles

```python
from robotics_teacher import samples

for row in samples("private/bundle", "sft"):
    print(row["source_id"], len(row["messages"]))
```

`samples` usa solo `train` por defecto. Acepta `expected_sha256` y permite solicitar explícitamente `validation` o `test`. El lote incluye las tres particiones disponibles, por lo que su acceso debe ser privado. Cada fila incluye el origen y un ordinal dentro del archivo.

- Si varias fuentes proceden del mismo episodio, comparte el grupo o el identificador `episode_id`. Para derivados de un archivo conserva su huella en `parent_sha256`.
- Agrupa por sesión, documento o sujeto según la unidad de independencia. Si no indicas `split`, el hash estable de `group` asigna a intervalos del 80 %, 10 % y 10 %. En lotes pequeños pueden quedar particiones vacías.
- Dos grupos que comparten una URI, bytes completos, adjuntos emitidos, un ejemplo equivalente o determinados textos o preguntas normalizados en particiones distintas bloquean la compilación. Se aplica una comparación a NFC, minúsculas Unicode y espacios agrupados. No cubre paráfrasis, solapamiento parcial general, recortes ni cambios de resolución. Los duplicados dentro de la misma partición se mantienen.
- Las fuentes y sus adjuntos tienen un límite de 64 MiB por archivo. Las rutas son locales y relativas al manifiesto. Se rechazan enlaces simbólicos en esas rutas. El lote se monta en una carpeta temporal y se comprueba antes de entregarlo en una ruta nueva.
- Al comparar demostraciones y ventanas de predicción, `3` y `3.0` representan el mismo número. Los ejemplos conservan los valores decodificados. En los episodios, `inspect --manifest` comprueba los fotogramas originales que usa la fila elegida.
- `verify` comprueba inventario, huellas, recuentos, referencias y permisos por método. También revisa los límites temporales de los eventos, la continuidad de los episodios, su final y la coincidencia entre las vistas de imitación y RL offline. Sin la huella externa comprueba coherencia interna. El índice no está firmado. Usa fuentes locales de confianza y un único escritor.
- El prototipo no hace OCR, reconocimiento de voz, anotación automática, sincronización aprendida de sensores, entrenamiento de modelos grandes ni ejecución sobre robots.

## Exportación numérica

`python3 -m robotics_teacher export-svm private/prueba/bundle private/entrenamiento.svm` proyecta únicamente `behavior_cloning` de entrenamiento y verifica cada fila al volver a leerla. Necesita vectores numéricos de dimensión constante y una acción de dimensión uno. Conserva el informe para localizar la misma línea del JSONL. Para evaluar, selecciona `--split validation` o `--split test` explícitamente. Con NumPy instalado puedes probar `python3 -m examples.fit_numpy private/prueba`.

## Integración opcional con AI Lab

El puente genera únicamente texto de entrenamiento para el [contrato de ingesta de model-data](https://github.com/alvarovillalbaa/model-data/blob/main/docs/specs/ingestion-v1.md). Admite de 2 a 128 filas en 2 MiB. La preparación por tokens, las plantillas y el empaquetado corresponden al consumidor.

```sh
python3 -m robotics_teacher export-model-data private/bundle private/training.jsonl
PYTHONPATH=../model-data/src python3 -m examples.model_data_smoke private/training.jsonl HUELLA
```

Usa la huella que devuelve el primer comando. El segundo requiere el repositorio externo y una política de prueba ajustada a los dos grupos sintéticos del ejemplo. Esa política genera una subdivisión interna de la vista `train` y nunca importa las particiones reservadas.
