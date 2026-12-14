# Barcelona Trees AR

*Read in English: [README.md](README.md)*

Apunta con la cámara a las hojas de un árbol de una calle de Barcelona y descubre de qué especie es, con una etiqueta 3D en realidad aumentada.

![La etiqueta sigue a una foto de una encina delante de la webcam](docs/unity_ar_demo.gif)

Este repositorio contiene todo el proyecto: los datos y los modelos de clasificación de imágenes, la API que los sirve y la app de Unity que muestra la respuesta en realidad aumentada. Es un proyecto universitario de la asignatura RAIA (Realidad Aumentada e Inteligencia Artificial).

## Cómo funciona

```
App de RA (Unity) ──foto (JPEG)──▶ FastAPI  POST /process ──▶ modelo CNN
        ▲                                                          │
        └──── JSON: especie, nombres comunes, confianza ◀──────────┘
```

Un panel de [Streamlit](https://streamlit.io/) hace lo mismo desde el navegador, así que cualquiera puede probar el modelo sin Unity. Consulta [Probar el modelo](#probar-el-modelo) y [La app de Unity](#la-app-de-unity).

Si el cliente envía también su ubicación, la API combina la foto con los árboles del inventario de Barcelona que hay alrededor: consulta [Añadir la ubicación](#añadir-la-ubicación).

## Progreso

- [x] Elegir las especies a partir del inventario de árboles de Barcelona
- [x] Reunir y limpiar las fotos de entrenamiento
- [x] Dividirlas en conjuntos de entrenamiento, validación y test
- [x] Modelo clásico de referencia: características de color y textura + SVM
- [x] Transfer learning con una CNN preentrenada (Keras)
- [x] Fine-tuning
- [x] Casi triplicar las fotos de entrenamiento con una segunda descarga
- [x] Servidor FastAPI
- [x] Panel de pruebas en Streamlit
- [x] Publicar el modelo entrenado como release de GitHub
- [x] App de Unity: una plaza virtual para probarla en clase
- [x] Realidad aumentada con Vuforia y la webcam
- [x] Combinar la foto con los árboles que rodean al usuario (ubicación)
- [x] Panel de pruebas: historial guardado entre sesiones y un chatbot con reglas

## Datos

### ¿Qué especies?

El inventario de arbolado de Barcelona de [Open Data BCN](https://opendata-ajuntament.barcelona.cat/) recoge **222.975 árboles**. Sin contar las palmeras, **las 15 especies más comunes suman el 70 % de los árboles**, así que el modelo empieza con esas 15.

![Las 15 especies más comunes de Barcelona](docs/top_species.png)

![Porcentaje de árboles que cubren las especies más comunes](docs/species_coverage.png)

### Fotos

- **Fuente:** fotos *research grade* de [iNaturalist](https://www.inaturalist.org/), solo con licencias abiertas y solo una foto por observación, para que varias fotos casi iguales del mismo árbol no acaben repartidas entre entrenamiento y test. Se descargaron en dos rondas:
  1. **4.500 fotos**, 300 por especie, con [`src/download_inaturalist.py`](src/download_inaturalist.py).
  2. **7.488 más**, hasta 500 por especie, con [`src/download_more_inaturalist.py`](src/download_more_inaturalist.py), que se salta todas las observaciones de la primera ronda para no repetir ninguna foto. De *Styphnolobium japonicum* solo había 488 más.
- **Limpieza a mano:** se quitaron las fotos en las que no se puede identificar el árbol: paisajes de lejos, fotos quemadas por el sol y fotos con el nombre de la especie escrito (el modelo podría aprender a leer el texto en lugar de mirar las hojas). Se mantuvieron los frutos, las flores y la corteza, porque la app también tiene que reconocerlos.
- **Comprobaciones con código:** ningún fichero roto. Se dejaron fuera las fotos de menos de 224 px y 3 fotos con capa de transparencia, y quedan **10.836 fotos** en total.
- **División:** la primera ronda se dividió 70 / 15 / 15, estratificada y con una semilla aleatoria fija, para que cada conjunto mantenga la misma proporción de cada especie. La segunda ronda se añadió **solo a entrenamiento y validación**, así que **el test siguen siendo las mismas 620 fotos** y todos los modelos de la tabla de resultados hacen exactamente el mismo examen. En total: **8.412 de entrenamiento, 1.804 de validación y 620 de test**. La división exacta, y la descarga de la que viene cada foto, está guardada en [`data/processed/splits.csv`](data/processed/splits.csv).

![Fotos por especie que quedaron de la primera descarga](docs/photos_per_species.png)

*Pinus pinea* es la especie que perdió más fotos en las dos rondas (muchas son pinares fotografiados de lejos), así que es la que acaba con menos: 480, frente a entre 670 y 780 de las demás. Los pesos por clase lo compensan durante el entrenamiento.

Las fotos no se guardan en este repositorio. [`data/README.md`](data/README.md) explica cómo descargar todos los datos.

## Resultados

Todos los modelos se comparan con las mismas 620 fotos de test, que se usan una sola vez por modelo.

| Modelo | Fotos de entrenamiento | Top-1 en test | Top-3 en test |
| --- | --- | --- | --- |
| Azar | – | 6,7 % | 20,0 % |
| SVM con características de color y textura | 2.891 | 26,9 % | 54,8 % |
| MobileNetV2 congelada (transfer learning) | 2.891 | 55,2 % | 79,0 % |
| MobileNetV2 con fine-tuning | 2.891 | 63,4 % | 85,2 % |
| MobileNetV2 congelada (transfer learning) | 8.412 | 54,8 % | 78,5 % |
| MobileNetV2 con fine-tuning | 8.412 | **69,4 %** | **90,8 %** |

*Top-3: la especie correcta está entre las tres respuestas más probables del modelo.*

### Modelo clásico de referencia

Una SVM con kernel RBF (C = 10, elegido con el conjunto de validación, y pesos por clase equilibrados) sobre un histograma de color en HSV y características de textura LBP, entrenada con las primeras 2.891 fotos.

**Qué muestra el modelo clásico.** En validación, el color solo llega al 23,2 % y la textura sola al 22,9 %, pero juntos llegan al 29,2 %: aportan información distinta. Aun así, las características hechas a mano no distinguen la mayoría de especies con hojas de un verde parecido. Es el resultado que la CNN tiene que superar.

![Matriz de confusión de la SVM en el conjunto de test](docs/confusion_svm.png)

### Transfer learning y fine-tuning

[MobileNetV2](https://keras.io/api/applications/mobilenet/) es una CNN que ya se entrenó con los 1,4 millones de fotos de ImageNet. Sus capas saben detectar bordes, texturas y formas, así que el modelo las reutiliza y solo añade una capa final nueva para las 15 especies. Se entrena en dos fases, en [`notebooks/04_transfer_learning.ipynb`](notebooks/04_transfer_learning.ipynb):

1. **Base congelada.** MobileNetV2 se queda como está y solo aprende la nueva capa final: 19.215 parámetros de 2,2 millones.
2. **Fine-tuning.** Se descongelan las últimas 54 capas de MobileNetV2 y se entrenan con una tasa de aprendizaje muy pequeña (0,00001), para que se adapten a nuestras fotos de árboles sin olvidar lo que aprendieron. Sus capas BatchNormalization siguen congeladas.

Las dos fases usan aumento de datos (volteos, giros, zoom y contraste al azar), dropout, pesos por clase (*Pinus pinea* tiene menos fotos) y early stopping sobre la pérdida de validación.

![Curvas de entrenamiento de MobileNetV2 con 8.412 fotos, primero congelada y después con fine-tuning](docs/training_curves.png)

**Qué muestran las curvas** (8.412 fotos de entrenamiento). Con la base congelada (en gris), el acierto en validación se para en un 58 % tras solo 4 épocas, y el de entrenamiento no es mayor: la nueva capa final ha aprendido todo lo que puede de unas características fijas. El fine-tuning sube el acierto en validación hasta un 74 %. Después deja de mejorar mientras el de entrenamiento sigue subiendo: el modelo empieza a memorizar las fotos de entrenamiento. El early stopping se queda con la mejor época (el punto) y descarta el resto. La línea discontinua es la SVM en las 620 fotos de validación originales, como referencia.

**Qué aporta el fine-tuning.** Gana casi 15 puntos de top-1 frente al modelo congelado, y mejoran las 15 especies. Los mayores saltos son los de *Cercis siliquastrum* y *Melia azedarach*, cuyo F1 pasa de 0,43 a 0,71 y de 0,47 a 0,73.

### Más fotos

Los primeros modelos se entrenaron con 2.891 fotos. El acierto en validación se había parado en un 65 % mientras el de entrenamiento seguía subiendo hasta el 86 %, así que el límite era la cantidad de datos, no el modelo. Una segunda descarga casi triplicó las fotos de entrenamiento, y se volvió a ejecutar el mismo notebook sin ningún cambio:

- **El modelo congelado no mejora** (55,2 % → 54,8 %, una diferencia de 2 fotos de test). Sus características son fijas y solo aprende la última capa, así que más ejemplos del mismo tipo no le ayudan.
- **El modelo con fine-tuning gana 6 puntos**: de 63,4 % a **69,4 %** en top-1, es decir, 37 fotos de test más acertadas, y de 85,2 % a **90,8 %** en top-3. La distancia entre el acierto de entrenamiento y el de validación se reduce casi a la mitad, de unos 21 a unos 11 puntos.
- **Mejoran 13 de las 15 especies.** Los mayores saltos son los de *Brachychiton populneus* (F1 de 0,53 a 0,69), *Pyrus calleryana* (0,65 → 0,78), *Cupressus sempervirens* y *Pinus halepensis* (+0,12 cada una).

El resultado de test (69,4 %) queda un poco por debajo del de validación (un 74 %). Es lo esperado: el conjunto de validación se usó para elegir la mejor época, así que su resultado es algo optimista.

**Dónde sigue fallando.** Las especies más difíciles son *Quercus ilex* (F1 0,54), que a menudo confunde con *Ligustrum lucidum* porque las dos son perennes de hojas oscuras y brillantes, *Styphnolobium japonicum* (0,57) y *Celtis australis* (0,59), que todavía se mezcla con *Ulmus pumila*. *Ligustrum lucidum* y *Platanus × acerifolia* hacen de respuestas «por defecto»: encuentran el 89 % y el 83 % de sus fotos reales, pero solo el 58 % y el 54 % de las fotos que reciben su nombre lo son de verdad.

**Cuánta seguridad tiene el modelo.** En el conjunto de validación, cuando el modelo está seguro al menos al 70 % (dos tercios de las fotos) acierta el 88 % de las veces, y cuando lo está al menos al 90 % (cerca de la mitad de las fotos), el 95 %. La API lo aprovecha: su campo `sure` solo es verdadero cuando el modelo está seguro al menos al 70 %. Si no, el panel de pruebas muestra el aviso "Not sure" con las tres especies más probables, y la app de Unity hace lo mismo.

![Matriz de confusión de MobileNetV2 con fine-tuning en el conjunto de test](docs/confusion_finetuned.png)

### Añadir la ubicación

El inventario de la ciudad dice dónde está cada uno de sus árboles, así que la ubicación del usuario es una buena pista: si la mayoría de los árboles a menos de 30 m son plátanos, una foto dudosa probablemente también es de un plátano. [`notebooks/05_location.ipynb`](notebooks/05_location.ipynb) combina las dos pistas:

```
puntuación = probabilidad que da la foto × (cuota de la especie entre los árboles del inventario dentro del radio) ^ peso
```

Después las puntuaciones se reescalan para que sumen 1. Cada especie recibe un árbol imaginario cerca, así que el mapa nunca descarta una especie del todo. Sin árboles cerca (fuera de Barcelona, por ejemplo) todas las especies tienen la misma cuota y la respuesta es la de la foto.

Las fotos vienen de iNaturalist y no se hicieron junto a los árboles del inventario, así que la ubicación es **simulada**: cada foto de validación y de test se coloca junto a un árbol del inventario de su misma especie elegido al azar, con 10 m de error de GPS, cinco veces por foto. El radio (30 m) y el peso (4) se eligieron con el conjunto de validación, y el de test se usó una sola vez:

| Método | Top-1 en test | Top-3 en test |
| --- | --- | --- |
| Solo la foto (el modelo) | 69,4 % | 90,8 % |
| Solo el mapa (la especie más común a menos de 30 m) | 65,9 % | 95,6 % |
| Foto + ubicación | **90,5 %** | **99,5 %** |

- **Las dos pistas se complementan.** Ni la foto ni el mapa llegan al 70 % por separado, pero juntas aciertan 9 de cada 10 fotos.
- **Las especies más difíciles son las que más ganan:** *Quercus ilex* pasa de encontrar el 40 % de sus fotos al 86 %, *Styphnolobium japonicum* del 51 % al 88 % y *Celtis australis* del 57 % al 89 %.
- **Con un GPS peor sigue ayudando.** Con 30 m de error de GPS, foto + ubicación llega al 77,0 %.
- **El umbral del 70 % sigue sirviendo.** Con la ubicación, el 94 % de las respuestas son seguras, y de esas acierta el 94 %.
- **La simulación es optimista.** Da por hecho que el árbol está en el inventario (calles y parques, no jardines privados), que el GPS funciona y que la foto es del árbol que tiene al lado el usuario.

![Acierto en validación para cada radio de búsqueda: foto + ubicación, solo el mapa y solo la foto](docs/location_validation.png)

## Probar el modelo

No hace falta entrenar nada: el modelo entrenado está publicado como [release](../../releases/latest).

1. Prepara Python, una sola vez:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows (en macOS / Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```

2. Descarga `mobilenetv2_finetuned.keras` de la [última release](../../releases/latest) y ponlo en la carpeta `models/`.
3. Arranca la API con `python src/api.py`. Tarda alrededor de un minuto en cargar el modelo y después escucha en el puerto 5000. Abre <http://localhost:5000/docs> (o <http://localhost:5000/redoc>) para leer su documentación y probar cada endpoint desde el navegador.
4. En una segunda terminal, con el entorno activado, arranca el panel de pruebas con `streamlit run src/panel.py`. Se abre en <http://localhost:8501>.

### La API

[`src/api.py`](src/api.py) es un servidor [FastAPI](https://fastapi.tiangolo.com/) con cuatro endpoints:

| Endpoint | Qué hace |
| --- | --- |
| `GET /` | Dice si el servidor está en marcha. La app de Unity lo comprueba al empezar una escena. |
| `POST /process` | Recibe una foto (JPEG o PNG) en el campo de formulario `file`, y opcionalmente la ubicación del usuario en `lat` y `lon`, y responde con la especie en JSON. |
| `GET /species` | Las 15 especies que conoce el modelo, de la más común a la menos común (`?sort=name` para ordenarlas alfabéticamente). |
| `GET /species/{name}` | Una especie por su nombre científico, por ejemplo `/species/Celtis_australis`. |

Esta es la parte principal de la respuesta real de `POST /process` a una foto de hojas de plátano:

```json
{
  "species": "Platanus x acerifolia",
  "common_name_es": "Plátano",
  "common_name_ca": "Plàtan",
  "trees_in_barcelona": 43928,
  "confidence": 0.988,
  "sure": true,
  "top3": [
    {"species": "Platanus x acerifolia", "common_name_es": "Plátano", "common_name_ca": "Plàtan", "trees_in_barcelona": 43928, "confidence": 0.988},
    {"species": "Styphnolobium japonicum", "common_name_es": "Acacia del Japón", "common_name_ca": "Acàcia del Japó", "trees_in_barcelona": 10895, "confidence": 0.006},
    {"species": "Pinus pinea", "common_name_es": "Pino piñonero", "common_name_ca": "Pi pinyoner", "trees_in_barcelona": 8232, "confidence": 0.002}
  ]
}
```

- **`sure`** es verdadero cuando la confianza llega al menos a 0,70. En el conjunto de validación, esas respuestas acertaron el 88 % de las veces.
- **Ubicación (opcional).** Con los campos de formulario `lat` y `lon`, la API cuenta los árboles del inventario de cada especie a menos de 30 m (un KDTree los encuentra en microsegundos) y los combina con la foto como en el notebook 05. La respuesta incluye entonces un campo `location` con el número de árboles cercanos, las especies más comunes y lo que decía la foto sola. Sin `lat` y `lon` la respuesta es la misma que antes, así que la app de Unity no necesita ningún cambio. Hacen falta los ficheros del inventario en `data/raw/`; sin ellos la API usa solo la foto, y `GET /` lo indica.
- **Más detalles.** La respuesta también incluye `image` (nombre del fichero, formato, ancho, alto y tamaño de la foto recibida), `processing_ms` y `timestamp`. La app de Unity los ignora; el panel de pruebas los muestra.
- **Los nombres comunes y el número de árboles** salen del inventario de arbolado de la ciudad, exportado por el notebook 01 a [`data/species_info.csv`](data/species_info.csv).
- **La misma preparación que en el entrenamiento.** Cada foto se endereza con la rotación que guardan los móviles en el fichero, se pasa a RGB, se recorta un cuadrado centrado y se reduce a 224 × 224. Si el servidor preparase las fotos de otra forma que en el entrenamiento, el modelo empeoraría sin avisar.
- **Errores claros.** Un fichero vacío, uno que no es una imagen o solo uno de `lat` y `lon` recibe un 400, un fichero de más de 10 MB un 413, y una petición sin el campo `file` o con `lat` o `lon` fuera de rango un 422, cada uno con un `detail` que explica el motivo. Todas las respuestas y errores están descritos en `/docs`, que se genera a partir de los modelos Pydantic del código.
- **Rápida desde la primera foto.** El modelo se carga una sola vez, al arrancar el servidor, y hace una predicción de calentamiento, así que la primera foto va tan rápida como las demás. La foto se lee y el modelo se ejecuta en un hilo aparte, así que mientras tanto el servidor sigue respondiendo a otras peticiones.
- **Accesible desde el móvil.** El servidor escucha en todas las redes del ordenador, así que un móvil en la misma wifi puede llamar a `http://<IP del ordenador>:5000/process`. En Windows, la primera vez hay que permitir Python en el firewall para las redes privadas.

### El panel de pruebas

![Panel de pruebas de Streamlit: una acacia del Japón identificada con un 99 % de confianza, su top 3 y las fotos de la sesión](docs/streamlit_panel.png)

[`src/panel.py`](src/panel.py) es una página de [Streamlit](https://streamlit.io/). No carga el modelo: envía la foto a la API exactamente igual que la app de Unity, así que prueba toda la cadena. La barra lateral muestra si la API está en marcha, y la página tiene seis pestañas:

- **Identify:** sube una foto o hazla con la webcam y pulsa **Identify**. Muestra la especie, la confianza, cuántos árboles de esa especie hay en Barcelona, el tiempo de respuesta, el top 3 y el JSON completo, además de una lista de las fotos identificadas en la sesión. Opcionalmente se puede elegir una ubicación: junto a un árbol del inventario de una especie elegido al azar (simulada, útil para una demo fuera de Barcelona) o unas coordenadas escritas a mano. Un mapa pequeño muestra el punto y los árboles de alrededor, y la respuesta explica qué ha aportado la ubicación.
- **History:** todas las identificaciones hechas con el panel, guardadas en `data/history.csv`, así que siguen ahí después de recargar la página o reiniciar el panel. Muestra cuántas fotos se han identificado, el porcentaje de respuestas seguras, una tabla, un gráfico de las especies más identificadas, una descarga en CSV y un borrado en dos pasos. Solo se guarda la respuesta, nunca la foto.
- **Chat:** un pequeño chatbot que responde preguntas sobre las 15 especies, la última respuesta, el historial y el modelo, en inglés, castellano o catalán. Funciona con reglas, no con un modelo de IA: [`src/chatbot.py`](src/chatbot.py) busca el nombre de una especie o una palabra clave en la pregunta y responde con los datos del propio proyecto, así que no necesita clave de API ni conexión a internet.
- **Map:** dónde están los árboles de una especie en Barcelona, con un punto por cada árbol del inventario de la ciudad. Empieza en la última especie identificada. Necesita los ficheros del inventario en `data/raw/` (consulta [`data/README.md`](data/README.md)).
- **Species:** las 15 especies que conoce el modelo y cuántos árboles de cada una tiene la ciudad.
- **Model:** la tabla de resultados, las curvas de entrenamiento, la matriz de confusión, los resultados con la ubicación y los límites del modelo.

![Pestaña Identify con una ubicación simulada: el punto en un mapa pequeño y lo que han aportado los árboles cercanos a la respuesta](docs/streamlit_location.png)

![Pestaña Chat: preguntas en castellano y en inglés sobre las especies parecidas a la encina y el acierto del modelo](docs/streamlit_chat.png)

![Pestaña Map: las 10.895 acacias del Japón de Barcelona, cada una con un punto verde](docs/streamlit_map.png)

**Un límite a tener en cuenta.** El modelo solo conoce sus 15 especies y siempre elige una de ellas: no puede decir «esto no es un árbol». Una foto de otra cosa recibe uno de los 15 nombres, normalmente con una confianza baja, así que el campo que hay que mirar es `sure`.

## La app de Unity

El proyecto de Unity está en [`unity/BarcelonaTreesAR`](unity/BarcelonaTreesAR). Tiene dos escenas que comparten los mismos scripts: una para enseñar la app en un aula sin árboles y otra con realidad aumentada.

### Plaza: una plaza virtual

![Plaza virtual con una etiqueta verde encima de un árbol y el top 3 a la izquierda](docs/unity_plaza.png)

Doce árboles, cada uno con una foto del conjunto de test en un panel a la altura de los ojos: diez que el modelo acierta con seguridad y dos en los que no está seguro. Te mueves con **W A S D**, miras alrededor manteniendo pulsado el **botón derecho del ratón**, apuntas el visor blanco a una foto y pulsas **Identify** (o la barra espaciadora).

### WebcamAR: realidad aumentada con Vuforia

![Vista de la webcam: un móvil con una foto de tipuana, identificada como Tipuana tipu con un 92 %](docs/unity_webcam_ar.png)

La cámara es una `ARCamera` de [Vuforia](https://developer.vuforia.com/), que muestra la imagen real de la webcam y dibuja encima los objetos 3D. Pones una hoja de verdad, o una foto en el móvil, dentro del visor y pulsas **Identify**:

- **Cualquier hoja o foto** se identifica, y la etiqueta flota delante de la cámara.
- **La foto de la encina** (`Quercus_ilex_412226377.jpg`) es además un `ImageTarget`: Vuforia conoce esa imagen exacta, así que la etiqueta se engancha a ella, la sigue cuando mueves el móvil y se hace más grande o más pequeña al acercarla o alejarla (el GIF de arriba). Vuforia solo encuentra la imagen; la especie la sigue diciendo el modelo.

### Cómo funciona por dentro

1. **Captura.** Al final del fotograma, [`TreeIdentifier.cs`](unity/BarcelonaTreesAR/Assets/Scripts/TreeIdentifier.cs) copia la pantalla, se queda con el cuadrado de dentro del visor y lo codifica como JPEG. Antes se esconde la etiqueta anterior, para que no salga en la foto.
2. **Envío.** Una corutina envía el JPEG a `/process` con `UnityWebRequest`, en el mismo campo de formulario `file` que el panel de pruebas, y lee la respuesta con `JsonUtility`.
3. **Resultado.** Un rayo invisible lanzado desde el centro de la pantalla encuentra el árbol (o la imagen) que hay delante de la cámara. Encima aparece una etiqueta de TextMeshPro (sobre el árbol en la plaza, sobre la foto con la webcam), verde cuando `sure` es verdadero y amarilla con "Not sure" si no lo es, siempre girada hacia la cámara. El top 3 aparece a la izquierda.

Lo que hubo que arreglar por el camino:

- **Colores.** El posprocesado de URP (tonemapping, bloom) cambiaba los colores de las fotos y bajaba la confianza, así que está desactivado en la cámara.
- **Encuadre.** El modelo es sensible a lo que sale en la imagen: enviar la pantalla entera, con cielo y suelo, daba confianzas mucho más bajas. El visor solo envía el cuadrado central.
- **La captura con Vuforia.** En Play Mode, Vuforia deja su textura de webcam de 640 × 480 como objetivo de dibujo activo, así que el script vuelve a apuntar a la pantalla (`RenderTexture.active = null`) antes de capturar.
- **Encontrar la imagen.** El ImageTarget necesita un collider fino del tamaño de la foto. Con una caja mucho más grande que la foto, la cámara puede quedar dentro, y un rayo que empieza dentro de un collider no lo detecta: la etiqueta no se enganchó a la foto hasta que se ajustó la caja. El script también revisa todos los objetos que atraviesa el rayo (`Physics.RaycastAll`), no solo el primero.
- **Seguimiento.** La etiqueta solo se muestra mientras la imagen está de verdad *Tracked*, no cuando Vuforia solo estima dónde está, y [`SmoothFollow.cs`](unity/BarcelonaTreesAR/Assets/Scripts/SmoothFollow.cs) suaviza los pequeños saltos del seguimiento.

### Ejecutarla

1. Arranca la API como en [Probar el modelo](#probar-el-modelo). Unity llama a `http://127.0.0.1:5000/process`, así que las dos cosas tienen que ejecutarse en el mismo ordenador.
2. Abre `unity/BarcelonaTreesAR` con **Unity 6.6** (6000.6.3f1) desde Unity Hub.
3. Abre `Assets/Scenes/Plaza` y pulsa Play.

Para la escena **WebcamAR** también necesitas Vuforia, que no está en este repositorio (es software de PTC, con su propia licencia):

1. Descarga el paquete de Vuforia Engine para Unity del [portal de desarrolladores de Vuforia](https://developer.vuforia.com/downloads/sdk) e impórtalo con **Assets > Import Package > Custom Package**. Hasta entonces, Unity avisa de que falta el paquete de Vuforia.
2. Crea una clave de licencia gratuita en el portal. Selecciona la `ARCamera`, haz clic en **Open Vuforia Engine configuration** y pégala. La clave se guarda en `Assets/Resources/VuforiaConfiguration.asset`, que el `.gitignore` deja fuera de Git: es personal, como una contraseña.
3. Abre `Assets/Scenes/WebcamAR`, pulsa Play y permite el acceso a la webcam.

## Estructura del repositorio

```
barcelona-trees-ar/
├── data/
│   ├── README.md                    cómo descargar los datos
│   ├── species_info.csv             nombres comunes y número de árboles de cada especie
│   ├── history.csv                  identificaciones guardadas por el panel (no están en Git)
│   ├── raw/                         datos originales (no están en Git)
│   └── processed/
│       └── splits.csv               división en entrenamiento / validación / test
├── docs/                            gráficos y capturas de este README
├── models/                          modelos entrenados (no están en Git, ver Releases)
├── notebooks/
│   ├── 01_exploration.ipynb         inventario, elección de especies y ficha de cada una
│   ├── 02_prepare_data.ipynb        revisión de las fotos y división (las dos descargas)
│   ├── 03_classical_baseline.ipynb  características de color + textura y SVM
│   ├── 04_transfer_learning.ipynb   MobileNetV2, congelada y después con fine-tuning
│   └── 05_location.ipynb            cuánto ayudan los árboles que rodean al usuario
├── src/
│   ├── download_inaturalist.py      primera descarga de fotos
│   ├── download_more_inaturalist.py segunda descarga, sin repetir fotos
│   ├── api.py                       servidor FastAPI: entra una foto (y la ubicación), sale la especie
│   ├── panel.py                     panel de Streamlit: identificar, historial, chat, mapa, especies, resultados
│   ├── chatbot.py                   chatbot con reglas de la pestaña Chat del panel
│   └── copy_photos_to_unity.py      copia las fotos de la plaza y escribe sus créditos
├── unity/BarcelonaTreesAR/          proyecto de Unity
│   └── Assets/
│       ├── Scenes/                  Plaza y WebcamAR
│       ├── Scripts/                 scripts de C# (captura, llamada a la API, etiqueta, plaza, cámara)
│       ├── Prefabs/                 Tree y TreeLabel
│       └── Photos/                  12 fotos de test y CREDITS.md
├── README.md                        este README en inglés
├── README.es.md                     este README en español
└── requirements.txt
```

## Entrénalo tú mismo

Con Python preparado como en [Probar el modelo](#probar-el-modelo), descarga los datos siguiendo [`data/README.md`](data/README.md) y ejecuta los notebooks en orden. Las semillas aleatorias están fijadas, así que obtienes la misma división y, en el mismo ordenador, los mismos resultados. El notebook 04 funciona en la CPU de un portátil normal y tarda unas 2 horas.

El notebook 03 (SVM) se ejecutó antes de la segunda descarga. Para repetir su resultado, quédate solo con las filas de `splits.csv` cuyo `source` sea `inaturalist`.

## Fuentes de datos y licencias

- **Inventario de árboles:** Ajuntament de Barcelona, [Open Data BCN](https://opendata-ajuntament.barcelona.cat/), CC BY 4.0.
- **Fotos:** observadores de iNaturalist. Cada foto mantiene su propia licencia Creative Commons (CC0, CC BY, CC BY-NC, CC BY-SA o CC BY-NC-SA). El script de descarga guarda el autor y la licencia de cada foto. Las fotos de entrenamiento no se redistribuyen aquí; solo las 12 fotos de la plaza de Unity, con sus autores y licencias en [`CREDITS.md`](unity/BarcelonaTreesAR/Assets/Photos/CREDITS.md).
- **Vuforia Engine:** PTC. No está incluido; descárgalo y usa tu propia clave de licencia.
- **Código:** licencia MIT, consulta [`LICENSE`](LICENSE).

## Autor

Àlex Coromina Sayós · proyecto de la asignatura RAIA, 2026.
