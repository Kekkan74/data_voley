# Diseño: Modo "Analizar Equipo" (Scouting Multi-Vídeo Nivel Municipal)

**Fecha:** 2026-11-24
**Estado:** Listo para aprobación del usuario (validado con revisión técnica y respuestas cerradas)
**Ámbito:** `data_voley` — Aplicación web local en Windows (`FastAPI` + `HTML/JS` + Python puro)

---

## 1. Intención y Por Qué

Actualmente `data_voley` está centrado en analizar **un único partido** enfocado en el equipo `HOME` (con un modo de demostración que genera rallies aleatorios para cuadrar marcadores). Para preparar partidos de liga municipal (como los Juegos Deportivos Municipales de Madrid, JDM), el entrenador o jugador necesita otra vista distinta: **reunir todo el material disponible de un mismo equipo** (varios enlaces de partidos, el color de camiseta con el que juega ese equipo y las observaciones personales vistas desde fuera) y obtener un diagnóstico claro de **sus fortalezas, sus debilidades y el porqué táctico de cada una** antes del próximo encuentro.

Un punto crítico verificado en la plataforma municipal (`https://partidosstreamingjdm.madrid.es/player/<id>`) es que el servicio de vídeo exige sesión autenticada (`HTTP 401` desde peticiones externas sin sesión), aunque la página HTML sí expone metadatos públicos en `<head>` y el reproductor admite salto temporal mediante `?start=<segundos>`. Por ello, el sistema **no intentará descargar ni procesar fotogramas de vídeos protegidos sin sesión**, sino que combinará:
1. Autocompletado de metadatos públicos y enlaces profundos por minuto (`?start=`) para cada vídeo de JDM (o archivos locales si existen).
2. Etiquetado selectivo ("a tu ritmo") optimizado para nivel municipal mientras el usuario visualiza cada partido, más importación bidireccional (**ambos lados: `HOME` o `AWAY`**) de partidos reales etiquetados en **Analizar Partido**.
3. Observaciones propias del usuario (*"cosas que haya visto yo"*).
4. Un motor de síntesis causal que cruza todos los partidos y las observaciones para explicar **qué** falla o destaca y **por qué** ocurre en pista.

---

## 2. Objetivos, No-Objetivos y Anti-Objetivos

### Objetivos
* **Dos modos claros en cabecera fija:** `1. Analizar Partido` (encuentro único, ampliado para poder analizar e importar tanto `HOME` como `AWAY`) y `2. Analizar Equipo` (scouting multi-vídeo de un equipo objetivo).
* **Ficha persistente de equipo en disco (`data/teams/`):** guardar nombre del equipo, **color de camiseta** (selector visual de color + etiqueta), lista de partidos/material, observaciones propias y jugadas etiquetadas para no perder el trabajo al cerrar la app.
* **Carga de material multi-vídeo:** añadir múltiples enlaces de JDM (`https://partidosstreamingjdm.madrid.es/player/<id>`), enlaces directos o rutas/archivos locales; extraer automáticamente título, fecha, categoría y pabellón públicos de los enlaces JDM (con fallback manual si falla la red) y guardar el minuto de inicio del partido (`start_offset_seconds`) para abrir el vídeo saltando partidos previos.
* **Observaciones propias ("Cosas que he visto yo"):** permitir añadir notas tácticas libres (y opcionalmente etiquetarlas por área: Saque, Recepción, Colocación, Ataque, Bloqueo/Defensa o Rotación) que participen en el informe final.
* **Etiquetado selectivo a tu ritmo + secuencia K1 opcional:** botonera rápida municipal para marcar acciones sueltas sin obligar a anotar todo el partido desde `0-0` hasta `25`, acompañada de una mini-secuencia opcional de 3 pasos (`Recepción → Colocación → Ataque`) cuando el analista quiera enlazar la jugada completa.
* **Importación de `HOME` o `AWAY` desde `Analizar Partido`:** poder seguir y etiquetar jugadas tanto del equipo local (`HOME`) como del rival (`AWAY`) dentro de `Analizar Partido`, y exportar cualquiera de los dos bandos a una ficha de equipo en `Analizar Equipo` (siempre excluyendo datos simulados).
* **Informe "Cookeado" de Fortalezas y Debilidades con el "Por qué":**
  * Cada debilidad y cada fortaleza explica la causa táctica real (causa → efecto en la siguiente acción o en el marcador).
  * Muestra en cuántos partidos/vídeos se repite el patrón (`X/N vídeos`), las métricas concretas, qué observación propia del usuario lo respalda, una recomendación práctica para pista y enlaces directos **`▶ Ver min MM:SS`** al reproductor JDM en `?start=<segundos>`.

### No-Objetivos
* Descargar, capturar pantalla ni sortear el inicio de sesión de páginas protegidas (`partidosstreamingjdm.madrid.es`) para extraer vídeo automáticamente sin intervención humana.
* Requerir librerías pesadas de visión por computador (`opencv-python`, `ultralytics`) o APIs de IA de pago en la nube.
* Identificar jugadores individuales por dorsal mediante OCR o reconocimiento facial.

### Anti-Objetivos (Qué haría fracasar la solución)
* **Mezclar datos simulados en `Analizar Equipo`:** nunca se deben incluir rallies sintéticos (`seed_initial_data`) en los informes de equipo ni al importar desde `Analizar Partido`.
* **Atribuir causalidad falsa entre clics sueltos:** no inventar que una recepción aislada provocó un ataque aislado si no se registraron como secuencia K1 encadenada o mediante etiquetas explícitas de contexto (`En sistema` / `Fuera de sistema`).
* **Perder equipos, vídeos o notas al cerrar la aplicación** o **romper el flujo actual y tests de `Analizar Partido`**.

---

## 3. Restricciones Técnicas

* **Entorno:** 100 % local en Windows (`Python 3.12+`, `FastAPI`, `Pydantic v2`, `HTML/CSS/JS` vanilla), compatible con `python run_app.py` y el ejecutable de escritorio (`DataVoley.exe`).
* **Dependencias:** usar únicamente las librerías ya presentes en `requirements.txt` / entorno (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `requests`, `beautifulsoup4` o parser HTML estándar de Python).
* **Arquitectura:** respetar la separación hexagonal existente:
  * Modelos puros y motor de síntesis multi-partido en Python puro sin dependencias de FastAPI/UI.
  * Adaptador de persistencia local en JSON bajo `data/teams/` y lector público de metadatos JDM encapsulado con timeout y decodificación UTF-8 explícita.
  * Endpoints REST en `src/data_voley/api/server.py` e interfaz web en `src/data_voley/ui/web/index.html`.

---

## 4. Diseño Funcional y Decisiones Tomadas

### 4.1. Navegación Superior en Dos Modos y Soporte de Ambos Lados (`HOME` / `AWAY`)
La barra superior fija incorporará un conmutador principal:
* **`1. Analizar Partido`:** mantiene el estudio de un encuentro individual y se amplía para permitir **ambos lados (`HOME` y `AWAY`)**:
  * En cabecera/controles de `Analizar Partido`, un selector de equipo activo (**`HOME` vs `AWAY`**) define qué bando se muestra en los gráficos/rueda de rotaciones y a qué bando se atribuyen las acciones manuales en pista (`K1_3CLICK`, `QUICK_1CLICK`) y los ajustes de rotación (`initial_rotation` para ambos equipos al iniciar sin simulación).
  * `RallyK1Sequence` incorpora `team: TeamSide = TeamSide.HOME` (manteniendo compatibilidad total con llamadas existentes) y `compute_k1_advanced_analytics` acepta filtro opcional por `team` para calcular métricas K1 de `HOME` o de `AWAY` por separado.
  * El sistema distingue la procedencia de los eventos (`simulado` vs `real/manual`) de forma explícita. El botón **"Guardar este partido en un Equipo"** permite elegir **qué bando guardar (`HOME` o `AWAY`)** y en qué ficha de equipo guardarlo; si el partido solo contiene datos simulados (`auto_analyze=True` sin jugadas reales), advierte y no contamina al equipo con datos sintéticos.
* **`2. Analizar Equipo`:** abre el espacio de scouting multi-vídeo, mostrando en cabecera el equipo seleccionado y su **chapa de color de camiseta** (ej. punto de color + `"Camiseta Azul"`).

### 4.2. Flujo en 2 Pasos dentro de "Analizar Equipo" *(Decisión de diseño)*
Se adopta una organización en **2 pasos/pestañas internas** dentro de `Analizar Equipo` para separar con limpieza la carga/etiquetado del informe final:

#### Paso 1: Ficha del Equipo, Material, Tus Notas y Etiquetado Selectivo ("A tu ritmo")
1. **Selector y Ficha del Equipo:**
   * Crear, seleccionar o eliminar perfiles guardados en `data/teams/`.
   * **Nombre del equipo** y **Color de camiseta** (paleta rápida: Azul, Rojo, Blanco, Negro, Amarillo, Verde, Naranja, Morado + etiqueta libre opcional). El color actúa como referencia visual constante en toda la sesión y en cada vídeo para no equivocar qué bando es tu equipo objetivo tras los cambios de campo.
2. **Material del Equipo (Múltiples Vídeos / Partidos):**
   * Añadir enlaces JDM (`https://partidosstreamingjdm.madrid.es/player/<id>`), enlaces directos o rutas locales.
   * Por cada vídeo se guarda: título legible, fecha/pabellón (si se obtuvieron), URL, `start_offset_seconds` (minuto donde empieza el partido para saltar encuentros anteriores), rol del equipo objetivo en ese partido (`HOME` o `AWAY`, informativo), y marcador opcional por sets.
   * Cada tarjeta muestra cuántas jugadas reales tiene anotadas, su origen (`Etiquetado en Equipo` o `Importado de Analizar Partido`) y un botón para abrir el enlace JDM (arrancando en `start_offset_seconds`) o seleccionarlo como vídeo activo para etiquetar.
3. **Observaciones Propias ("Cosas que he visto yo"):**
   * Formulario rápido para guardar apuntes tácticos en lenguaje natural, con área opcional (`GENERAL`, `SAQUE`, `RECEPCION`, `COLOCACION`, `ATAQUE`, `BLOQUEO_DEFENSA`, `ROTACION`) y tipo (`DEBILIDAD`, `FORTALEZA`, `AVISO`).
4. **Botonera Rápida Municipal — Etiquetado Selectivo ("A tu ritmo"):**
   * El analista **no está obligado** a registrar todos los rallies ni a llevar el marcador continuo de `0-0` a `25`: puede saltar partes del vídeo y pulsar botones sueltos en cuanto vea una jugada relevante, o usar la mini-secuencia K1 cuando quiera capturar la jugada completa.
   * **Contexto rápido opcional:** selector de rotación (`R1–R6`) para asociar las jugadas si se está siguiendo la rotación actual del equipo objetivo.
   * **Reloj / Minuto del vídeo (`MM:SS`) *(Decisión de diseño)*:**
     * El campo editable `MM:SS` en `Analizar Equipo` representa **el tiempo directo que marca el reloj del reproductor de vídeo JDM** (`video_time_sec`, tiempo absoluto del vídeo), para que el usuario escriba exactamente el minuto que ve en pantalla sin hacer restas mentales respecto a `start_offset_seconds`.
     * Por coherencia, el backend almacena `video_time_sec` como tiempo canónico del clip y genera enlaces `▶ Ver min MM:SS` directamente con `?start=<int(video_time_sec)>` sin volver a sumar `start_offset_seconds`.
     * Cuando se importan eventos desde `Analizar Partido` (cuyos tiempos internos son relativos al inicio del partido), la importación convierte cada marca una sola vez mediante `video_time_sec = start_offset_seconds + match_time_sec`.
   * **Botones de acción individual (eventos atómicos):**
     * **Saque del equipo objetivo:** `Ace`, `Saque dañino (rec. mala rival)`, `Saque en juego`, `Fallo Red`, `Fallo Fuera` + zona destino opcional (`Z1–Z6`).
     * **Recepción del equipo objetivo:** zona (`Z5`, `Z6`, `Z1`, `Z4`, `Z3`, `Z2`) + calidad (`#` Perfecta, `+` Positiva, `-` Mala/Fuera de sistema, `=` Error directo/Ace encajado) + resultado opcional de jugada (`Side-out ganado` / `Side-out perdido` cuando el analista lo quiera marcar).
     * **Colocación / Finta del equipo objetivo:** zona destino (`Z4`, `Z3`, `Z2`, `Z6`, `Z1`) + situación (`En sistema` / `Fuera de sistema`) + resultado (`Exitosa`, `Imprecisa`, `Falta/Dobles`) + marca opcional de `Finta 2º toque`.
     * **Ataque del equipo objetivo:** zona origen (`Z4`, `Z3`, `Z2`, `Z6`, `Z1`), tipo (`Remate` / `Finta`), dirección (`Línea`, `Diagonal Larga`, `Diagonal Corta`, `Finta/Tip`), situación (`En sistema` / `Fuera de sistema`), bloqueadores (`0–3`) y resultado (`#` Punto, `+` Defendida, `/` Bloqueada, `=` Error Red/Fuera).
   * **Secuencia K1 encadenada opcional (3 toques):** dentro del mismo vídeo, un modo compacto `Recepción → Colocación → Ataque` registra un `RallyK1Sequence` completo con su `side_out_won` y `rotation`, alimentando las correlaciones exactas `Recepción → Fuera de sistema → Eficacia ataque` y `% de Side-Out en 1.º intento`.
5. **Acción principal:** botón **"🍳 Cookear Fortalezas y Debilidades"** que persiste el estado en disco, ejecuta el motor de síntesis multi-vídeo y abre el Paso 2.

#### Paso 2: Informe Cookeado (Debilidades, Fortalezas y el "Por Qué")
1. **Cabecera de Resumen y Cobertura:**
   * Nombre del equipo, chapa del color de camiseta, número de vídeos/partidos con datos reales, total de jugadas registradas (desglosando eventos atómicos y secuencias completas K1) y total de notas propias.
   * Aviso honesto cuando la muestra sea reducida (p. ej. pocos eventos o 1 solo partido) para no sobreinterpretar un dato aislado.
2. **Tarjetas de Debilidades y Fortalezas Explicadas (2 columnas):**
   Cada hallazgo priorizado incluye:
   * **Título y badge de recurrencia:** p. ej. *"Debilidad #1 · Recepción en Zona 5"* (`3/3 vídeos` y `+ Tu nota` si coincide).
   * **"Por qué es debilidad / fortaleza" (Explicación causal veraz):**
     * Se construye combinando evidencia real sin inventar vínculos no observados:
       * *Recepción → Ataque:* si hay secuencias K1 encadenadas suficientes, muestra el % real de recepción mala en esa zona y cómo cae su eficacia de ataque en esas jugadas respecto al juego en sistema; además, si los eventos atómicos muestran una zona de recepción con alto `% de errores + malas (-/=)` y en paralelo los ataques marcados `Fuera de sistema` caen en eficacia o se concentran en una única zona previsible (ej. Z4), explica ambos hechos vinculados por el estado de sistema (*"Sufren recibiendo en Z5 (X % malas/errores), y cuando el equipo juega fuera de sistema su eficacia de ataque cae del Y % al Z % concentrando balones altos en Z4"*).
       * *Rotación vulnerable / fuerte:* rotación (`R1–R6`) con peor o mejor `% de Side-Out` (sobre secuencias K1 o recepciones con resultado marcado) y mayor o menor concentración de errores de saque o de ataque.
       * *Saque del equipo:* si logran muchos *aces + recepciones malas provocadas* (fortaleza) o regalan puntos directos en red/fuera en rotaciones concretas (debilidad).
       * *Ataque / Colocación:* zonas y direcciones más rentables (`Kills` y eficacia alta) frente a zonas con mayor tasa de bloqueo encajado (`/`) o error (`=`), además de dependencia excesiva de una banda o efectividad de fintas (`TIP` / `2º toque`).
   * **Pruebas cruzadas y Notas del usuario:** cifras exactas desglosadas por partido (`JDM #1624`, `#1588`...) y citas literales de las notas propias del entrenador cuya área coincida.
   * **Qué hacer en pista:** recomendación táctica práctica para nivel municipal.
   * **Clips de evidencia (`▶ Ver min MM:SS`):** botones que abren el enlace JDM correspondiente en `?start=<int(video_time_sec)>`.
3. **Tus Apuntes Tácticos Directos:**
   * Las observaciones propias que no queden absorbidas por una tarjeta cuantitativa (o que sean apuntes cualitativos generales) se muestran en un bloque dedicado para que siempre estén presentes en el plan de partido.
4. **Gráficos Agregados Multi-Vídeo:**
   * Recepción por zona (`Z5`, `Z6`, `Z1`...), *Side-Out* y errores de saque por rotación (`R1–R6`), distribución del colocador (`En Sistema` vs `Fuera de Sistema`) y eficacia de ataque por zona y dirección.

### 4.3. Lector Público de Metadatos JDM (`partidosstreamingjdm.madrid.es/player/<id>`)
El lector HTTP público realizará una petición `GET` con timeout corto y **decodificación UTF-8 explícita** (`response.encoding = "utf-8"` o decodificación directa de bytes UTF-8), sin enviar ni requerir credenciales ni sortear ningún control de acceso. Estructura HTML verificada directamente en `https://partidosstreamingjdm.madrid.es/player/1624`:
* `<title>` y `<meta property="og:title" content="Starsvolleyball A vs Cv Leganés B. Senior Mixto" />`: se extrae el texto, separando equipos por `" vs "` y categoría opcional tras `". "`.
* `<meta name="description" content="Partido de Voleibol de la categoría ... de 47 Juegos Deportivos Municipales de Madrid el 2026-10-25 entre el Starsvolleyball A y el Cv Leganés B en el Pabellon Orcasur distrito Salamanca correspondiente a ..." />`: extracción por expresiones regulares tolerantes para fecha (`el (\d{4}-\d{2}-\d{2})`), equipos (`entre el (.+?) y el (.+?) en el`) y pabellón (`en el (.+?) correspondiente`).
* `<meta property="og:image" content="..." />`: URL opcional de miniatura.
* Si la URL no es JDM, hay error de red o el formato HTML cambia, el parser captura la excepción y devuelve los campos disponibles o vacíos para que el usuario pueda guardar y editar el partido igualmente.

---

## 5. Lo que Queda al Constructor

El plan de implementación y el constructor decidirán con libertad razonable los siguientes detalles técnicos dentro de los límites anteriores:
* El esquema concreto de persistencia JSON por equipo en `data/teams/` (p. ej. un fichero por equipo con ID seguro/slug y validación Pydantic) y la gestión de creación/actualización/borrado en disco.
* Los umbrales mínimos de muestra, fórmulas de puntuación/priorización para ordenar el Top de debilidades y fortalezas, y las plantillas de texto para redactar los porqués causales con fidelidad numérica a los eventos reales.
* Los nombres y payloads exactos de los endpoints REST bajo `/api/teams...` y `/api/match/export-to-team` en `src/data_voley/api/server.py`, así como la organización de vistas/componentes dentro de `src/data_voley/ui/web/index.html`.
* La suite de pruebas unitarias e integración en `tests/` (usando `tmp_path` para persistencia en disco y fixtures HTML offline para validar el parser JDM con UTF-8 sin depender de red).
