# Changelog

Todos los cambios notables en **`data_voley`** se documentan en este archivo.

El formato está basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/),
y este proyecto se adhiere a [Semantic Versioning](https://semver.org/lang/es/).

## [Unreleased]

### Added
- Archivo de muestra `data/training_dataset/k1_annotations.example.jsonl` y fixture `autouse` con `tmp_path` en `tests/conftest.py` para aislar completamente la escritura en disco durante los tests.
- Paso de linting estático `ruff check src tests` e instalación editable (`pip install -e .`) en el pipeline de GitHub Actions (`.github/workflows/ci.yml`).

### Changed
- Sincronizadas las dependencias principales (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `rich`) en `pyproject.toml` y `requirements.txt` (junto con `httpx` y `ruff` para testing/CI).
- Migrada la suite `tests/test_api_studio.py` a tests de integración HTTP reales utilizando `fastapi.testclient.TestClient`.
- Excluido `data/training_dataset/k1_annotations.jsonl` del seguimiento de Git (`.gitignore`) para evitar contaminación del repositorio en runtime y sesiones de prueba.

### Planned
- Integración del modo dual *Analizar Partido / Analizar Equipo* (scouting multi-vídeo municipal).
- Calibración interactiva de las 4 esquinas de cámara sobre fotograma de vídeo.
- Adaptadores reales de visión por computador para `VisionDetectorPort` (YOLO / TrackNet).

---

## [0.1.0] - 2027-01-01

### Added
- **Geometría y Homografía (`CourtMapper`)**: Proyección proyectiva 3D→2D ($H \in \mathbb{R}^{3\times 3}$) mediante Direct Linear Transform (`numpy.linalg.svd`) y RANSAC opcional con OpenCV, con clasificación en zonas FIVB `Z1–Z6` y simetría de $180^\circ$ (`HOME`/`AWAY`).
- **Máquina de Estados Táctica FIVB (`TacticalState`)**:
  - Formatos de partido **Municipal** (3 sets completos con 3º a 15 pt, permitiendo 3-0 o 2-1) y **Oficial** (al mejor de 5 sets con 5º a 15 pt).
  - Transición automática de rotaciones `R1–R6` en *side-out* con mapeo directo `Rk -> Colocador en Zk`.
  - Inferencia determinista de roles 5-1 sin OCR, incluyendo defensa de Líbero en `Z5` y ataque Pipe (`OUTSIDE_2`) en `Z6`.
  - Resincronización ante faltas de rotación (`register_rotation_fault`) y detector multimodal de cambio de set (`SetBoundaryDetector`) resistente a cortes de vídeo.
- **Secuencias Tácticas Encadenadas K1/K2**:
  - Modelos `RallyK1Sequence` (`ReceptionEvent` → `SetEvent` → `K1AttackEvent`) con evaluación geométrica de recepción hacia Zona 2.5 y clasificación de trayectorias (`LINE`, `CROSS_LONG`, `CROSS_SHORT`, `TIP`).
  - Analítica avanzada K1: distribución del colocador (*In-System* vs *Out-of-System*), *Setter Advantage Rate*, correlación recepción→ataque y detección de mejores/peores colocaciones con timestamp exacto `MM:SS` de partido y de vídeo.
  - Exportador `K1DatasetExporter` hacia `data/training_dataset/k1_annotations.jsonl` y puerto desacoplado `VisionDetectorPort`.
- **Ingesta y Controlador Híbrido**:
  - Lector multihilo productor-consumidor `VideoIngestion` para streams HLS (`.m3u8`) y archivos locales con offset de inicio (`MM:SS`).
  - `ActionDetector` y `HybridTaggingController` con validación *Human-in-the-Loop* por atajos (`v` validar, `c` corregir, `d` descartar).
- **DataVoley Visual Studio (`FastAPI` + SPA Web + Lanzadores Windows)**:
  - Servidor backend FastAPI (`src/data_voley/api/server.py`) y aplicación interactiva en `src/data_voley/ui/web/index.html` (pista SVG 2D con flujo de 1 clic y 3 clics K1, curva punto a punto por set y comparativas por set / partido completo).
  - Lanzador unificado `run_app.py`, ejecutable nativo Windows `DataVoley.exe` (`DataVoleyLauncher.cs`), script `Iniciar_DataVoley.bat` y CLI `main.py --demo`.
- **Calidad, CI y Flujo de Trabajo**:
  - Suite de 44 tests unitarios y de integración con `pytest` y pipeline de GitHub Actions (`.github/workflows/ci.yml`) sobre `main` y `develop`.
  - Estructura Gitflow, guía `CONTRIBUTING.md`, plantilla de Pull Request y versionado semántico unificado en `pyproject.toml`.

[Unreleased]: https://github.com/Kekkan74/data_voley/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Kekkan74/data_voley/releases/tag/v0.1.0
