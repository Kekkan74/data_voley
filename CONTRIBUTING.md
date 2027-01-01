# Guía de Contribución y Flujo Gitflow (`data_voley`)

Este repositorio sigue **Gitflow** para organizar las ramas y **Semantic Versioning (SemVer)** con fuente única de verdad en [`pyproject.toml`](pyproject.toml).

---

## 1. Estructura de Ramas (Gitflow)

| Rama | Propósito | Origen | Destino de Merge |
| :--- | :--- | :--- | :--- |
| `main` | Código estable de producción. Cada merge genera un tag `vX.Y.Z`. | — | — |
| `develop` | Rama principal de integración continua para la próxima versión. | `main` | `release/*` → `main` |
| `feature/*` | Nuevas funcionalidades o mejoras (ej. `feature/calibracion-camara`, `feat/analizar-equipo`). | `develop` | `develop` (vía PR) |
| `release/*` | Preparación de nueva versión: cierre de `CHANGELOG.md`, bump de versión y ajustes finales (ej. `release/0.2.0`). | `develop` | `main` y de vuelta a `develop` |
| `hotfix/*` | Corrección urgente de un fallo crítico detectado en `main` (ej. `hotfix/0.1.1`). | `main` | `main` y de vuelta a `develop` |

> **Regla de seguridad:** Nunca hagas `git push --force` sobre `main` ni `develop`, ni borres ramas históricas sin revisar que estén integradas.

---

## 2. Convención de Commits (Conventional Commits)

Usa mensajes claros y atómicos con el formato `<tipo>(<alcance opcional>): <descripción breve>`:

- `feat:` nueva funcionalidad táctica, geométrica, de API o UI (sube versión `MINOR` en SemVer, o `0.X.0` en fase `0.y.z`).
- `fix:` corrección de un bug (sube versión `PATCH` `0.x.Y`).
- `docs:` cambios exclusivos en documentación (`README.md`, `CHANGELOG.md`, specs).
- `refactor:` reestructuración interna de código sin cambiar el comportamiento externo.
- `test:` adición o ajuste de tests en `tests/`.
- `chore:` mantenimiento de herramientas, `.gitignore`, dependencias o CI/CD.

---

## 3. Flujo Diario Paso a Paso

### A. Desarrollar una nueva funcionalidad (`feature/*`)

1. Parte siempre de `develop` actualizado:
   ```bash
   git checkout develop
   git pull origin develop
   git checkout -b feature/nombre-descriptivo
   ```
2. Desarrolla, añade tests y verifica en local antes de subir:
   ```bash
   PYTHONPATH=src pytest tests/ -v
   python main.py --demo
   ```
   *(En PowerShell Windows: `$env:PYTHONPATH="src"; pytest tests/ -v`)*
3. Registra tus cambios en la sección `## [Unreleased]` de [`CHANGELOG.md`](CHANGELOG.md), haz commit y sube la rama:
   ```bash
   git add .
   git commit -m "feat(modulo): descripcion concisa del cambio"
   git push -u origin feature/nombre-descriptivo
   ```
4. Abre un **Pull Request hacia `develop`** completando la plantilla `.github/pull_request_template.md`.

*(Si ya tenías una rama creada previamente desde `main`, como `feat/analizar-equipo`, puedes abrir directamente su Pull Request apuntando a `develop` o actualizarla con `git merge develop` antes de integrarla).*

---

### B. Preparar y publicar una nueva versión (`release/*`)

1. Crea la rama de release desde `develop`:
   ```bash
   git checkout develop
   git pull origin develop
   git checkout -b release/0.2.0
   ```
2. Actualiza la versión en **el único sitio de referencia**:
   - Edita `version = "0.2.0"` en [`pyproject.toml`](pyproject.toml) (`src/data_voley/__init__.py` y `FastAPI` en `server.py` la leen dinámicamente mediante `importlib.metadata`).
   - Actualiza el badge/sección de versión en [`README.md`](README.md) si procede.
   - Mueve los puntos de `## [Unreleased]` a `## [0.2.0] - YYYY-MM-DD` en [`CHANGELOG.md`](CHANGELOG.md).
3. Ejecuta los tests y confirma el bump de versión:
   ```bash
   pytest tests/ -v
   git add pyproject.toml CHANGELOG.md README.md
   git commit -m "chore(release): prepare v0.2.0"
   ```
4. Integra en `main`, crea el **tag anotado** y sincroniza de vuelta `develop`:
   ```bash
   git checkout main
   git pull origin main
   git merge --no-ff release/0.2.0 -m "chore(release): merge release/0.2.0 into main"
   git tag -a v0.2.0 -m "Release v0.2.0"
   git push origin main --follow-tags

   git checkout develop
   git merge --no-ff main -m "chore(release): back-merge v0.2.0 into develop"
   git push origin develop
   ```

---

### C. Corrección urgente en producción (`hotfix/*`)

```bash
git checkout main
git pull origin main
git checkout -b hotfix/0.1.1

# 1. Corrige el fallo, añade test de regresión, sube version = "0.1.1" en pyproject.toml y actualiza CHANGELOG.md
pytest tests/ -v
git add .
git commit -m "fix(scope): corrige fallo critico y prepara v0.1.1"

# 2. Merge a main + tag anotado
git checkout main
git merge --no-ff hotfix/0.1.1 -m "chore(hotfix): merge hotfix/0.1.1 into main"
git tag -a v0.1.1 -m "Hotfix v0.1.1"
git push origin main --follow-tags

# 3. Propaga la corrección a develop
git checkout develop
git merge --no-ff main -m "chore(hotfix): back-merge v0.1.1 into develop"
git push origin develop
```
