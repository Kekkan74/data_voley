## 📋 Resumen del Cambio

<!-- Describe brevemente qué problema resuelve o qué funcionalidad añade este PR. -->

- **Tipo de rama:** `feature/*` | `release/*` | `hotfix/*`
- **Rama destino:** `develop` *(o `main` solo si es `release/*` o `hotfix/*`)*

## 🛠️ Cambios Principales

- 
- 

## ✅ Checklist antes de hacer Merge

- [ ] Todos los tests existentes y nuevos pasan en local (`pytest tests/ -v`).
- [ ] El modo demostración CLI sigue funcionando sin errores (`python main.py --demo`).
- [ ] No se han mezclado datos simulados/sintéticos en flujos de persistencia o datasets reales.
- [ ] Se ha actualizado [`CHANGELOG.md`](../CHANGELOG.md) bajo la sección `[Unreleased]` (o con la nueva versión si es un PR de `release/*` / `hotfix/*`).
- [ ] Si es una `release/*` o `hotfix/*`, se ha actualizado `version` en [`pyproject.toml`](../pyproject.toml).
