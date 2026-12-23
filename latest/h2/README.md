# Экспорт компонентов bridges-H2 для переноса в Whydra

Архив подготовлен 22.12.2026 по запросу владельца после этапа 29 НИР. Содержит **эталонный код** из `учёба/нир/эксперименты`, **обёртки по компонентам** с пояснениями для портирования и **пошаговое руководство** по интеграции в whydra 0.1.x+.

## Что внутри

| Путь | Назначение |
|------|------------|
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | Порядок переноса, зависимости, сопоставление с API Whydra |
| [docs/COMPONENTS.md](docs/COMPONENTS.md) | Принципы работы каждого шага пайплайна H2 |
| [components/](components/) | Отдельные файлы — точки входа и контракты для whydra |
| [nir_reference/](nir_reference/) | Минимальный набор исходников НИР + `models.pkl` C1 |
| [example_pipeline.py](example_pipeline.py) | Демонстрация полного вызова на `bench_gen.Problem` |

## Рекомендуемый порядок для локального агента

1. **GRaSP (SEM-BIC) по ковариации** — `components/03_grasp_sem_bic.py` (сейчас через Tetrad; в whydra — нативная реализация или JVM-мост)
2. **EM + max-det** — `components/01_em_maxdet.py`
3. **«Мосты» (PC + голосование ориентаций)** — `components/02_bridges_pc.py`
4. **C1 (мосты + логистика «никогда вместе»)** — `components/04_c1_never_together.py` + артефакт модели
5. **Ярусы + Meek + выбор ядра** — `components/05_h2_tiers_meek.py`
6. **Фасад `h2`** — `components/06_h2_facade.py`

**Не переносить:** ветку H2.2 / multisite SEM-BIC (`h2_2.py`) — этап 29 показал регрессию к текущему H2.

GES-фикс в whydra нужен для бэклога слияния графов, но **не заменяет** GRaSP max-det как ядро H2.

## Зависимости Python (эталон)

- numpy, scipy, pandas, scikit-learn
- JVM **causal-cmd 7.6.10** + Java 25 для GRaSP (переменные `TETRAD_LIB`, `TETRAD_JAVA`) — см. `nir_reference/tetrad_new.py`

## Ссылки на метод

- [Метод H2 и постановка НИР](/files?path=учёба/нир/2026-11-30%20метод%20H2%20и%20постановка%20НИР.md)
- [Выводы этапа 29 H2.2](/files?path=учёба/нир/2026-12-12%20этап%2029%20—%20H2.2%20—%20выводы%20и%20план.md)

## Проверка после распаковки

```bash
cd nir_reference
python ../example_pipeline.py
```

Ожидается успешный прогон на маленькой синтетической задаче (без Tetrad — только шаги на numpy; с Tetrad — полный H2).