# Autoresearch

Autoresearch – автоматизированная система машинного обучения (AutoML), которая по текстовому описанию задачи и пути к датасету генерирует ML-решение и итеративно улучшает его с помощью LLM.

Проект выполнен в рамках дипломной работы и демонстрирует подход к долгогоризонтной оптимизации ML-пайплайнов через LangGraph-граф с несколькими специализированными операторами.

**Для чего:** автоматическое альтернативное моделирование. Например, крупном банке может быть несколько десятков тысяч моделей, и не понятно насколько оптимальна каждая из них. Можно использовать данный проект в виде блока автоматического улучшения кода. Даже небольшой прирост метрики в масштабах банка может принести миллионы рублей.

Данный проект развивает идеи **autoresearch А. Карпатого**, добавляя:

| Особенность | Реализация | Назначения |
|---|---|---|
| **Явный граф решений** | каждый кандидат — узел с кодом, скором и объяснением изменений относительно родителя; поддерживаются ветвление и возврат к лучшим предкам | не даёт застрять в тупиковой ветке и показывает, какое изменение дало прирост метрики |
| **Сменные политики поиска** | linear, beam, UCB, cost-aware, LLM-guided | под разный бюджет и датасет — своя стратегия обхода; набор политик можно честно сравнивать между собой |
| **Модульные операторы улучшения** | improve, debug, calibrate, оптимизация гиперпараметров и **ансамблирование**; каждый включается независимо | дают не только «переписать код», но и точечно чинить упавшие решения, калибровать вероятности, подбирать гиперпараметры и собирать ансамбль из лучших |
| **Разные виды памяти** | Knowledge (факты о датасете и задаче), Wisdom (обобщённые эвристики), Traces (история прогонов) | агент не повторяет провальные ходы и переносит знания в следующие итерации и прогоны; эффективность такой гранулярности показана в [AutoMLGen](#источники) |
| **Высокая конфигурируемость** | бюджет, политика, операторы, LLM-провайдер и режим оценки задаются через YAML без правки кода | проект работает как воспроизводимый стенд для сравнения механизмов поиска, памяти и оценивания при фиксированном бюджете |


---


## Измеренные результаты

Подтверждающий эксперимент **E7.4** на якорном датасете **Sberbank Housing** (регрессия, RMSE ↓): полный бюджет 50 итераций, политика beam-2, sibling-history, 5 случайных сидов.

| Показатель | Значение |
| --- | --- |
| Базовое решение (RMSE ↓) | 0.2840 |
| Средний RMSE ↓ ± std | 0.2616 ± 0.0159 |
| Лучший RMSE ↓ | 0.2404 |
| Diversity (edit ratio) | 0.2687 |
| N сидов | 5 |

Относительно базового решения: **−7.9 % в среднем**, **−15.4 % в лучшем прогоне**. Базовый RMSE **не входит** в 95 % доверительный интервал среднего – улучшение статистически устойчиво.

Числа не вписаны вручную – они собираются из артефакта эксперимента скриптом воспроизводимости:

```bash
# 1. сгенерировать прогон (дорого, ~50 итераций × 5 сидов)
uv run python -m autoresearch.observability.phase_validators.validate_phase_7 --only E7.4
# 2. пересобрать таблицу + статистический вывод из артефактов
uv run python -m experiments.aggregate_impact
```

---

## Архитектура

```
dataset + task description
        │
        ▼
 baseline_agent (ReAct)
        │  генерирует baseline.py
        ▼
 initial Solution
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│                 LangGraph цикл улучшения                    │
│                                                             │
│  task_inference ──▶ node_selector ──▶ operator_selector     │
│                                              │              │
│           ┌──────────────────────────────────┤              │
│           │                                  │              │
│      improve / debug / ensemble /         reselect          │
│      calibrate / hpo                         │              │
│           │                                  │              │
│           ▼                                  │              │
│       evaluator ──▶ memory_update ──▶ node_selector ──▶ ... │
│                                                             │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
   final.py (лучшее решение)
```

Ключевые структуры данных:

- **`AutoresearchState`** (`autoresearch/graph/state.py`) – TypedDict с текущим состоянием графа: дерево решений, текущий кандидат, бюджет, трассы.
- **`SolutionTree`** (`autoresearch/state/tree.py`) – Pydantic-модель дерева, где каждый узел – это `Solution` с кодом, оценкой и историей применённых операторов.
- **`Trace`** (`schemas/shared.py`) – запись об одной итерации: оператор, дельта score, время, eval-режим.

---

## Операторы

Операторы реализованы в `autoresearch/operators/`:

| Оператор | Описание |
|---|---|
| **improve** | LLM анализирует лучшее решение и предлагает конкретный патч кода. Основной оператор улучшения. |
| **debug** | LLM диагностирует и исправляет решение, которое завершилось с ошибкой при вычислении. |
| **ensemble** | Объединяет топ-N решений из дерева через усреднение или стекинг предсказаний. |
| **calibrate** | Применяет постобработку вероятностей (Platt scaling / isotonic regression) к лучшему решению. |
| **hpo** | Поиск гиперпараметров: LLM предлагает сетку, подбирает лучшие значения. |

Включение операторов настраивается в `configs/default.yaml` в секции `operators`:

```yaml
operators:
  enable_debug: true
  enable_ensemble: true
  enable_calibrate: true
  enable_hpo: false      # отключён по умолчанию
```

---

## Baseline agent

`baseline_agent/agent.py` – ReAct-агент, который:

1. Читает схему датасета и первые строки через инструменты осмотра.
2. Формирует `baseline.py` – исходный ML-скрипт с кросс-валидацией.
3. Итеративно запускает скрипт и исправляет ошибки (до `max_evaluate_attempts` попыток).

Ключевые параметры (`configs/default.yaml`):

```yaml
baseline_agent:
  recursion_limit: 30          # макс. шагов ReAct-цикла
  max_evaluate_attempts: 6     # попыток исправить ошибку запуска
```

---

## Конфигурация

Основной конфиг – `configs/default.yaml`. Ключевые секции:

```yaml
llm:
  provider: openai
  model: openai/gpt-5.4-nano   # имя модели в формате LiteLLM
  temperature: 0.3

budget:
  max_iterations: 3            # количество итераций улучшения
  max_wall_seconds: 600        # максимальное время работы (секунды)

operators:
  enable_debug: true
  enable_ensemble: true
  enable_calibrate: true
  enable_hpo: false

search:
  policy: beam                 # beam | ucb
  beam_k: 2                   # ширина луча

memory:
  extract_every_n_iter: 3      # извлекать знания каждые N итераций

feature_flags:
  use_knowledge: false         # KnowledgeStore (Phase 4)
  use_wisdom: false            # WisdomStore (inter-run знания)

langfuse:
  enabled: false               # внешнее логирование через Langfuse
```

CLI-флаги переопределяют конфиг: `--iterations N` заменяет `budget.max_iterations`, `--output-dir DIR` задаёт папку для артефактов.

---

## Запуск через CLI

### 1. Установка и окружение

Проект использует [uv](https://docs.astral.sh/uv/) (есть `uv.lock` для воспроизводимых сборок):

```bash
uv sync                 # базовые зависимости (CLI)
cp .env.example .env     # вписать OPENAI_API_KEY (или GIGACHAT_API_TOKEN)
```

Дополнительные наборы зависимостей (extras) – по необходимости:

```bash
uv sync --extra frontend --extra server   # Streamlit UI + langgraph dev
uv sync --extra dev                       # ruff, mypy, pytest, pre-commit
uv sync --extra sandbox                   # изолированный eval-сервис
uv sync --all-extras                      # всё сразу
```

> Без uv: `pip install -e .` (и `pip install ".[frontend]"` и т.п.) – запасной путь.

### 2. Запуск

```bash
uv run python scripts/run.py \
  --dataset datasets/anchor/diabetes.csv \
  --task "Predict Outcome column. Binary classification." \
  --iterations 5 \
  --output-dir outputs/my_run
```

Параметры:

| Флаг | Описание |
|---|---|
| `--dataset PATH` | Путь к CSV или Parquet-файлу |
| `--task "..."` | Текстовое описание задачи |
| `--iterations N` | Число итераций (опционально, переопределяет конфиг) |
| `--baseline PATH` | Использовать готовый baseline.py, пропустить генерацию |
| `--config PATH` | Путь к YAML-конфигу (по умолчанию `configs/default.yaml`) |
| `--output-dir DIR` | Папка для артефактов (по умолчанию `outputs/`) |

---

## Запуск через Docker (микросервисы)

Полный стек поднимается одной командой и состоит из трёх контейнеров:

```
frontend (Streamlit)  ──HTTP / RemoteGraph──▶  backend (langgraph dev)
                                                      │  HTTP /evaluate
                                                      ▼
                                                 sandbox (изолированный eval)
```

- **frontend** – Streamlit UI. Не содержит кода бэкенда: управляет прогоном через LangGraph SDK (`RemoteGraph`) и строит дерево решений из стримленого состояния графа.
- **backend** – граф autoresearch, поднятый через `langgraph dev`. Здесь же ReAct-агент генерирует baseline (entry-node графа). Код кандидатов **не** исполняется в backend.
- **sandbox** – отдельный контейнер-песочница, исполняющий LLM-сгенерированный код. Без секретов, без выхода в интернет (internal-сеть), без публичных портов, datasets смонтированы read-only, non-root, лимиты CPU/RAM/pids.

```bash
cp .env.example .env        # вписать OPENAI_API_KEY и т.д.
docker compose up --build   # frontend → http://localhost:8501, backend → :2024
```

Опциональный Langfuse (Postgres + UI на :3000):

```bash
docker compose --profile observability up --build
```

> `langgraph dev` – dev-сервер с in-memory персистентностью: состояние прогона не переживает рестарт контейнера backend (для продакшена использовался бы `langgraph up` с Postgres/Redis). Датасеты монтируются по одинаковому пути `/app/datasets` во всех контейнерах, так как путь к данным зашит в сгенерированный baseline.

---

## Запуск через Streamlit UI (локально, без Docker)

### 1. Установка UI-зависимостей

```bash
uv sync --extra frontend --extra server
```

### 2. Запуск

UI обращается к backend по адресу из `AUTORESEARCH_BACKEND_URL` (по умолчанию `http://localhost:2024`). Поднимите backend (`langgraph dev`) и затем UI:

```bash
uv run langgraph dev --no-browser        # backend на :2024 (отдельный терминал)
uv run streamlit run frontend/app.py     # UI на :8501
```

### 3. Интерфейс

**Левая панель (sidebar)**:
- Выбор датасета из `datasets/` или загрузка своего CSV/Parquet (до 200 MB; сохраняется в `datasets/uploads/`).
- Поле ввода задачи.
- Параметры: `max_iterations`, `max_wall_seconds`, LLM model.
- Кнопки **▶ Старт** и **■ Стоп**.
- Статус API ключа из `.env` (`✓` / `✗`).

**Главный экран**:
- Прогресс-бар и метрики (итерация, лучший score, текущий оператор и время).
- График изменения лучшего score по итерациям (live-обновление).
- Лента последних событий с выжимкой из rationale.
- Интерактивное дерево решений (клик на узел → детали в правой панели).

**Правая панель (детали узла)**:
- Score и дельта vs родительский узел.
- Rationale (объяснение LLM, почему выбрано это изменение).
- Unified diff с родителем.
- Полный код кандидата + кнопка скачивания.

После завершения пайплайна: бейдж "завершён", expander с `final.py` и кнопка скачивания.

---

## Артефакты

После запуска в папке `output-dir/` создаётся:

```
outputs/
  baseline.py                            # исходное решение от baseline_agent
  final.py                               # лучшее найденное решение
  improve_artifacts/
    run_<12hex>/                         # артефакты конкретного запуска
      traces.jsonl                       # лог итераций (по одной строке на итерацию)
      candidates/
        <sha256>.py                      # код кандидата
        <sha256>.rationale.txt           # объяснение LLM
      config.json                        # снапшот конфига запуска
      report.json                        # финальный отчёт
      checkpoint.sqlite                  # LangGraph checkpoint (позволяет продолжить)
```

Пример одной строки `traces.jsonl`:

```json
{"iteration": 2, "parent_hash": "5f8071...", "child_hash": "e7a6ad...",
 "parent_score": 0.8337, "child_score": 0.8268, "delta": -0.0069,
 "success": false, "wall_seconds": 1.91, "operator": "improve",
 "node_id": "7c903f...", "parent_node_id": "a930d8...", "eval_mode": "full"}
```

---

## Датасеты

В `datasets/` включены два датасета для тестирования:

| Датасет | Описание |
|---|---|
| `anchor/diabetes.csv` | Прогнозирование диабета (768 строк, 8 признаков, бинарная классификация) |
| `anchor/credit-g.csv` | Кредитный скоринг (1000 строк, 20 признаков, бинарная классификация) |
| `anchor/ionosphere.csv` | Классификация радиолокационных сигналов (351 строка, 34 признака) |
| `sberbank-housing/` | Прогнозирование цен на жильё Сбербанк (регрессия, Parquet) |

Чтобы добавить свой датасет:
- **Через UI**: вкладка "Загрузить" в левой панели.
- **Через CLI**: укажите путь в `--dataset`.

---

## Разработка

### Установка dev-зависимостей

```bash
uv sync --extra dev       # pytest, ruff, mypy, pre-commit, pytest-cov
uv run pre-commit install # автозапуск ruff/mypy на каждый коммит
```

### Линт, типы, тесты (как в CI)

```bash
uv run ruff check .                  # линт
uv run ruff format --check .         # форматирование (advisory)
uv run mypy autoresearch schemas     # типы
uv run pytest tests autoresearch/tests/smoke.py \
  --ignore=tests/test_search_linear.py \
  --cov=autoresearch --cov=schemas
```

Поддерживаемый набор тестов – `autoresearch/tests/smoke.py` (39 тестов) + `tests/` (кроме `tests/test_search_linear.py`, который ссылается на удалённый в Phase 3 API `decide` и ждёт переписывания). CI (`.github/workflows/ci.yml`) гоняет lint → type → test+coverage → docker-build.

### Структура кода

```
autoresearch/
  config.py           # конфигурация (AutoresearchConfig)
  graph/
    build.py          # построение LangGraph-графа
    state.py          # AutoresearchState TypedDict
    nodes/            # узлы графа (один файл на узел)
  operators/          # чистая логика операторов (без LangGraph)
  state/
    tree.py           # SolutionTree (Pydantic)
    solution.py       # Solution (Pydantic)
    serializer.py     # сериализация решения в Python-код
  evaluator/          # subprocess-запуск и оценка кандидатов
  llm/               # LLM-клиент, промпты
  memory/             # KnowledgeStore, WisdomStore (Phase 4)
  observability/      # ArtifactWriter, Langfuse callback
  task_inference/     # профилирование датасета, определение задачи
baseline_agent/
  agent.py            # ReAct-агент генерации baseline
  tools.py            # инструменты агента (осмотр датасета, запуск)
frontend/
  app.py              # Streamlit UI (точка входа)
  runner.py           # запуск/опрос прогона на backend через LangGraph SDK (RemoteGraph)
  state_loader.py     # реконструкция дерева из стримленого состояния графа
  components/         # UI-компоненты (sidebar, progress, tree, details)
configs/
  default.yaml        # дефолтный конфиг CLI
datasets/             # датасеты для экспериментов
schemas/
  shared.py           # общие Pydantic-схемы (Trace, Budget, TaskSpec, …)
```

---

## Воспроизводимость

- Воспроизводимость impact-таблицы: `uv run python -m experiments.aggregate_impact` (см. [Измеренные результаты](#измеренные-результаты)).

---

## Источники

Проект опирается на идею авторесёрч-агента и развивает её с оглядкой на современные LLM-агенты для ML-инженерии:

Вот актуализированный список с официальными ссылками на статьи и код:

* **autoresearch (A. Karpathy)** – агент-прототип «LLM итеративно улучшает ML-код».

  * GitHub: [karpathy/autoresearch](https://github.com/karpathy/autoresearch?utm_source=chatgpt.com)
  * Анонс/описание: ([GitHub][1])

* **AIDE** – *AI-Driven Exploration in the Space of Code*, поиск по пространству кода с использованием tree search.

  * Paper (arXiv): [AIDE: AI-Driven Exploration in the Space of Code](https://arxiv.org/abs/2502.13138?utm_source=chatgpt.com) ([arXiv][2])

* **MLE-STAR** – агент ML Engineering с поиском и таргетированным refinement компонентов.

  * Paper (arXiv): [MLE-STAR: Machine Learning Engineering Agent via Search and Targeted Refinement](https://arxiv.org/abs/2506.15692?utm_source=chatgpt.com) ([arXiv][3])

* **AIRA / aira-dojo** – фреймворк и политики поиска для AI research agents.

  * GitHub: [facebookresearch/aira-dojo](https://github.com/facebookresearch/aira-dojo?utm_source=chatgpt.com)
  * Paper: *AI Research Agents for Machine Learning: Search, Exploration, and Generalization in MLE-bench* – [arXiv](https://arxiv.org/abs/2507.02554?utm_source=chatgpt.com) ([arXiv][4])

* **MARS** – *Modular Agent with Reflective Search for Automated AI Research*, мультиагентная система для автоматизации ML-экспериментов.

  * Paper: [arXiv (MARS)](https://arxiv.org/abs/2509.12368?utm_source=chatgpt.com) *(если нужен стабильный препринт, лучше заменить на arXiv после публикации; сейчас широко распространяется как preprint)* ([ResearchGate][5])

* **AutoMLGen** – LLM-агент для AutoML с Monte Carlo Graph Search и итеративным улучшением пайплайнов.

  * Paper (arXiv): [AutoMLGen: Navigating Fine-Grained Optimization for Coding Agents](https://arxiv.org/abs/2510.08511?utm_source=chatgpt.com) ([arXiv][6])
  * Код: [Alpha-Innovator/InternAgent](https://github.com/Alpha-Innovator/InternAgent?utm_source=chatgpt.com) ([arXiv][6])

[1]: https://github.com/karpathy/autoresearch?utm_source=chatgpt.com "GitHub - karpathy/autoresearch: AI agents running research on single-GPU nanochat training automatically · GitHub"
[2]: https://arxiv.org/abs/2502.13138?utm_source=chatgpt.com "AIDE: AI-Driven Exploration in the Space of Code"
[3]: https://arxiv.org/abs/2506.15692?utm_source=chatgpt.com "MLE-STAR: Machine Learning Engineering Agent via Search and Targeted Refinement"
[4]: https://arxiv.org/abs/2507.02554?utm_source=chatgpt.com "AI Research Agents for Machine Learning: Search, Exploration, and Generalization in MLE-bench"
[5]: https://www.researchgate.net/publication/400414532_MARS_Modular_Agent_with_Reflective_Search_for_Automated_AI_Research?_tp=eyJjb250ZXh0Ijp7InBhZ2UiOiJzY2llbnRpZmljQ29udHJpYnV0aW9ucyIsInByZXZpb3VzUGFnZSI6bnVsbCwic3ViUGFnZSI6bnVsbH19&utm_source=chatgpt.com "(PDF) MARS: Modular Agent with Reflective Search for Automated AI Research"
[6]: https://arxiv.org/abs/2510.08511?utm_source=chatgpt.com "AutoMLGen: Navigating Fine-Grained Optimization for Coding Agents"


---
