# HR Candidate Matcher

Система интеллектуального подбора кандидатов под вакансию. Принимает текст вакансии, возвращает отсортированный список резюме с оценками и текстовым комментарием по каждому кандидату.

Разработано в рамках хакатона «Газпромнефть — Цифровые решения».

## Как запустить

```bash
git clone https://github.com/AzamatGudiev/Gazprom_resume.git
cd Gazprom_resume
docker compose up -d
```

Подождать ~2 минуты пока загрузится модель и проиндексируются резюме, затем открыть [http://localhost:3000](http://localhost:3000).

Проверить статус:
```bash
curl http://localhost:8001/health
# {"status":"ok","indexed":50}
```

## Стек

| Компонент | Технология |
|---|---|
| Backend | FastAPI + uvicorn |
| Поиск | OpenSearch 2.11.1 (k-NN HNSW + BM25) |
| Эмбеддинги | `intfloat/multilingual-e5-large` (MIT) |
| LLM-объяснения | vLLM / Qwen (опционально) |
| Frontend | HTML/JS + nginx |
| Контейнеризация | Docker Compose |

## Алгоритм

Трёхэтапный пайплайн:

1. **Гибридный поиск** — k-NN по векторам + BM25 по тексту, результаты объединяются через Reciprocal Rank Fusion
2. **Переранжирование** — взвешенный скор: семантика (40%) + покрытие навыков (35%) + опыт (15%) + образование (10%)
3. **Объяснение** — текстовый комментарий с сильными сторонами, покрытием навыков и рисками

## Результаты оценки

Оценка на 13 вакансиях из датасета:

| Метрика | Значение |
|---|---|
| NDCG@5 | **0.964** |
| NDCG@10 | **0.975** |
| MRR | **0.808** |
| Avg Best Match Rank | **1.1** |

Запустить оценку самостоятельно:
```bash
python3 evaluation/run_evaluation.py
```

## Структура проекта

```
├── backend/          # FastAPI-сервис
│   ├── services/     # matcher, embedder, opensearch, llm
│   └── routers/      # API endpoints
├── data/             # 50 резюме + 15 вакансий + ground truth
├── evaluation/       # скрипт оценки и метрики
├── frontend/         # веб-интерфейс
├── docs/             # отчёт по проекту (report.docx)
└── docker-compose.yml
```

