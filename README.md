# topic-relevance — оцінка приналежності документів до тематики

Програма отримує **тематику пошуку** (кілька ключових слів англійською) і повертає **ранжований список
документів** з оцінкою **ступеня достовірності** того, що документ належить до цієї тематики.

Як це працює:

- текст документів і запиту проходить попередню обробку: токенізація, вилучення стоп-слів, стемінг Портера;
- для кожного терма обчислюються ваги TF-IDF за формулами TF = f / max f та IDF = log2(N / n);
- документи зберігаються в інвертованому індексі, а схожість із запитом — косинус між їхніми векторами;
- схожість перетворюється на ймовірність методом Платта і рівень достовірності: висока, середня, низька.

Алгоритм перевірено на трьох наборах даних різного обсягу: BBC News (2 124 документи), 20 Newsgroups
(18 746) і AG News (100 000).

## 1. Вимоги

- Python 3.11 або новіший (перевірено на 3.11.9, Windows 10).
- Docker — лише для запуску з векторною базою Qdrant.

## 2. Встановлення

```bash
cd topic-relevance
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -e ".[dev]"
```

## 3. Підготовка даних

Оригінальні набори даних не входять до репозиторію, їх потрібно завантажити вручну в папку `data/raw/`.

**BBC News.** Завантажте архів [bbc-fulltext.zip](http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip)
і розпакуйте його в папку `data/raw/bbc/`.

**20 Newsgroups.** Завантажте архів
[20news-bydate.tar.gz](http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz) і розпакуйте його в
папку `data/raw/20news/`.

**AG News.** Завантажте файли `train.csv`, `test.csv` і `classes.txt` з
[репозиторію автора](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv) і покладіть
їх у папку `data/raw/ag_news/`.

Підготовка корпусу і побудова індексів:

```bash
python scripts/prepare_dataset.py    # очищення та вилучення дублікатів → data/datasets/
python scripts/build_index.py        # індекси TF-IDF і калібрування Платта → data/indexes/
```

Щоб обробити лише один набір, додайте `--dataset bbc` (або `20news`, `ag_news`).

## 4. Запуск

### 4.1 Вебінтерфейс

```bash
streamlit run src/topic_relevance/ui/app.py
```

Сторінка відкривається за адресою http://localhost:8501.

1. Введіть тематику англійською, наприклад `oscar nominations`.
2. Оберіть кількість результатів і натисніть **Search**.
3. Клацніть рядок таблиці, щоб побачити текст документа і терми, що вплинули на оцінку.

Перемикач **My collection** дозволяє шукати у власних файлах: `.txt`, архів `.zip` або таблиця `.csv` зі
стовпцем `text`.

### 4.2 REST API

```bash
uvicorn topic_relevance.api.app:app --port 8000
```

Документація з можливістю випробувати запити — http://localhost:8000/docs.

| Запит | Що повертає |
|---|---|
| `POST /search` з тілом `{"query": "oscar nominations", "top_k": 5}` | документи зі схожістю, достовірністю й термами |
| `GET /collection` | назву колекції, кількість документів, тематики |
| `GET /documents/{doc_id}` | повний текст документа |
| `GET /health` | стан сервісу |

### 4.3 Docker з векторною базою Qdrant

```powershell
docker compose up -d qdrant                    # 1. сервер Qdrant
$env:QDRANT_URL = "http://localhost:6333"      # 2. адреса сервера (PowerShell)
python scripts/build_index.py                  # 3. індекси й публікація векторів у Qdrant
docker compose up --build                      # 4. вебінтерфейс, API і Qdrant
```

| Сервіс | Адреса |
|---|---|
| Вебінтерфейс | http://localhost:8501 |
| REST API | http://localhost:8000/docs |
| Панель Qdrant | http://localhost:6333/dashboard |

Зупинка — `docker compose down`. Без змінної `QDRANT_URL` програма шукає через власний інвертований індекс.

## 5. Експерименти

```bash
python scripts/eda.py               # опис наборів даних → results/eda/
python scripts/run_experiments.py   # експерименти E1–E5 → results/
```

| Експеримент | Що перевіряє |
|---|---|
| E1 | правильність формул: збіг із незалежною реалізацією scikit-learn |
| E2 | якість ранжування: P@10, MAP |
| E3 | вплив стоп-слів і стемінгу |
| E4 | якість ступеня достовірності: точність за рівнями, показник Браєра |
| E5 | масштабованість: час побудови, розмір індексу, час запиту |

## 6. Джерела даних

- BBC News: D. Greene, P. Cunningham, ICML 2006 — для некомерційних дослідницьких цілей.
- 20 Newsgroups: K. Lang, ICML 1995; версія bydate — J. Rennie.
- AG News: X. Zhang, J. Zhao, Y. LeCun, NIPS 2015 — для академічного некомерційного використання.
