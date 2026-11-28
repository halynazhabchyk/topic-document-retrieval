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
- Близько 1 ГБ вільного місця на диску і 2 ГБ оперативної пам'яті.
- Docker — лише для запуску з векторною базою Qdrant (необов'язково).

## 2. Встановлення

```bash
cd topic-relevance
python -m venv .venv
.venv\Scripts\activate                 # Linux / macOS: 

## 3. Підготовка даних

Оригінальні набори завантажуються вручну і кладуться в data/raw/:

| Набір | Звідки завантажити | Куди покласти |
|---|---|---|
| BBC News | http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip (розпакувати) | data/raw/bbc/ |
| 20 Newsgroups | http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz (розпакувати) | data/raw/20news/ |
| AG News | train.csv, test.csv, classes.txt з https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv | data/raw/ag_news/ |

Далі — підготовка корпусу і побудова індексів:

```bash
python scripts/prepare_dataset.py      # очищення, вилучення дублікатів → data/datasets/
python scripts/build_index.py          # індекси TF-IDF і калібрування Платта → data/indexes/, results/calibration/
```

Обидва скрипти можна запустити для одного набору: --dataset bbc.

## 4. Запуск

### 4.1 Вебінтерфейс

```bash
streamlit run src/topic_relevance/ui/app.py
```

Сторінка відкриється за адресою http://localhost:8501. Введіть тематику (наприклад, oscar nominations),
оберіть кількість результатів і натисніть Search. Клацніть рядок таблиці, щоб побачити текст документа і
терми, що вплинули на оцінку. Перемикач My collection дозволяє завантажити власні файли (.txt, .zip або
.csv зі стовпцем text).

### 4.2 REST API

```bash
uvicorn topic_relevance.api.app:app --port 8000
```

Документація з можливістю випробувати запити — http://localhost:8000/docs. Основний запит —
POST /search з тілом {"query": "oscar nominations", "top_k": 5}.

### 4.3 Docker (з векторною базою Qdrant)

```bash
docker compose up -d qdrant                                        # сервер Qdrant
$env:QDRANT_URL = "http://localhost:6333"; python scripts/build_index.py   # публікація векторів (PowerShell)
docker compose up --build                                          # вебінтерфейс, API і Qdrant
```

Адреси: вебінтерфейс — http://localhost:8501, API — http://localhost:8000/docs, панель Qdrant —
http://localhost:6333/dashboard. Зупинка — docker compose down. Без змінної QDRANT_URL програма шукає
через власний інвертований індекс.

## 5. Експерименти і звіт

```bash
python scripts/eda.py                  # опис наборів даних → results/eda/
python scripts/run_experiments.py      # експерименти E1–E5 → results/tables/, results/results.json
python docs/figures/make_figures.py    # графіки → docs/figures/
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
