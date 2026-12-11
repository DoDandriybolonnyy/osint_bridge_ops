# OSINT Bridge Ops

Модульний інженерний конвеєр для керованого збору OSINT-відео та супутникових знімків, обліку метаданих, дедуплікації, нарізки кадрів і підготовки датасетів під задачі комп'ютерного зору (YOLO / OBB / OpenCLIP / Label Studio).

Конвеєр працює за принципом **Coverage Matrix-driven ingestion**: система порівнює цільові квоти по сенсорах, ракурсах, біомах і сезонах із фактичним станом бази SQLite та планує збір лише для джерел, що закривають актуальний дефіцит.

---

## Архітектура та можливості

* **Планування за матрицею покриття (`src/matrix_manager.py`, `src/schemas.py`):** сувора Pydantic-валідація конфігів джерел, комірок матриці (`P0`–`P2`), фільтрів якості та маніфестів експорту.
* **Мультиплатформний збір (`src/harvesters/`):**
  * **Telegram (`telegram_harvester.py`):** асинхронний збір відео з каналів за ключовими словами, часовими вікнами та лімітами тривалості/розміру.
  * **YouTube (`youtube_harvester.py`):** пошук і завантаження відео через `yt-dlp` із фільтрацією за метаданими.
  * **Reddit (`reddit_harvester.py`):** обхід 18+ обмежень (`Age Assurance`) без cookies через індексну часову пагінацію **Arctic Shift API** (`arctic-shift.photon-reddit.com`, `before` + адаптивні ретраї при `HTTP 422/429`) та пряме завантаження відеопотоків `v.redd.it` із чистих маніфестів `DASHPlaylist.mpd` через `curl_cffi` (`impersonate="chrome"`) із резервним фолбеком на `yt-dlp`.
  * **STAC (`stac_harvester.py`):** завантаження True Color RGB знімків Sentinel-2 L2A з контролем хмарності та `bbox`.
* **Ідемпотентність та дедуплікація (`src/state_db.py`):** облік стану в SQLite (`raw_assets`, `extracted_frames`), пропуск уже оброблених постів за `(platform, source_id, external_post_id)` і відсіювання бінарних кроспостів між платформами за `SHA-256`.
* **Аналітика та звітність (`src/report_stats.py`):** консольний та CSV-звіт без сторонніх залежностей — деталізація по джерелах і платформах, перевірка цілісності файлів на диску (`Missing`), розподіл за роздільністю (за коротшою стороною кадру + орієнтація `landscape`/`portrait`/`square`), гістограма тривалості з квантилями (`min`, `p25`, `median`, `p75`, `p95`, `max`, `mean`) та статуси БД.
* **Наступні етапи обробки (схеми в `src/schemas.py`):** нарізка кадрів із контролем різкості/яскравості/SSIM та детекцією статичного OSD, перцептивна + OpenCLIP-дедуплікація, скринінг (OpenCLIP + `yolo11n`) та експорт батчів у Label Studio з груповим сплітом `train/val/test`.

---

## Структура проєкту

```text
osint_bridge_ops/
├── configs/
│   ├── coverage_matrix.yaml      # Цільова матриця покриття (сенсори, біоми, сезони)
│   ├── sources_registry.yaml     # Базовий реєстр джерел
│   └── sources_shahed.yaml       # Реєстр джерел Telegram / YouTube / Reddit для цілей Shahed/Geran
├── src/
│   ├── harvesters/
│   │   ├── telegram_harvester.py
│   │   ├── youtube_harvester.py
│   │   ├── reddit_harvester.py   # Arctic Shift + DASHPlaylist.mpd (curl_cffi / yt-dlp)
│   │   └── stac_harvester.py
│   ├── schemas.py                # Pydantic-моделі конфігів, активів, кадрів і маніфесту
│   ├── state_db.py               # Шар збереження SQLite та перевірки дублікатів
│   ├── matrix_manager.py         # Розрахунок дефіциту матриці та побудова планів збору
│   ├── run_ingest.py             # Головний CLI запуску збору даних
│   └── report_stats.py           # CLI-звітність по БД SQLite та експорт у CSV
├── tests/                        # Автотести pytest
├── data/                         # Локальні БД, сирі відео та звіти (виключено в .gitignore)
└── .gitignore
```

---

## Встановлення та налаштування

Потрібен **Python 3.12+**, `ffmpeg` та віртуальне середовище (рекомендовано Linux / WSL2 Ubuntu):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # або встановлення пакетів: pydantic, pyyaml, python-dotenv, telethon, yt-dlp, curl_cffi, pytest
```

Створіть локальний файл `.env` у корені проєкту (не додається до Git):

```env
# Telegram API (потрібно для telegram_harvester)
TG_API_ID=your_api_id
TG_API_HASH=your_api_hash
TG_SESSION_NAME=osint_worker

# Опційно для Reddit-харвестера
REDDIT_USER_AGENT=osint_bridge_ops/0.1 (research dataset collector)
# REDDIT_PROXY=http://host:port
```

---

## Використання

### 1. Збір даних (`src.run_ingest`)

За замовчуванням команда запускається у безпечному режимі **`dry-run`** (перевірка дефіциту матриці та підрахунок збігів без завантаження). Для реального скачування додайте прапорець `--execute`.

```bash
# Dry-run по одній платформі (telegram | youtube | reddit | stac)
python -m src.run_ingest \
  --sources configs/sources_shahed.yaml \
  --platform reddit \
  --db data/shahed_targets.db \
  --raw-dir data/raw_shahed \
  --max-per-source 10

# Реальне завантаження нових відео по Reddit
python -m src.run_ingest \
  --sources configs/sources_shahed.yaml \
  --platform reddit \
  --db data/shahed_targets.db \
  --raw-dir data/raw_shahed \
  --max-per-source 10 \
  --execute
```

**Інкрементальне довантаження нових відео по Telegram і YouTube** (повторний запуск на ту саму БД автоматично пропускає наявні пости та бінарні дублікати):

```bash
for plat in telegram youtube; do
  python -m src.run_ingest \
    --sources configs/sources_shahed.yaml \
    --platform "$plat" \
    --db data/shahed_targets.db \
    --raw-dir data/raw_shahed \
    --max-per-source 15 \
    --execute
done
```

Запуск одного конкретного джерела:

```bash
python -m src.run_ingest \
  --sources configs/sources_shahed.yaml \
  --source reddit_combatfootage_shahed \
  --db data/shahed_targets.db \
  --raw-dir data/raw_shahed \
  --max-per-source 10 \
  --execute
```

### 2. Статистика та CSV-звіти (`src.report_stats`)

```bash
# Повний консольний звіт по data/shahed_targets.db
python -m src.report_stats

# Фільтр по платформі або перевірка іншої БД
python -m src.report_stats --platform reddit
python -m src.report_stats --db data/ops_state.db

# Експорт розширеної статистики по джерелах у CSV
python -m src.report_stats --csv "data/reports/shahed_stats_$(date +%F).csv"
```

Експортований CSV містить метрики по кожному джерелу: кількість файлів, обсяг на диску (`size_mb`), сумарну тривалість (`duration_min`), статистику тривалості (`avg_sec`, `p25_sec`, `median_sec`, `p75_sec`), частку HD-відео (`hd_720p_files`, `hd_720p_pct`), розбивку за роздільністю (`res_1080p_plus`, `res_720p`, `res_480p`, `res_under_480p`), орієнтацію (`landscape`, `portrait`), перевірку відсутніх на диску файлів (`missing_on_disk`) та часовий діапазон публікацій.

### 3. Перевірка тестів

```bash
python -m pytest -v
```

---

## Безпека та гігієна репозиторію

* Усі секрети (`.env`, `*.session`, `*cookies*.txt`), локальні бази SQLite (`*.db`), сирі відео (`data/`, `*.mp4`), згенеровані CSV та ваги моделей (`*.pt`, `*.onnx`) виключені через `.gitignore`.
* Перед кожним комітом перевіряйте `git status --short`, щоб уникнути випадкового потрапляння токенів або медіафайлів в історію Git.