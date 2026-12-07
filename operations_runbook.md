# OSINT Bridge DataOps — Операційний Runbook (Кроки 1–3)

Цей документ описує повний операційний цикл пошуку, завантаження, нарізки, візуального аудиту (QC) та очистки OSINT-даних для формування фонового датасету (місток `osint_bridge`).

---

## 1. Архітектура та життєвий цикл активів (State Machine)

Усі процеси керуються через конфігурацію-як-код (`configs/*.yaml`) та центральну базу стану `data/ops_state.db` (SQLite у режимі WAL).

### Статуси записів у таблиці `raw_assets`

| Статус | Значення | Поведінка пайплайну |
| :--- | :--- | :--- |
| `ingested` | Сирий файл завантажено на диск і зареєстровано (SHA-256) | Стоїть у черзі на нарізку кадрів (`run_extract`) |
| `extracted` | Нарізка завершена, валідні кадри збережено у `extracted_frames` | Пропускається при повторному `run_ingest` і `run_extract` |
| `rejected_quality` | Жоден кадр не пройшов технічні гейти (blur, exposure, pillarbox) | Заблоковано від повторного завантаження; сирий файл можна очистити (`prune-raw`) |
| `rejected_audit` | Відбраковано після візуального QC (влог, новини, PiP, текст) | **Постійний блекліст (Tombstone):** сирий файл і кадри видалені з диска, запис у БД блокує повторне скачування |

> **Головне правило цілісності (Tombstone Blacklist):** ніколи не виконуйте `DELETE FROM raw_assets` для бракованих відео. Якщо видалити рядок із БД, `run_ingest` втратить пам'ять про цей `external_post_id` і завантажить сміттєве відео знову. Для відбракування завжди використовуйте `src.manage_ops reject`.

---

## 2. Стандартний робочий алгоритм (замкнений цикл)

1. **Ревізія стану та квот:** перевіряєте заповнення матриці, чергу `ingested` та останні активи (`manage_ops status`).
2. **Розвідка джерел (`dry-run`):** запускаєте `run_ingest` **без** `--execute`, оцінюєте заголовки, дати і лічильники відсіву (`rej_dur`, `rej_date`, `rej_kw`, `rej_res`). За потреби правите запити й `exclude_keywords` у `configs/sources_registry.yaml`.
3. **Пакетне завантаження (`--execute`):** завантажуєте контрольований батч (`--max-per-source 2..5`), щоб не заповнювати SSD до верифікації джерела.
4. **Нарізка та технічна фільтрація:** запускаєте `run_extract --execute` — скрипт виконує темпоральне бакетування, фільтрує чорні кадри, `pillarbox`, розмиття (Laplacian), дублікати (SSIM) та обчислює `osd_static_ratio`.
5. **Візуальний QC:** генеруєте контакт-листи (`make_contact_sheet.py`) і за 1–2 хвилини виписуєте 6-символьні префікси `vid` бракованих відео.
6. **Очистка і довантаження наступної партії:** запускаєте `manage_ops reject` по бракованих `vid` (звільняє диск + ставить блекліст), коригуєте фільтри джерела та повторюєте цикл із кроку 2.

---

## 3. Довідник CLI-команд та опцій

Усі команди виконуються з кореня проєкту `~/osint_bridge_ops` в активованому віртуальному середовищі (`source .venv/bin/activate`).

### 3.1 Пошук і завантаження (`python -m src.run_ingest`)

| Опція | За замовчуванням | Опис |
| :--- | :--- | :--- |
| `--execute` | *вимкнено (dry-run)* | Реальне завантаження файлів і запис у БД. Без прапорця — безпечний попередній перегляд |
| `--platform {telegram,youtube,stac}` | *усі* | Обмежити запуск однією платформою |
| `--source <source_id>` | *усі* | Запустити лише одне конкретне джерело з `sources_registry.yaml` |
| `--max-per-source <N>` | `5` | Максимум **нових** завантажень на одне джерело за прогін (уже скачані та блекліст пропускаються) |
| `--matrix <path>` | `configs/coverage_matrix.yaml` | Шлях до конфігу матриці покриття |
| `--sources <path>` | `configs/sources_registry.yaml` | Шлях до реєстру OSINT-джерел |
| `--db <path>` | `data/ops_state.db` | Шлях до SQLite Lineage DB |
| `--raw-dir <path>` | `data/raw` | Коренева папка для сирих відео/супутникових знімків |

### 3.2 Нарізка кадрів і технічні гейти (`python -m src.run_extract`)

| Опція | За замовчуванням | Опис |
| :--- | :--- | :--- |
| `--execute` | *вимкнено (dry-run)* | Виконати нарізку кадрів і оновити статуси в БД |
| `--source <source_id>` | *усі* | Нарізати `ingested` активи лише одного джерела |
| `--limit <N>` | `20` | Максимум сирих файлів за один прогін |
| `--extract-cfg <path>` | `configs/extraction_config.yaml` | Шлях до порогів якості (`sensor_gates`) |
| `--frames-dir <path>` | `data/frames` | Коренева папка для збереження витягнутих JPEG-кадрів |

### 3.3 Генерація контакт-листів QC (`python src/make_contact_sheet.py`)

| Опція | За замовчуванням | Опис |
| :--- | :--- | :--- |
| `--source <source_id>` | *обов'язкова* | Джерело, для якого формуються сітки 4×6 (по 24 кадри) |
| `--db <path>` | `data/ops_state.db` | Шлях до БД |
| `--out-dir <path>` | `data/audit` | Папка збереження файлів `sheet_<source>_*.jpg` |

### 3.4 Обслуговування, очистка та блекліст (`python -m src.manage_ops`)

Глобальні опції перед підкомандою: `--db <path>`, `--frames-dir <path>`.

| Підкоманда | Опції | Дія |
| :--- | :--- | :--- |
| `status` | — | Зведена таблиця по `raw_assets`, `extracted_frames` та останні 20 активів із 6-символьними `vid` |
| `reject` | `--assets <vid...>` або `--source <id>`, `--keep-raw`, `--execute` | Видаляє кадри та сирий файл із диска (якщо не передано `--keep-raw`), чистить `extracted_frames`, ставить `status = 'rejected_audit'` |
| `reextract` | `--assets <vid...>` або `--source <id>`, `--execute` | Видаляє нарізані кадри й повертає статус `extracted`/`rejected_quality` у `ingested` (пропускає активи, якщо сирого файлу вже немає на диску) |
| `prune-raw` | `--statuses <st...>`, `--execute` | Видаляє сирі відеофайли з `data/raw/` для вибраних статусів (за замовчуванням: `rejected_audit rejected_quality`), зберігаючи всі записи БД і кадри |

---

## 4. Операційні сценарії (Playbooks)

### Сценарій 1: Щоденний огляд стану та розвідка прогалин
```bash
python -m src.manage_ops status
python -m src.run_ingest --max-per-source 3
```
*Результат:* бачите поточні обсяги в БД, дефіцит по пріоритетах (`P0` → `P1` → `P2`) та нові кандидати без витрати трафіку й диска.

### Сценарій 2: Відбракування поганих відео після QC і завантаження наступної партії
Після перегляду `data/audit/sheet_<source>_1.jpg` ви визначили браковані ролики (наприклад, `1fc023` та `96b61f`):
```bash
# 1. Dry-run перевірка списку видалення і обсягу звільненого місця
python -m src.manage_ops reject --assets 1fc023 96b61f

# 2. Виконання очистки + запис у постійний блекліст
python -m src.manage_ops reject --assets 1fc023 96b61f --execute

# 3. Завантаження наступних 3 НОВИХ відео (заблоковані пропустяться як [SKIP-DUP])
python -m src.run_ingest --source yt_thermal_drone_field --execute --max-per-source 3

# 4. Нарізка щойно завантажених файлів і формування нового контакт-листа
python -m src.run_extract --source yt_thermal_drone_field --execute
python src/make_contact_sheet.py --source yt_thermal_drone_field
```

### Сценарій 3: Вичерпання пулу пошуку YouTube
Якщо `run_ingest` повертає `matched: 0` при високому `skipped_dup` або `rej_kw`:
1. Проаналізуйте лічильники `Result <source_id>: {'scanned': ..., 'skipped_dup': ..., 'rej_dur': ..., 'rej_date': ..., 'rej_kw': ..., 'rej_res': ...}`.
2. Якщо високий `skipped_dup` — пул `ytsearch50:` вичерпано. Збільште вибірку до `ytsearch100:`, переформулюйте ключові слова або вкажіть у `handle_or_query` прямий URL профільного каналу (`https://www.youtube.com/@ChannelName/videos`) чи плейлиста.
3. Якщо високий `rej_kw` — перевірте, чи не занадто жорсткі слова у `exclude_keywords` (заголовки) або `include_keywords`.
4. Перевірте оновлений запит у `dry-run`:
   ```bash
   python -m src.run_ingest --source yt_thermal_drone_field --max-per-source 5
   ```

### Сценарій 4: Зміна порогів якості та перенарізка вже скачаних відео
Якщо ви відкалібрували `min_laplacian_var`, `border_crop_pct` або логіку `frame_extractor.py`, повторно качати відео не потрібно:
```bash
# 1. Перевірити, які активи готові до перенарізки (сирі файли мають бути на диску)
python -m src.manage_ops reextract --source yt_fpv_urban_ruins

# 2. Скинути в ingested і перенарізати
python -m src.manage_ops reextract --source yt_fpv_urban_ruins --execute
python -m src.run_extract --source yt_fpv_urban_ruins --execute
python src/make_contact_sheet.py --source yt_fpv_urban_ruins
```

### Сценарій 5: Звільнення SSD від важких сирих відео без втрати історії
Коли сирі `.mp4`/`.webm` займають багато місця, але ви хочете зберегти захист від повторного скачування та всі нарізані кадри:
```bash
# Безпечна очистка лише відбракованих відео (dry-run -> execute):
python -m src.manage_ops prune-raw
python -m src.manage_ops prune-raw --execute

# Агресивна очистка (включно з уже перевіреними extracted відео):
python -m src.manage_ops prune-raw --statuses rejected_audit rejected_quality extracted --execute
```
*Примітка:* після видалення сирого файлу для `extracted` активу повторна перенарізка (`reextract`) для нього стане недоступною, але кадри в `data/frames/` та запис у блеклісті збережуться.

### Сценарій 6: Налаштування та запуск Telegram-джерела (після підключення сервісної SIM)
1. Заповніть у `.env` дані окремого сервісного акаунту (`TG_API_ID`, `TG_API_HASH`, `TG_SESSION_PATH=data/osint_worker`) та `SOCKS5_*` проксі.
2. Виконайте одноразову інтерактивну авторизацію:
   ```bash
   python -m src.auth_telegram
   ```
3. Увімкніть джерело (`enabled: true`) і вкажіть цільовий канал у `configs/sources_registry.yaml`.
4. Проженіть `dry-run` і пілотний збір:
   ```bash
   python -m src.run_ingest --platform telegram --max-per-source 3
   python -m src.run_ingest --platform telegram --execute --max-per-source 2
   ```

### Сценарій 7: Ізольований OPSEC-запуск у Docker
Контейнер працює від непривілейованого користувача `osintuser` (`UID 1000`), із `read_only: true` та `cap_drop: ALL`:
```bash
# Обов'язково перезбирати після будь-яких змін у src/ або requirements.txt
docker compose build

# Dry-run у контейнері
docker compose run --rm osint-ingestor --platform stac --max-per-source 2

# Реальне завантаження у контейнері
docker compose run --rm osint-ingestor --platform stac --execute --max-per-source 2
```

### Сценарій 8: Регресійна перевірка перед комітом або масштабуванням
```bash
pytest -v
```
Усі тести (контракти матриці, Lineage DB, STAC, фільтри нарізки, OSD, `manage_ops`) працюють офлайн без доступу до інтернету.

---

## 5. Чеклист безпеки (OPSEC) і гігієни репозиторію

* `.gitignore` блокує потрапляння в Git файлів `.env`, `*.session`, `data/`, `*.db*`, `*.part`.
* Telegram-збір виконується виключно через окрему сервісну SIM/eSIM і SOCKS5-проксі; у `run_ingest` стоїть fail-fast захист проти інтерактивного зависання.
* Кожна деструктивна команда (`run_ingest`, `run_extract`, `manage_ops reject/reextract/prune-raw`) за замовчуванням працює в режимі `dry-run` і вимагає явного прапорця `--execute`.