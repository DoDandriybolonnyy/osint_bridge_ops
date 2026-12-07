# OSINT Bridge DataOps — Операційний Runbook (Кроки 1–6)

Цей документ описує повний операційний цикл пошуку, завантаження, нарізки, багаторівневої дедуплікації, VLM-скринінгу, візуального аудиту (QC), версіонованого експорту Handoff-пакетів та передачі даних у `data_ops_lab` для формування фонового датасету (місток `osint_bridge`).

---

## 1. Архітектура та життєвий цикл активів (State Machine)

Усі процеси керуються через конфігурацію-як-код (`configs/*.yaml`) та центральну базу стану `data/ops_state.db` (SQLite у режимі WAL із `PRAGMA foreign_keys=ON`).

### 1.1 Статуси сирих файлів (`raw_assets`)

| Статус | Значення | Поведінка пайплайну |
| :--- | :--- | :--- |
| `ingested` | Сирий файл завантажено на диск і зареєстровано (SHA-256) | Стоїть у черзі на нарізку кадрів (`run_extract`) |
| `extracted` | Нарізка завершена, валідні кадри збережено у `extracted_frames` | Пропускається при повторному `run_ingest` і `run_extract` |
| `rejected_quality` | Жоден кадр не пройшов технічні гейти (blur, exposure, pillarbox) | Заблоковано від повторного завантаження; сирий файл можна очистити (`prune-raw`) |
| `rejected_audit` | Відбраковано після візуального QC (влог, новини, PiP, UI пульта) | **Постійний блекліст (Tombstone):** сирий файл і кадри видалені з диска, запис у БД блокує повторне скачування |

### 1.2 Статуси кадрів (`extracted_frames`), дедуплікація та скринінг

| Статус `extracted_frames` | Пов'язана таблиця | Значення |
| :--- | :--- | :--- |
| `extracted` | — | Кадр пройшов технічні фільтри Кроку 3 і чекає на дедуплікацію (`run_dedup`) |
| `dedup_passed` | `frame_dedup_index` (`dup_stage='unique'`) | Канонічний унікальний кадр (`cluster_id = frame_id`, `embedding_blob` збережено); чекає на Крок 5 (`run_screen`) |
| `dedup_rejected` | `frame_dedup_index` (`phash` / `embedding`) | Дублікат, прив'язаний через `duplicate_of` і `cluster_id` до канонічного кадру |
| `vlm_clean` | `frame_screening` (`reject_reason IS NULL`) | Перевірений фоновий кадр із призначеною коміркою `assigned_cell_id`; враховується в `cell_progress` і готовий до Кроку 6 (`run_export`) |
| `vlm_rejected` | `frame_screening` (`reject_reason`) | Відсіяний на Кроці 5 (не-дрон, інтерфейс пульта, контамінація цілями, крупний план); готовий до аудиту або `rescreen` |

### 1.3 Облік Handoff-релізів (`export_batches` / `export_items`)

Кожен експорт у `data/exports/<release_id>/` фіксується як **ім'ютабельний реліз** із контрольною сумою `manifest_sha256` та прив'язкою кожного кадру до його маршруту в `data_ops_lab`:

| Рівень (`quality_tier`) | Умова призначення | Маршрут (`route`) | Куди йде в `data_ops_lab` |
| :--- | :--- | :--- | :--- |
| `tier_1` | `clean_terrain`, `osd_risk_flag=False`, `aerial_score >= 0.80` | `direct_release_negative` (85%) | Напряму в YOLO11-OBB `train`/`val`/`test` із порожнім `.txt`-лейблом |
| `tier_1` (QA-вибірка) | Детерміновані `15%` (`clean_qa_sample_ratio`) від `tier_1` | `label_studio_batch` (`qa_audit_sample=true`) | На вибірковий QA-аудит у Label Studio |
| `tier_2` | `hard_negative` або `osd_risk_flag=True` або `aerial_score < 0.80` | `label_studio_batch` | У 1:1 батчі анотаторів Label Studio для верифікації / OBB-розмітки |

> **Головне правило цілісності (Tombstone Blacklist):** ніколи не виконуйте `DELETE FROM raw_assets` для бракованих відео. Якщо видалити рядок із БД, `run_ingest` втратить пам'ять про цей `external_post_id` і завантажить сміттєве відео знову. Для відбракування завжди використовуйте `src.manage_ops reject`.

---

## 2. Стандартний робочий алгоритм (замкнений цикл)

1. **Ревізія стану та квот:** перевіряєте заповнення матриці, чергу `ingested` та останні активи (`manage_ops status`).
2. **Розвідка джерел (`dry-run`):** запускаєте `run_ingest` **без** `--execute`, оцінюєте дефіцит у `COVERAGE GAP REPORT` (який автоматично оновлюється за `vlm_clean`), заголовки та лічильники відсіву (`rej_dur`, `rej_date`, `rej_kw`, `rej_res`). За потреби правите `configs/sources_registry.yaml`.
3. **Пакетне завантаження (`--execute`):** завантажуєте контрольований батч (`--max-per-source 2..5`), щоб не заповнювати SSD до верифікації джерела.
4. **Нарізка та технічна фільтрація (Крок 3):** запускаєте `run_extract --execute` — темпоральне бакетування, фільтрація чорних кадрів, `pillarbox`, розмиття (Laplacian), SSIM, сенсорний кроп та оцінка `osd_static_ratio`.
5. **Багаторівнева дедуплікація (Крок 4):** запускаєте `run_dedup --execute` — відсікає точні/перекодовані копії (`pHash`) і семантично близькі сцени (`OpenCLIP`), зберігаючи кластери та L2-нормалізовані вектори у `frame_dedup_index`.
6. **VLM-скринінг і синхронізація матриці (Крок 5):** запускаєте `run_screen --execute` — відсіює не-дрон кадри (CLIP zero-shot поверх готових ембедингів), перевіряє контамінацію об'єктами (YOLO11n), призначає біом/сезон/комірку й оновлює `cell_progress`.
7. **Візуальний QC (контакт-листи):** переглядаєте сітки `vlm_rejected` та вибірково `vlm_clean` (`make_contact_sheet.py --status ...`), щоб виявити хибні відсіви або браковані відео.
8. **Корекція і наступна партія:** проблемні відео відправляєте у блекліст (`manage_ops reject`), після правки порогів нарізки використовуєте `reextract`, після правки промптів скринінгу — `rescreen`.
9. **Handoff-експорт і передача в `data_ops_lab` (Крок 6):** формуєте версіонований пакет (`run_export --execute --only-new`) та імпортуєте його в `data_ops_lab` через адаптер `import_osint_handoff.py` (негативи в YOLO11-OBB датасет + батчі в Label Studio + DVC-реліз).

---

## 3. Довідник CLI-команд та технічні деталі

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
| `--extract-cfg <path>` | `configs/extraction_config.yaml` | Шлях до сенсорних порогів якості (`sensor_gates`) |
| `--frames-dir <path>` | `data/frames` | Коренева папка для збереження витягнутих JPEG-кадрів |

### 3.3 Багаторівнева дедуплікація (`python -m src.run_dedup`)

| Опція | За замовчуванням | Опис |
| :--- | :--- | :--- |
| `--execute` | *вимкнено (dry-run)* | Запустити дедуплікацію та записати результати у `frame_dedup_index` і `extracted_frames` |
| `--source <source_id>` | *усі* | Обробити `extracted` кадри лише одного джерела |
| `--no-embeddings` | *вимкнено* | Пропустити Етап 2 (CLIP) і виконати лише швидкий Етап 1 (`pHash`) на CPU |
| `--dedup-cfg <path>` | `configs/dedup_config.yaml` | Шлях до конфігу порогів дедуплікації |
| `--db <path>` | `data/ops_state.db` | Шлях до SQLite Lineage DB |

**Технічні деталі Кроку 4 (`configs/dedup_config.yaml` та `src/processing/deduplicator.py`):**

* **Політика канонічного кадру (`keep_policy`):** кадри сортуються за `(osd_risk_flag ASC, laplacian_var DESC, frame_id ASC)` — у групі дублікатів завжди лишається найрізкіший кадр без OSD.
* **Рівень 1 — `pHash` (2D-DCT OpenCV):** 64-бітний хеш без DC-компоненти, поріг `phash_max_hamming: 8`.
* **Рівень 2 — `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`):** автоматичний вибір CUDA/CPU, `embedding_batch_size: 16`, поріг `embedding_max_cosine_sim: 0.92` (для монотонних сцен можна підняти до `0.94`), ізоляція по сенсорах (`same_sensor_only: true`).
* **Інкрементальність і кеш векторів:** L2-нормалізовані `float32`-вектори зберігаються в `frame_dedup_index.embedding_blob` і повторно використовуються на Кроці 5 без перерахунку.

### 3.4 VLM-скринінг і верифікація фонів (`python -m src.run_screen`)

| Опція | За замовчуванням | Опис |
| :--- | :--- | :--- |
| `--execute` | *вимкнено (dry-run)* | Виконати скринінг, записати рішення в `frame_screening` та оновити `cell_progress` |
| `--source <source_id>` | *усі* | Скринити `dedup_passed` кадри лише одного джерела |
| `--no-detector` | *вимкнено* | Виконати лише CLIP zero-shot (Етапи А–Б) без запуску YOLO-детектора |
| `--matrix <path>` | `configs/coverage_matrix.yaml` | Шлях до матриці покриття (для призначення комірок та класу фону) |
| `--screen-cfg <path>` | `configs/screening_config.yaml` | Шлях до промптів CLIP і параметрів детектора |
| `--db <path>` | `data/ops_state.db` | Шлях до SQLite Lineage DB |

**Технічні деталі Кроку 5 (`configs/screening_config.yaml` та `src/processing/vlm_screener.py`):**

* **Zero Image Re-encoding:** скринер читає готові 512-вимірні вектори з `frame_dedup_index.embedding_blob` (fallback-кодування зображення виконується лише якщо Крок 4 проганяли з `--no-embeddings`). Текстові промпти кодуються один раз за запуск.
* **Етап А — CLIP Domain Gate:** порівнює максимальну схожість із `positive_prompts` проти `negative_prompts` (`person_closeup`, `text_slide`, `controller_ui`, `split_screen_ui`, `indoor_studio`, `ground_level`) через бінарний softmax (`softmax_temperature: 0.03`). Кадри з `aerial_score < 0.55` відхиляються (`non_aerial:<tag>`).
* **Етап Б — Автотегування та прив'язка комірки:** CLIP класифікує `predicted_biome` і `predicted_season`; `_resolve_assigned_cell()` призначає комірку матриці за пріоритетом: (1) точний збіг `(sensor, biome, season)`, (2) збіг за `biome` серед цільових комірок відео, (3) перша валідна цільова комірка джерела.
* **Етап В — Target Contamination Gate (`YOLO11n`):** сенсори у `skip_sensors: ["satellite_eo", "lwir_thermal"]` пропускають RGB COCO-детектор; перевірка крупного плану (`max_box_area_ratio: 0.25`) обмежена релевантними класами (`forbidden_classes_clean | forbidden_classes_hardneg`).
* **Зворотний зв'язок із матрицею:** після прогону `recompute_cell_progress()` синхронізує `cell_progress` виключно за `vlm_clean` кадрами. Таблиця `frame_screening` створена з `ON DELETE CASCADE` до `extracted_frames`.

### 3.5 Генерація контакт-листів QC (`python src/make_contact_sheet.py`)

| Опція | За замовчуванням | Опис |
| :--- | :--- | :--- |
| `--source <source_id>` | *опційна* | Фільтр по конкретному джерелу (обов'язково передати `--source` або `--status`) |
| `--status <status>` | *опційна* | Фільтр по статусу кадру: `vlm_rejected`, `vlm_clean`, `dedup_rejected`, `extracted`. Для `vlm_rejected` сортує за `aerial_score ASC` і виводить причину відсіву |
| `--db <path>` | `data/ops_state.db` | Шлях до БД |
| `--out-dir <path>` | `data/audit` | Папка збереження файлів `sheet_<prefix>_*.jpg` (сітки 4×6 по 24 кадри) |

### 3.6 Обслуговування, очистка та блекліст (`python -m src.manage_ops`)

Глобальні опції перед підкомандою: `--db <path>`, `--frames-dir <path>`. Усі операції очищення автоматично дотримуються `FOREIGN KEY` (`frame_dedup_index`, `frame_screening`, `export_items`), повертають осиротілі дублікати інших активів у чергу `extracted` і синхронізують `cell_progress`.

| Підкоманда | Опції | Дія |
| :--- | :--- | :--- |
| `status` | — | Зведена таблиця по `raw_assets`, `extracted_frames` та останні 20 активів із 6-символьними `vid` |
| `reject` | `--assets <vid...>` або `--source <id>`, `--keep-raw`, `--execute` | Видаляє кадри та сирий файл із диска (якщо без `--keep-raw`), чистить БД із рек'юінгом осиротілих дублів, ставить `status = 'rejected_audit'`, перераховує `cell_progress` |
| `reextract` | `--assets <vid...>` або `--source <id>`, `--execute` | Видаляє нарізані кадри та записи дедуплікації/скринінгу, повертає статус `extracted`/`rejected_quality` у `ingested` (пропускає активи без сирого файлу на диску) |
| `rescreen` | `--assets <vid...>` / `--source <id>` / `--all`, `--statuses <st...>`, `--execute` | Скидає результати Кроку 5 (`vlm_rejected` за замовчуванням або `vlm_clean`) назад у `dedup_passed`, **зберігаючи `frame_dedup_index` та ембединги**, і оновлює `cell_progress` |
| `prune-raw` | `--statuses <st...>`, `--execute` | Видаляє сирі відеофайли з `data/raw/` для вибраних статусів (за замовчуванням: `rejected_audit rejected_quality`), зберігаючи всі записи БД і кадри |

### 3.7 Експорт Handoff-пакета для `data_ops_lab` (`python -m src.run_export`)

| Опція | За замовчуванням | Опис |
| :--- | :--- | :--- |
| `--execute` | *вимкнено (dry-run)* | Створити ім'ютабельний каталог релізу в `data/exports/<release_id>/` та зареєструвати його в БД |
| `--release-id <id>` | `<dataset_version>_YYYYMMDD_HHMM` | Унікальна назва релізу (повторний запис у існуючий `release_id` заблоковано) |
| `--only-new` | *вимкнено* | Інкрементальний режим: експортувати лише `vlm_clean` кадри, яких ще немає в `export_items` |
| `--source <source_id>` | *усі* | Обмежити експорт одним джерелом |
| `--export-cfg <path>` | `configs/export_config.yaml` | Шлях до правил маршрутизації (`tier_1`/`tier_2`, `split_ratios`, `clean_qa_sample_ratio`) |
| `--matrix <path>` | `configs/coverage_matrix.yaml` | Шлях до матриці покриття (визначення `clean_terrain` vs `hard_negative` та snapshot дефіцитів) |
| `--out-dir <path>` | `data/exports` | Коренева папка вихідних Handoff-пакетів |

**Технічні деталі Кроку 6 (`configs/export_config.yaml` та `src/processing/exporter.py`):**

* **Захист від Data Leakage:** для кожного кадру формується `split_group_id = "{source_id}:{asset_id}"`. Функція `assign_group_split()` детерміновано (через SHA-256) призначає спліт `train`/`val`/`test` (80/10/10) на рівні вихідного відео — усі кадри одного ролика завжди потрапляють в один спліт навіть між різними інкрементальними релізами.
* **Структура вихідного пакета `data/exports/<release_id>/`:**
  * `images/clean_terrain/` та `images/hard_negative/` — верифіковані JPEG-кадри;
  * `labels_obb_empty/` — порожні `.txt`-файли для всіх `direct_release_negative` (готовий формат негативів YOLO11-OBB);
  * `manifest.jsonl` — канонічний контракт (1 рядок = 1 `HandoffManifestRecord` із SHA-256, `split_group_id`, `quality_tier`, `route`, `osd_risk_flag`);
  * `label_studio_tasks.json` та `label_studio_batches/batch_NNN.json` — нарізані завдання для імпорту в Label Studio (`tier_2` + 15% QA-вибірка `tier_1`);
  * `export_summary.json` — паспорт релізу з `manifest_sha256` та зрізом покриття матриці.

---

## 4. Операційні сценарії (Playbooks)

### Сценарій 1: Щоденний огляд стану та розвідка прогалин
```bash
python -m src.manage_ops status
python -m src.run_ingest --max-per-source 3
```
*Результат:* бачите поточні обсяги в БД, актуальний дефіцит по `vlm_clean` (`P0` → `P1` → `P2`) та нові кандидати без витрати трафіку й диска.

### Сценарій 2: Повний прогін нового батчу (Ingest → Extract → Dedup → Screen → QC)
```bash
# 1. Завантажити нову партію (наприклад, 3 відео для тепловізора)
python -m src.run_ingest --source yt_thermal_drone_field --execute --max-per-source 3

# 2. Нарізати кадри за сенсорними порогами
python -m src.run_extract --source yt_thermal_drone_field --execute

# 3. Прогнати двоступеневу дедуплікацію (pHash + OpenCLIP)
python -m src.run_dedup --source yt_thermal_drone_field --execute

# 4. Прогнати VLM-скринінг і оновити прогрес матриці
python -m src.run_screen --source yt_thermal_drone_field --execute

# 5. Перевірити статистику скринінгу та зібрати контакт-листи QC
sqlite3 data/ops_state.db "SELECT f.source_id, f.status, COALESCE(s.reject_reason, 'PASS') AS reason, COUNT(*) AS cnt FROM extracted_frames f JOIN frame_screening s ON f.frame_id = s.frame_id GROUP BY f.source_id, f.status, reason ORDER BY f.source_id, f.status;"
python src/make_contact_sheet.py --source yt_thermal_drone_field --status vlm_clean
python src/make_contact_sheet.py --status vlm_rejected
```

### Сценарій 3: Аудит відсіяних кадрів і калібрування промптів/детектора (`rescreen`)
Якщо на контакт-листі `sheet_all_vlm_rejected_1.jpg` виявлено хибні відсіви (наприклад, низький політ над лісом або галюцинація детектора):
1. Відредагуйте промпти, `min_aerial_score` або `skip_sensors` у `configs/screening_config.yaml`.
2. Скиньте статус лише відхилених кадрів (ембединги залишаються в базі) та перепроженіть Крок 5:
```bash
# Dry-run перевірка кількості кадрів для повторного скринінгу
python -m src.manage_ops rescreen --source yt_winter_forest_eo

# Скидання vlm_rejected -> dedup_passed і швидкий перерахунок
python -m src.manage_ops rescreen --source yt_winter_forest_eo --execute
python -m src.run_screen --source yt_winter_forest_eo --execute

# Якщо треба перепрогнати ВСІ кадри (включно з vlm_clean) після серйозної зміни промптів:
python -m src.manage_ops rescreen --all --statuses vlm_rejected vlm_clean --execute
python -m src.run_screen --execute
```

### Сценарій 4: Швидка дедуплікація без GPU / CLIP (лише `pHash`)
```bash
python -m src.run_dedup --no-embeddings
python -m src.run_dedup --no-embeddings --execute
```
*Примітка:* цей режим не зберігає `embedding_blob`; під час подальшого `run_screen` скринер автоматично використає fallback-кодування зображень.

### Сценарій 5: Калібрування порогу схожості CLIP і перерахунок індексу
1. Оновіть `embedding_max_cosine_sim` у `configs/dedup_config.yaml` (наприклад, з `0.92` до `0.94`).
2. Скиньте індекс дедуплікації та скринінг для потрібного джерела і запустіть Кроки 4–5 повторно:
```bash
sqlite3 data/ops_state.db "
DELETE FROM frame_screening
WHERE frame_id IN (SELECT frame_id FROM extracted_frames WHERE source_id = 'stac_s2_nadir_fields');
DELETE FROM frame_dedup_index
WHERE frame_id IN (SELECT frame_id FROM extracted_frames WHERE source_id = 'stac_s2_nadir_fields');
UPDATE extracted_frames
SET status = 'extracted'
WHERE source_id = 'stac_s2_nadir_fields' AND status IN ('dedup_passed', 'dedup_rejected', 'vlm_clean', 'vlm_rejected');
"
python -m src.run_dedup --source stac_s2_nadir_fields --execute
python -m src.run_screen --source stac_s2_nadir_fields --execute
```

### Сценарій 6: Відбракування поганих відео після QC і завантаження наступної партії
Після перегляду контакт-листів ви визначили браковані ролики (наприклад, `3f2213` та `a5c47c` із записом екрана пульта):
```bash
# 1. Dry-run перевірка списку видалення і обсягу звільненого місця
python -m src.manage_ops reject --assets 3f2213 a5c47c

# 2. Очистка диска + FK-безпечна очистка БД + постійний блекліст + оновлення cell_progress
python -m src.manage_ops reject --assets 3f2213 a5c47c --execute

# 3. Завантаження наступних 3 НОВИХ відео (заблоковані пропустяться як [SKIP-DUP])
python -m src.run_ingest --source yt_thermal_drone_field --execute --max-per-source 3

# 4. Нарізка, дедуплікація і скринінг нових файлів (плюс осиротілих дублів, якщо такі повернулись)
python -m src.run_extract --source yt_thermal_drone_field --execute
python -m src.run_dedup --source yt_thermal_drone_field --execute
python -m src.run_screen --source yt_thermal_drone_field --execute
```

### Сценарій 7: Вичерпання пулу пошуку YouTube
Якщо `run_ingest` повертає `matched: 0` при високому `skipped_dup` або `rej_kw`:
1. Проаналізуйте лічильники `Result <source_id>: {'scanned': ..., 'skipped_dup': ..., 'rej_dur': ..., 'rej_date': ..., 'rej_kw': ..., 'rej_res': ...}`.
2. Якщо високий `skipped_dup` — пул `ytsearch50:` вичерпано. Розширте до `ytsearch100:`, змініть формулювання або вкажіть у `handle_or_query` прямий URL профільного каналу (`https://www.youtube.com/@ChannelName/videos`) чи плейлиста.
3. Перевірте оновлений запит у `dry-run`:
```bash
python -m src.run_ingest --source yt_thermal_drone_field --max-per-source 5
```

### Сценарій 8: Зміна порогів нарізки/кропу та перенарізка вже скачаних відео
Якщо змінили `border_crop_pct`, `min_laplacian_var` або фільтри `frame_extractor.py`, повторно качати відео не потрібно:
```bash
python -m src.manage_ops reextract --assets 6f000d --execute
python -m src.run_extract --source yt_thermal_drone_field --execute
python -m src.run_dedup --source yt_thermal_drone_field --execute
python -m src.run_screen --source yt_thermal_drone_field --execute
python src/make_contact_sheet.py --source yt_thermal_drone_field --status vlm_clean
```

### Сценарій 9: Звільнення SSD від важких сирих відео без втрати історії
Видаляє `.mp4`/`.webm` із `data/raw/`, залишаючи захист від повторного скачування, кадри, індекс дедуплікації та результати скринінгу:
```bash
# Безпечна очистка лише відбракованих відео (dry-run -> execute):
python -m src.manage_ops prune-raw
python -m src.manage_ops prune-raw --execute

# Агресивна очистка (включно з уже перевіреними extracted відео):
python -m src.manage_ops prune-raw --statuses rejected_audit rejected_quality extracted --execute
```
*Примітка:* після видалення сирого файлу для `extracted` активу повторна перенарізка (`reextract`) для нього недоступна, але кадри, індекс дедуплікації, `frame_screening` і блекліст збережуться.

### Сценарій 10: Налаштування та запуск Telegram-джерела (після підключення сервісної SIM)
1. Заповніть у `.env` дані окремого сервісного акаунту (`TG_API_ID`, `TG_API_HASH`, `TG_SESSION_PATH=data/osint_worker`) та `SOCKS5_*` проксі.
2. Виконайте одноразову інтерактивну авторизацію: `python -m src.auth_telegram`.
3. Увімкніть джерело (`enabled: true`) і вкажіть цільовий канал у `configs/sources_registry.yaml`.
4. Проженіть `dry-run` і пілотний збір:
```bash
python -m src.run_ingest --platform telegram --max-per-source 3
python -m src.run_ingest --platform telegram --execute --max-per-source 2
```

### Сценарій 11: Ізольований OPSEC-запуск у Docker
Контейнер працює від непривілейованого користувача `osintuser` (`UID 1000`), із `read_only: true` та `cap_drop: ALL`:
```bash
docker compose build
docker compose run --rm osint-ingestor --platform stac --max-per-source 2
docker compose run --rm osint-ingestor --platform stac --execute --max-per-source 2
```

### Сценарій 12: Регресійна перевірка перед комітом або релізом
```bash
pytest -v
```
Усі 23 офлайн-тести (`test_pipeline.py`, `test_extraction.py`, `test_manage_ops.py`, `test_dedup.py`, `test_screening.py`, `test_export.py`) працюють без доступу до інтернету та без завантаження ваг CLIP/YOLO.

### Сценарій 13: Формування першого та інкрементальних Handoff-релізів (Крок 6)
```bash
# 1. Dry-run першого повного релізу
python -m src.run_export --release-id osint_bg_v0.1

# 2. Реальна збірка ім'ютабельного пакета в data/exports/osint_bg_v0.1/
python -m src.run_export --release-id osint_bg_v0.1 --execute

# 3. Перевірка паспорта релізу
cat data/exports/osint_bg_v0.1/export_summary.json

# 4. Наступний інкрементальний реліз (тільки нові vlm_clean кадри, що прийшли після v0.1)
python -m src.run_export --release-id osint_bg_v0.2 --only-new --execute
```

### Сценарій 14: Підключення Handoff-пакета до `data_ops_lab`
Виконується з репозиторію `data_ops_lab` через адаптер `scripts/import_osint_handoff.py` (за замовчуванням у режимі `dry-run`):

```bash
# 1. Попередній перегляд (перевірка SHA-256 маніфесту, лімітів фону та розбивки батчів)
python scripts/import_osint_handoff.py \
  --handoff-dir ~/osint_bridge_ops/data/exports/osint_bg_v0.1 \
  --obb-dataset-dir data/releases/v1.4_obb \
  --max-bg-ratio 0.10 \
  --ls-out-dir data/ls_batches/osint_bg_v0.1 \
  --annotators annotator_1 annotator_2 \
  --public-s3-url http://127.0.0.1:8333/osint-handoff

# 2. Реальний імпорт у структуру data_ops_lab (--execute)
python scripts/import_osint_handoff.py \
  --handoff-dir ~/osint_bridge_ops/data/exports/osint_bg_v0.1 \
  --obb-dataset-dir data/releases/v1.4_obb \
  --max-bg-ratio 0.10 \
  --ls-out-dir data/ls_batches/osint_bg_v0.1 \
  --annotators annotator_1 annotator_2 \
  --public-s3-url http://127.0.0.1:8333/osint-handoff \
  --execute
```
*Після імпорту:*
* `tier_1` негативи (`direct_release_negative`) розкладено по `images/{train,val,test}` та `labels/{train,val,test}` із дотриманням `split_group_id` та ліміту `--max-bg-ratio` — можна одразу фіксувати версію через `dvc add` / `dvc push` у SeaweedFS.
* `tier_2` + QA-вибірка збережені у 1:1 файлах `batch_<release_id>_<annotator>.json` із заповненим `osd_profile` та S3/local URI — готові до завантаження в Label Studio та обліку через `sync_tracker.py`.

---

## 5. Чеклист безпеки (OPSEC) і гігієни репозиторію

* `.gitignore` блокує потрапляння в Git файлів `.env`, `*.session`, `data/`, `*.db*`, `*.part` та локальних ваг моделей (`*.pt`, зокрема `yolo11n.pt`).
* Telegram-збір виконується виключно через окрему сервісну SIM/eSIM і SOCKS5-проксі; у `run_ingest` стоїть fail-fast захист проти інтерактивного зависання.
* Для ізольованої роботи Кроків 4–5 без виходу в мережу після разового кешування ваг OpenCLIP та `yolo11n.pt` задайте `HF_HUB_OFFLINE=1` у `.env`.
* Ім'ютабельність Handoff-пакетів гарантується блокуванням повторного `release_id` у `ops_state.db` та верифікацією `manifest_sha256` на стороні `data_ops_lab`.
* Кожна деструктивна або записуюча команда (`run_ingest`, `run_extract`, `run_dedup`, `run_screen`, `run_export`, `manage_ops`, `import_osint_handoff`) за замовчуванням працює в режимі `dry-run` і вимагає явного прапорця `--execute`.