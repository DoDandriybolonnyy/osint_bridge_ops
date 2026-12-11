import argparse
import csv
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

RES_BUCKETS = [
    ">= 1080p",
    "720p-1079p",
    "480p-719p",
    "360p-479p",
    "< 360p",
    "unknown",
]

DUR_BUCKETS = [
    "< 10s",
    "10-29s",
    "30-59s",
    "60-119s",
    "120-299s",
    ">= 300s",
    "unknown (0s)",
]


def _get_table_columns(con: sqlite3.Connection, table: str) -> set[str]:
    rows = con.execute(f"PRAGMA table_info({table})").fetchall()
    return {r[1] for r in rows}


def _table_exists(con: sqlite3.Connection, table: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def _fmt_date(val: Optional[str]) -> str:
    if not val:
        return "-"
    return str(val)[:10]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _resolution_bucket(w: int, h: int) -> str:
    if w <= 0 or h <= 0:
        return "unknown"
    short_side = min(w, h)
    if short_side >= 1080:
        return ">= 1080p"
    if short_side >= 720:
        return "720p-1079p"
    if short_side >= 480:
        return "480p-719p"
    if short_side >= 360:
        return "360p-479p"
    return "< 360p"


def _orientation(w: int, h: int) -> str:
    if w <= 0 or h <= 0:
        return "unknown"
    if w > h:
        return "landscape"
    if h > w:
        return "portrait"
    return "square"


def _duration_bucket(dur: float) -> str:
    if dur <= 0:
        return "unknown (0s)"
    if dur < 10:
        return "< 10s"
    if dur < 30:
        return "10-29s"
    if dur < 60:
        return "30-59s"
    if dur < 120:
        return "60-119s"
    if dur < 300:
        return "120-299s"
    return ">= 300s"


def _bar(count: int, total: int, width: int = 20) -> str:
    if total <= 0 or count <= 0:
        return ""
    filled = max(1, round((count / total) * width))
    return "#" * filled


def _print_table(headers: list[str], rows: list[list[str]], right_align: set[int]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            parts.append(cell.rjust(widths[i]) if i in right_align else cell.ljust(widths[i]))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))


def build_report(db_path: Path, platform_filter: Optional[str], csv_out: Optional[Path]) -> int:
    if not db_path.exists():
        print(f"ERROR: Базу даних не знайдено: {db_path}", file=sys.stderr)
        return 1

    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row

    if not _table_exists(con, "raw_assets"):
        print(f"ERROR: Таблиця 'raw_assets' відсутня у {db_path}", file=sys.stderr)
        con.close()
        return 1

    cols = _get_table_columns(con, "raw_assets")
    select_cols = ["platform", "source_id"]
    for opt in ("duration_sec", "width", "height", "file_path", "status", "published_at"):
        select_cols.append(opt if opt in cols else f"NULL AS {opt}")

    sql = f"SELECT {', '.join(select_cols)} FROM raw_assets"
    params: tuple = ()
    if platform_filter:
        sql += " WHERE platform = ?"
        params = (platform_filter,)

    records = con.execute(sql, params).fetchall()
    if not records:
        print(f"У базі {db_path} немає записів (фільтр platform={platform_filter or 'all'}).")
        con.close()
        return 0

    by_source: dict[tuple[str, str], dict] = {}
    by_platform: dict[str, dict] = {}
    by_status: dict[str, int] = defaultdict(int)

    res_stats: dict[str, dict[str, int]] = {
        k: {"count": 0, "landscape": 0, "portrait": 0, "square": 0} for k in RES_BUCKETS
    }
    exact_res_counter: Counter[str] = Counter()

    dur_stats: dict[str, dict[str, float]] = {
        k: {"count": 0, "dur_sec": 0.0} for k in DUR_BUCKETS
    }
    valid_durations: list[float] = []

    for r in records:
        plat = str(r["platform"] or "unknown")
        src = str(r["source_id"] or "unknown")
        dur = float(r["duration_sec"] or 0.0)
        w = int(r["width"] or 0)
        h = int(r["height"] or 0)
        status = str(r["status"] or "unknown")
        pub = _fmt_date(r["published_at"])
        fpath = Path(r["file_path"]) if r["file_path"] else None

        size_bytes = 0
        missing = 0
        if fpath and fpath.exists():
            size_bytes = fpath.stat().st_size
        else:
            missing = 1

        by_status[status] += 1

        rb = _resolution_bucket(w, h)
        orient = _orientation(w, h)
        res_stats[rb]["count"] += 1
        if orient in ("landscape", "portrait", "square"):
            res_stats[rb][orient] += 1
        if w > 0 and h > 0:
            exact_res_counter[f"{w}x{h}"] += 1

        dbucket = _duration_bucket(dur)
        dur_stats[dbucket]["count"] += 1
        dur_stats[dbucket]["dur_sec"] += dur
        if dur > 0:
            valid_durations.append(dur)

        is_hd = 1 if (w > 0 and h > 0 and min(w, h) >= 720) else 0

        for bucket_map, key in ((by_source, (plat, src)), (by_platform, plat)):
            if key not in bucket_map:
                bucket_map[key] = {
                    "count": 0,
                    "dur_sec": 0.0,
                    "durations": [],
                    "hd_count": 0,
                    "bytes": 0,
                    "missing": 0,
                    "min_date": None,
                    "max_date": None,
                    "sources": set(),
                    "res_1080p": 0,
                    "res_720p": 0,
                    "res_480p": 0,
                    "res_low": 0,
                    "landscape": 0,
                    "portrait": 0,
                }
            b = bucket_map[key]
            b["count"] += 1
            b["dur_sec"] += dur
            if dur > 0:
                b["durations"].append(dur)
            b["hd_count"] += is_hd
            if rb == ">= 1080p":
                b["res_1080p"] += 1
            elif rb == "720p-1079p":
                b["res_720p"] += 1
            elif rb == "480p-719p":
                b["res_480p"] += 1
            elif rb in ("360p-479p", "< 360p"):
                b["res_low"] += 1
            if orient in ("landscape", "portrait"):
                b[orient] += 1
            b["bytes"] += size_bytes
            b["missing"] += missing
            b["sources"].add(src)
            if pub != "-":
                if b["min_date"] is None or pub < b["min_date"]:
                    b["min_date"] = pub
                if b["max_date"] is None or pub > b["max_date"]:
                    b["max_date"] = pub

    total_files = len(records)

    print(f"\n=== СТАТИСТИКА ЗА ДЖЕРЕЛАМИ ({db_path}) ===")
    src_rows: list[list[str]] = []
    csv_rows: list[dict] = []
    sorted_sources = sorted(by_source.items(), key=lambda kv: (kv[0][0], -kv[1]["count"], kv[0][1]))

    for (plat, src), b in sorted_sources:
        mb = b["bytes"] / (1024 * 1024)
        mins = b["dur_sec"] / 60.0
        avg_s = b["dur_sec"] / b["count"] if b["count"] else 0.0
        sorted_durs = sorted(b["durations"])
        p25_s = _percentile(sorted_durs, 25.0) if sorted_durs else 0.0
        med_s = _percentile(sorted_durs, 50.0) if sorted_durs else 0.0
        p75_s = _percentile(sorted_durs, 75.0) if sorted_durs else 0.0
        hd_pct = (b["hd_count"] / b["count"] * 100.0) if b["count"] else 0.0
        date_span = f"{b['min_date'] or '-'}..{b['max_date'] or '-'}"
        src_rows.append([
            plat,
            src,
            str(b["count"]),
            f"{mb:.1f}",
            f"{mins:.1f}",
            f"{avg_s:.0f}",
            f"{hd_pct:.0f}%",
            str(b["missing"]),
            date_span,
        ])
        csv_rows.append({
            "platform": plat,
            "source_id": src,
            "files": b["count"],
            "size_mb": round(mb, 2),
            "duration_min": round(mins, 2),
            "avg_sec": round(avg_s, 1),
            "p25_sec": round(p25_s, 1),
            "median_sec": round(med_s, 1),
            "p75_sec": round(p75_s, 1),
            "hd_720p_files": b["hd_count"],
            "hd_720p_pct": round(hd_pct, 1),
            "res_1080p_plus": b["res_1080p"],
            "res_720p": b["res_720p"],
            "res_480p": b["res_480p"],
            "res_under_480p": b["res_low"],
            "landscape": b["landscape"],
            "portrait": b["portrait"],
            "missing_on_disk": b["missing"],
            "date_from": b["min_date"] or "",
            "date_to": b["max_date"] or "",
        })

    _print_table(
        ["Platform", "Source ID", "Files", "MB", "Min", "Avg(s)", "720p+", "Miss", "Published Range"],
        src_rows,
        right_align={2, 3, 4, 5, 6, 7},
    )

    print("\n=== ПІДСУМОК ЗА ПЛАТФОРМАМИ ===")
    plat_rows: list[list[str]] = []
    tot_sources = 0
    tot_files = 0
    tot_bytes = 0
    tot_sec = 0.0
    tot_miss = 0

    for plat, b in sorted(by_platform.items(), key=lambda kv: -kv[1]["count"]):
        n_src = len(b["sources"])
        tot_sources += n_src
        tot_files += b["count"]
        tot_bytes += b["bytes"]
        tot_sec += b["dur_sec"]
        tot_miss += b["missing"]
        plat_rows.append([
            plat,
            str(n_src),
            str(b["count"]),
            f"{b['bytes'] / (1024 * 1024):.1f}",
            f"{b['dur_sec'] / 60.0:.1f}",
            str(b["missing"]),
        ])

    plat_rows.append([
        "TOTAL",
        str(tot_sources),
        str(tot_files),
        f"{tot_bytes / (1024 * 1024):.1f} ({tot_bytes / (1024 ** 3):.2f} GB)",
        f"{tot_sec / 60.0:.1f}",
        str(tot_miss),
    ])
    _print_table(
        ["Platform", "Sources", "Files", "Disk MB", "Duration (min)", "Missing"],
        plat_rows,
        right_align={1, 2, 3, 4, 5},
    )

    print("\n=== РОЗПОДІЛ ЗА РОЗДІЛЬНІСТЮ (за коротшою стороною) ===")
    res_rows: list[list[str]] = []
    for tier in RES_BUCKETS:
        st = res_stats[tier]
        if st["count"] == 0:
            continue
        share = (st["count"] / total_files) * 100.0
        res_rows.append([
            tier,
            str(st["count"]),
            f"{share:.1f}%",
            str(st["landscape"]),
            str(st["portrait"]),
            str(st["square"]),
            _bar(st["count"], total_files),
        ])
    _print_table(
        ["Tier", "Files", "Share", "Land", "Port", "Sq", "Histogram"],
        res_rows,
        right_align={1, 2, 3, 4, 5},
    )
    if exact_res_counter:
        top_res = ", ".join(f"{res} ({cnt})" for res, cnt in exact_res_counter.most_common(6))
        print(f"Топ роздільностей: {top_res}")

    print("\n=== РОЗПОДІЛ ЗА ТРИВАЛІСТЮ ===")
    dur_rows: list[list[str]] = []
    for bucket in DUR_BUCKETS:
        st = dur_stats[bucket]
        cnt = int(st["count"])
        if cnt == 0:
            continue
        share = (cnt / total_files) * 100.0
        mins = st["dur_sec"] / 60.0
        dur_rows.append([
            bucket,
            str(cnt),
            f"{share:.1f}%",
            f"{mins:.1f}",
            _bar(cnt, total_files),
        ])
    _print_table(
        ["Duration", "Files", "Share", "Total Min", "Histogram"],
        dur_rows,
        right_align={1, 2, 3},
    )
    if valid_durations:
        valid_durations.sort()
        mean_d = sum(valid_durations) / len(valid_durations)
        print(
            "Квантилі тривалості (сек): "
            f"min={valid_durations[0]:.0f} | "
            f"p25={_percentile(valid_durations, 25):.0f} | "
            f"median={_percentile(valid_durations, 50):.0f} | "
            f"p75={_percentile(valid_durations, 75):.0f} | "
            f"p95={_percentile(valid_durations, 95):.0f} | "
            f"max={valid_durations[-1]:.0f} | "
            f"mean={mean_d:.1f}"
        )

    print("\n=== СТАТУСИ В raw_assets ===")
    status_rows = [[st, str(cnt)] for st, cnt in sorted(by_status.items(), key=lambda kv: -kv[1])]
    _print_table(["Status", "Count"], status_rows, right_align={1})

    if _table_exists(con, "extracted_frames"):
        frame_stats = con.execute(
            "SELECT status, COUNT(*) FROM extracted_frames GROUP BY status ORDER BY COUNT(*) DESC"
        ).fetchall()
        if frame_stats:
            print("\n=== СТАТУСИ В extracted_frames ===")
            _print_table(
                ["Frame Status", "Count"],
                [[str(r[0]), str(r[1])] for r in frame_stats],
                right_align={1},
            )

    con.close()

    if csv_out:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nCSV збережено: {csv_out}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Звіт по завантажених OSINT-відео з SQLite")
    parser.add_argument("--db", type=Path, default=Path("data/shahed_targets.db"), help="Шлях до БД SQLite")
    parser.add_argument("--platform", type=str, default=None, help="Фільтр: telegram, youtube, reddit, stac")
    parser.add_argument("--csv", type=Path, default=None, help="Зберегти таблицю джерел у CSV")
    args = parser.parse_args()
    sys.exit(build_report(args.db, args.platform, args.csv))


if __name__ == "__main__":
    main()