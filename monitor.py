"""Пакетная проверка записей и локальный интерактивный отчёт."""
import argparse

from pathlib import Path

from detector import Detector
from experiment import dashboard, save_csv
from prepare import prepare_model

DEFAULT = 0.01


def scan(folder, output, threshold):
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".wav" and p.is_file())
    if not paths:
        raise SystemExit("В папке нет файлов WAV")
    prepare_model()
    detector = Detector()
    results = []
    errors = []
    for path in paths:
        try:
            row = detector.analyze(path)
        except (ValueError, OSError, EOFError) as exc:
            errors.append(dict(filename=path.name, reason=str(exc)))
            print("Пропуск", path.name, exc)
            continue
        row["alert"] = int(row["score"] >= threshold)
        if row["alert"]:
            print(f"Проверить {path.name} с {row['start']:.2f} с")
        results.append(row)
    if errors:
        save_csv(output / "errors.csv", errors)
    if not results:
        raise SystemExit("Нет пригодных записей")
    results.sort(key=lambda r: -r["score"])
    save_csv(output / "scores.csv", results)
    dashboard(results, output / "index.html", threshold)
    print(f"Обработано {len(results)}, тревог {sum(r['alert'] for r in results)}")
    print(output / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("monitoring"))
    parser.add_argument("--threshold", type=float, default=DEFAULT)
    args = parser.parse_args()
    if not args.folder.is_dir() or not 0 <= args.threshold <= 1:
        parser.error("Укажите папку и порог от 0 до 1")
    scan(args.folder, args.out, args.threshold)

