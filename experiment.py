"""Подбор порога на первых двух частях ESC-50 и независимая проверка."""
import csv
import json
from pathlib import Path

from detector import Detector
from prepare import DATA, ROOT, records

REPORT = Path("reports")


def dashboard(rows, output, threshold):
    template = (ROOT / "template.html").read_text(encoding="utf-8")
    # Имена пользовательских файлов остаются текстом даже при наличии HTML.
    data = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    # Переводим только подписи в отчёте. Исходные метки нужны для расчёта метрик.
    labels = (ROOT / "classes_ru.txt").read_text(encoding="utf-8").splitlines()
    with (ROOT / "yamnet_class_map.csv").open(encoding="utf-8") as file:
        names = {r["display_name"]: labels[int(r["index"])] for r in csv.DictReader(file)}
    names.update(chainsaw="Бензопила", engine="Двигатель", rain="Дождь",
                 chirping_birds="Щебет птиц", wind="Ветер")
    template = template.replace("LABELS_JSON", json.dumps(names, ensure_ascii=False))
    html = template.replace("THRESHOLD_VALUE", str(threshold)).replace("ROWS_JSON", data)
    output.write_text(html, encoding="utf-8")


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def measure(rows, threshold):
    tp = fp = tn = fn = 0
    for row in rows:
        positive = row["category"] == "chainsaw"
        alert = row["score"] >= threshold
        if positive:
            tp += int(alert)
            fn += int(not alert)
        else:
            fp += int(alert)
            tn += int(not alert)
    return dict(threshold=threshold, tp=tp, fp=fp, tn=tn, fn=fn,
                precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                f1=2 * tp / max(1, 2 * tp + fp + fn))


def experiment():
    model = Detector()
    rows = []
    for item in records():
        result = model.analyze(DATA / "audio" / item["filename"])
        result.update(category=item["category"], fold=int(item["fold"]),
                      source=item["src_file"])
        rows.append(result)
    tuning = [r for r in rows if r["fold"] <= 2]
    test = [r for r in rows if r["fold"] > 2]
    assert len(tuning) == 80 and len(test) == 120
    assert {r["source"] for r in tuning}.isdisjoint(r["source"] for r in test)

    # При равном F1 предпочитаем более высокую полноту и затем меньший порог.
    grid = [measure(tuning, i / 100) for i in range(1, 101)]
    best = max(grid, key=lambda x: (x["f1"], x["recall"]))
    threshold = best["threshold"]
    for row in rows:
        row["alert"] = int(row["score"] >= threshold)
    metrics = measure(test, threshold)
    save_csv(REPORT / "predictions.csv", rows)
    save_csv(REPORT / "thresholds.csv", grid)
    save_csv(REPORT / "metrics.csv", [dict(split="tuning", **best),
                                      dict(split="test", **metrics)])
    dashboard(test, REPORT / "demo.html", threshold)
    print("Подбор", best)
    print("Проверка", metrics)
    return rows, threshold


if __name__ == "__main__":
    experiment()

