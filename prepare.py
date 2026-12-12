"""Загрузка весов и воспроизводимой выборки для эксперимента."""
import csv
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL = DATA / "yamnet.onnx"
BASE = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/"
CATEGORIES = ("chainsaw", "engine", "rain", "chirping_birds", "wind")


def download(url, path, digest=None):
    """Проверяем файлы до записи, чтобы при обрыве не оставить часть WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            if path.exists():
                content = path.read_bytes()
            else:
                with urlopen(url, timeout=90) as response:
                    content = response.read()
            if digest and hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Контрольная сумма не совпала: {path}")
            if path.suffix == ".wav" and (content[:4] != b"RIFF" or len(content) < 441000):
                raise ValueError(f"Повреждён WAV: {path}")
            if not path.exists():
                path.write_bytes(content)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def prepare_model():
    download("https://huggingface.co/audiomagic/yamnet-onnx/resolve/main/yamnet.onnx",
             MODEL, "d3835ffbbd4a1bb3e777f0ca217b5007907f5171dd5d17c4236b95b2af8f908e")


def records():
    with (DATA / "esc50.csv").open(encoding="utf-8") as file:
        return [r for r in csv.DictReader(file) if r["category"] in CATEGORIES]


def fetch_clip(row):
    name = row["filename"]
    download(BASE + "audio/" + name, DATA / "audio" / name)


if __name__ == "__main__":
    prepare_model()
    download(BASE + "meta/esc50.csv", DATA / "esc50.csv",
             "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246")
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(fetch_clip, records()), 1):
            if i % 20 == 0:
                print(f"Готово записей: {i}", flush=True)
