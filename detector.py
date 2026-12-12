"""Поиск наиболее выраженного звука бензопилы в WAV."""
import csv
from math import gcd

import numpy as np
import onnxruntime as ort
from scipy.io import wavfile
from scipy.signal import resample_poly

from prepare import MODEL, ROOT

STEP = 0.48
WINDOW = 0.96


def read_audio(path):
    """Переводим PCM в диапазон [-1, 1], сохраняя исходную громкость."""
    rate, raw = wavfile.read(path)
    if not raw.size or rate <= 0:
        raise ValueError("Пустая запись или неверная частота")
    signal = raw.astype(np.float32)
    if raw.dtype == np.uint8:
        signal = (signal - 128) / 128
    elif raw.dtype.kind == "i":
        signal /= float(-int(np.iinfo(raw.dtype).min))
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if not np.isfinite(signal).all():
        raise ValueError("Есть некорректные отсчёты")
    if rate != 16000:
        divisor = gcd(rate, 16000)
        signal = resample_poly(signal, 16000 // divisor, rate // divisor)
    return np.clip(signal, -1, 1).astype(np.float32)


class Detector:
    def __init__(self):
        with (ROOT / "yamnet_class_map.csv").open(encoding="utf-8") as file:
            self.names = [row["display_name"] for row in csv.DictReader(file)]
        self.target = self.names.index("Chainsaw")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(MODEL), options,
                                            providers=["CPUExecutionProvider"])

    def analyze(self, path):
        wave = read_audio(path)
        # Для короткой записи дополняем последний участок тишиной.
        padded = np.pad(wave, (0, max(0, 15600 - len(wave))))
        scores, = self.session.run(["output_0"], {"waveform": padded})
        # Короткий шум может потеряться при усреднении по всей записи.
        values = scores[:, self.target]
        peak = int(values.argmax())
        duration = len(wave) / 16000
        return dict(filename=path.name, seconds=round(duration, 3),
                    score=float(values[peak]), start=round(peak * STEP, 2),
                    end=round(min(duration, peak * STEP + WINDOW), 3),
                    top=self.names[scores[peak].argmax()])
