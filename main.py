from __future__ import annotations

import uuid
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import librosa
import pretty_midi
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent.parent
UPLOADS, OUTPUTS, STEMS = BASE / "uploads", BASE / "outputs", BASE / "stems"
for folder in (UPLOADS, OUTPUTS, STEMS):
    folder.mkdir(exist_ok=True)

app = FastAPI(title="NoteFinder AI", version="0.2.0")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

ALLOWED = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
MAX_BYTES = 50 * 1024 * 1024
STEM_NAMES = {"vocals": "Вокал", "drums": "Ударные", "bass": "Бас", "other": "Остальные инструменты"}

@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")

@app.get("/api/health")
def health():
    return {
        "ok": True,
        "service": "NoteFinder AI",
        "version": "0.2.0",
        "source_separation": shutil.which("demucs") is not None,
        "note_engine": "librosa-pyin-monophonic-baseline"
    }



# Standard six-string guitar tuning, low to high: E2 A2 D3 G3 B3 E4.
STANDARD_TUNING_MIDI = [40, 45, 50, 55, 59, 64]
STRING_NAMES = ["E", "A", "D", "G", "B", "e"]

def midi_to_guitar_tab(events, max_fret=24):
    """Map every detected MIDI pitch to every playable string/fret position.
    No polyphony is discarded: simultaneous notes remain separate rows/events.
    """
    mapped = []
    for event in events:
        pitch = int(event["midi"])
        positions = []
        for string_index, open_pitch in enumerate(STANDARD_TUNING_MIDI):
            fret = pitch - open_pitch
            if 0 <= fret <= max_fret:
                positions.append({
                    "string": STRING_NAMES[string_index],
                    "string_number": 6 - string_index,
                    "fret": fret
                })
        # Choose a conventional playable position for the primary tab,
        # but retain all possible positions for user choice.
        chosen = min(positions, key=lambda p: (p["fret"], p["string_number"])) if positions else None
        mapped.append({
            **event,
            "tab_positions": positions,
            "preferred_position": chosen,
            "out_of_range": chosen is None
        })
    # Build six-line ASCII tab. Every event is preserved, including overlaps.
    # Events are laid out in time order; simultaneous notes appear at the same column.
    if not mapped:
        return mapped, "e|\\nB|\\nG|\\nD|\\nA|\\nE|"
    step = 3
    width = max(1, int(max(e["time"] for e in mapped) * 8) + 4)
    lines = {name: ["-"] * min(width, 1200) for name in STRING_NAMES}
    for event in mapped:
        pos = event["preferred_position"]
        if not pos:
            continue
        col = min(len(lines[pos["string"]]) - 2, max(0, int(event["time"] * 8)))
        value = str(pos["fret"])
        for j, ch in enumerate(value):
            if col + j < len(lines[pos["string"]]):
                lines[pos["string"]][col + j] = ch
    ascii_tab = "\\n".join(f"{name}|{''.join(lines[name])}|" for name in STRING_NAMES)
    return mapped, ascii_tab

async def save_upload(audio: UploadFile) -> Path:
    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, "Формат не поддерживается. Используйте WAV, MP3, FLAC, OGG или M4A.")
    target = UPLOADS / f"{uuid.uuid4().hex}{suffix}"
    size = 0
    try:
        with target.open("wb") as out:
            while chunk := await audio.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Файл больше 50 МБ.")
                out.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return target

def extract_pitch_events(path: Path):
    y, sr = librosa.load(path, sr=22050, mono=True)
    if len(y) < sr:
        raise ValueError("Аудио слишком короткое: нужно хотя бы 1 секунда.")
    duration = float(len(y) / sr)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    f0, voiced, prob = librosa.pyin(
        y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
        sr=sr, frame_length=2048, hop_length=256
    )
    times = librosa.times_like(f0, sr=sr, hop_length=256)
    raw = []
    for t, hz, is_voiced, confidence in zip(times, f0, voiced, prob):
        if is_voiced and np.isfinite(hz) and confidence >= 0.65:
            midi = int(round(librosa.hz_to_midi(float(hz))))
            raw.append({"time": float(t), "midi": midi, "note": librosa.midi_to_note(midi),
                        "confidence": float(confidence)})
    events = []
    for note in raw:
        if events and events[-1]["midi"] == note["midi"] and note["time"] - events[-1]["time"] <= 0.18:
            events[-1]["duration"] = max(events[-1]["duration"], round(note["time"] - events[-1]["time"] + 0.1, 2))
            events[-1]["confidence"] = max(events[-1]["confidence"], round(note["confidence"], 2))
        else:
            events.append({**note, "time": round(note["time"], 2), "duration": 0.12,
                           "confidence": round(note["confidence"], 2)})
    return duration, float(np.asarray(tempo).reshape(-1)[0]), events

def create_midi(events, tempo, instrument, target):
    program = {
        "vocals": 53, "guitar": 24, "bass": 33, "piano": 0,
        "drums": 0, "other": 48
    }.get(instrument, 0)
    midi = pretty_midi.PrettyMIDI(initial_tempo=max(30, min(240, tempo or 120)))
    track = pretty_midi.Instrument(program=program, is_drum=(instrument == "drums"))
    for event in events:
        start = max(0.0, event["time"])
        end = start + max(0.1, event["duration"])
        track.notes.append(pretty_midi.Note(velocity=85, pitch=event["midi"], start=start, end=end))
    midi.instruments.append(track)
    midi.write(str(target))

@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(...), instrument: str = Form("guitar"), mode: str = Form("full")):
    source = await save_upload(audio)
    job = uuid.uuid4().hex
    try:
        try:
            duration, tempo, events = extract_pitch_events(source)
        except Exception as exc:
            raise HTTPException(422, f"Не удалось проанализировать аудио: {exc}")
        midi_path = OUTPUTS / f"{job}.mid"
        create_midi(events, tempo, instrument, midi_path)
        tab_events, ascii_tab = midi_to_guitar_tab(events)
        return {
            "job_id": job, "status": "completed", "analysis_type": "monophonic_pitch_estimate",
            "instrument_requested": instrument, "mode": mode,
            "duration_seconds": round(duration, 2), "estimated_bpm": round(tempo, 1),
            "detected_note_events": len(events), "notes": events[:600],
            "guitar_tuning": "EADGBE",
            "guitar_tab": ascii_tab,
            "tab_events": tab_events[:600],
            "tab_note_count": sum(1 for e in tab_events if not e["out_of_range"]),
            "out_of_range_note_count": sum(1 for e in tab_events if e["out_of_range"]),
            "midi_url": f"/api/download/{job}.mid",
            "warning": "Базовая оценка ведущей высоты тона. Это не точная полифоническая транскрипция: аккорды и сложные партии могут распознаваться неверно."
        }
    finally:
        source.unlink(missing_ok=True)

@app.post("/api/separate")
async def separate(audio: UploadFile = File(...)):
    """Optional Demucs stem separation. Install demucs separately to enable."""
    if shutil.which("demucs") is None:
        raise HTTPException(503, "Разделение пока не включено на сервере. Администратору нужно установить Demucs и модель разделения.")
    source = await save_upload(audio)
    job = uuid.uuid4().hex
    out_dir = STEMS / job
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            ["demucs", "--two-stems", "vocals", "-o", str(out_dir), str(source)],
            capture_output=True, text=True, timeout=1800
        )
        if proc.returncode != 0:
            raise HTTPException(500, "Ошибка модели разделения аудио. Проверьте формат и повторите попытку.")
        candidates = list(out_dir.rglob("vocals.wav"))
        if not candidates:
            raise HTTPException(500, "Модель не вернула вокальную дорожку.")
        model_folder = candidates[0].parent
        stems = {}
        for key in ("vocals", "no_vocals"):
            p = model_folder / f"{key}.wav"
            if p.exists():
                name = f"{job}_{key}.wav"
                dest = STEMS / name
                shutil.copy2(p, dest)
                stems[key] = {"label": "Вокал" if key == "vocals" else "Инструментальный микс",
                              "url": f"/api/stem/{name}"}
        return {
            "job_id": job, "status": "completed", "model": "Demucs (two-stems)",
            "stems": stems,
            "note": "Эта модель разделяет вокал и общий инструментальный микс. Для отдельных гитары, баса, ударных и клавиш нужна 4-stem модель и отдельная проверка качества."
        }
    finally:
        source.unlink(missing_ok=True)

@app.get("/api/stem/{filename}")
def get_stem(filename: str):
    if "/" in filename or "\\\\" in filename or not filename.endswith(".wav"):
        raise HTTPException(400, "Некорректное имя файла.")
    path = STEMS / filename
    if not path.exists():
        raise HTTPException(404, "Дорожка не найдена.")
    return FileResponse(path, media_type="audio/wav", filename=filename)

@app.get("/api/download/{filename}")
def download(filename: str):
    if "/" in filename or "\\\\" in filename or not filename.endswith(".mid"):
        raise HTTPException(400, "Некорректное имя файла.")
    path = OUTPUTS / filename
    if not path.exists():
        raise HTTPException(404, "MIDI не найден.")
    return FileResponse(path, media_type="audio/midi", filename=filename)
