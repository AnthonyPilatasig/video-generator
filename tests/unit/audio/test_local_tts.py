"""Pruebas unitarias para el sintetizador de voz local (`audio.local_tts`)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from video_pipeline.audio.local_tts import split_script_paragraphs, synthesize_local_tts


def test_split_script_paragraphs_groups_long_text() -> None:
    text = "Párrafo uno corto.\n\nPárrafo dos corto.\n\n" + ("A" * 50)
    chunks = split_script_paragraphs(text, max_chars=45)
    assert len(chunks) == 2
    assert "Párrafo uno corto." in chunks[0]
    assert "A" * 50 in chunks[1]


def test_split_script_paragraphs_rejects_empty() -> None:
    with pytest.raises(ValueError, match="vacío"):
        split_script_paragraphs("   \n  ")


def test_synthesize_local_tts_uses_piper_when_available(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_file = tmp_path / "es_ES-davefx-medium.onnx"
    model_file.write_bytes(b"onnx")
    out_wav = tmp_path / "voz.wav"

    def _which(name: str) -> str | None:
        if name == "ffmpeg":
            return "/usr/bin/ffmpeg"
        if name == "piper":
            return "/usr/bin/piper"
        return None

    monkeypatch.setattr("shutil.which", _which)
    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        # Simular creación de archivo de salida en piper o ffmpeg
        target = Path(cmd[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"RIFFdemo")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    res = synthesize_local_tts("Hola mundo desde Piper.", out_wav, piper_model=model_file)
    assert res.backend == "piper"
    assert res.chunks_count == 1
    assert out_wav.is_file()
    assert any("piper" in str(c[0]) for c in calls)
