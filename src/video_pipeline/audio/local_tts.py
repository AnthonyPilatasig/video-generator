"""Síntesis de voz 100% local y gratuita (Piper TTS con fallback SAPI en Windows)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from video_pipeline.integrations.assets.audio_cc0 import build_audio_normalize_command


@dataclass(frozen=True)
class LocalTTSResult:
    """Resultado de una generación local de locución normalizada a WAV 48kHz."""

    output_path: Path
    backend: str
    voice: str
    chunks_count: int

    def to_dict(self) -> dict[str, str | int]:
        return {
            "output_path": str(self.output_path),
            "backend": self.backend,
            "voice": self.voice,
            "chunks_count": self.chunks_count,
        }


def split_script_paragraphs(text: str, max_chars: int = 1200) -> list[str]:
    """Divide guiones largos en bloques seguros para síntesis local sin saturar memoria."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("El texto de entrada para TTS local está vacío.")

    paragraphs = [p.strip() for p in cleaned.splitlines() if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0

    for para in paragraphs:
        if current and cur_len + len(para) + 1 > max_chars:
            chunks.append(" ".join(current))
            current = [para]
            cur_len = len(para)
        else:
            current.append(para)
            cur_len += len(para) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def _synthesize_with_piper(
    piper_bin: str,
    text: str,
    model_path: Path,
    out_wav: Path,
) -> None:
    cmd = [piper_bin, "--model", str(model_path), "--output_file", str(out_wav)]
    subprocess.run(
        cmd,
        input=text,
        text=True,
        encoding="utf-8",
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _synthesize_with_windows_sapi(text: str, voice_name: str, out_wav: Path) -> None:
    if os.name != "nt":
        raise RuntimeError(
            "Piper TTS no está instalado y el fallback SAPI solo está disponible en Windows."
        )
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "if ($env:VP_SAPI_VOICE) { try { $s.SelectVoice($env:VP_SAPI_VOICE) } catch {} }; "
        "$s.SetOutputToWaveFile($env:VP_SAPI_OUT); "
        "$s.Speak($env:VP_SAPI_TEXT); "
        "$s.Dispose()"
    )
    env = os.environ.copy()
    env["VP_SAPI_VOICE"] = voice_name
    env["VP_SAPI_OUT"] = str(out_wav)
    env["VP_SAPI_TEXT"] = text
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def synthesize_local_tts(
    text: str,
    output_path: Path,
    *,
    piper_model: str | Path | None = None,
    sapi_voice: str = "Microsoft Helena Desktop",
    max_chars_per_chunk: int = 1200,
) -> LocalTTSResult:
    """
    Genera audio WAV PCM 48kHz estéreo de forma 100% local y gratuita.
    Usa Piper TTS si se indica `--model` (y `piper` está en PATH); en Windows usa SAPI como fallback.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError("Se requiere 'ffmpeg' en PATH para normalizar el audio local.")

    chunks = split_script_paragraphs(text, max_chars=max_chars_per_chunk)
    out = output_path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    piper_bin = shutil.which("piper")
    resolved_model: Path | None = Path(piper_model).resolve() if piper_model else None
    use_piper = bool(piper_bin and resolved_model and resolved_model.is_file())
    if piper_model and not use_piper:
        raise FileNotFoundError(
            f"No se pudo usar Piper TTS (piper={piper_bin}, model={resolved_model})."
        )

    with tempfile.TemporaryDirectory(prefix="vp_local_tts_") as tmp_dir:
        tmp = Path(tmp_dir)
        chunk_wavs: list[Path] = []
        for idx, chunk in enumerate(chunks, start=1):
            raw_wav = tmp / f"chunk_{idx:03d}.wav"
            if use_piper and piper_bin and resolved_model:
                _synthesize_with_piper(piper_bin, chunk, resolved_model, raw_wav)
            else:
                _synthesize_with_windows_sapi(chunk, sapi_voice, raw_wav)
            chunk_wavs.append(raw_wav)

        if len(chunk_wavs) == 1:
            merged_raw = chunk_wavs[0]
        else:
            concat_txt = tmp / "concat.txt"
            concat_txt.write_text(
                "\n".join(
                    f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
                    for p in chunk_wavs
                )
                + "\n",
                encoding="utf-8",
            )
            merged_raw = tmp / "merged_raw.wav"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_txt),
                    "-c",
                    "copy",
                    str(merged_raw),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

        norm_cmd = build_audio_normalize_command(merged_raw, out)
        subprocess.run(norm_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    return LocalTTSResult(
        output_path=out,
        backend="piper" if use_piper else "windows_sapi",
        voice=str(resolved_model.name) if (use_piper and resolved_model) else sapi_voice,
        chunks_count=len(chunks),
    )
