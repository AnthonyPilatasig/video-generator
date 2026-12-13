"""Renderizado por capítulos para videos largos (hasta 20+ min) con caché y NVENC."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from video_pipeline.domain.runtime import REPO_ROOT
from video_pipeline.pipeline.scaffold import AVAILABLE_TEMPLATES, create_project
from video_pipeline.scenes import (
    attach_audio_track_to_html,
    extract_sfx_events,
    inject_storyboard_into_html,
    load_storyboard,
)


@dataclass(frozen=True)
class ChapterPlanItem:
    """Bloque temporal independiente derivado de un storyboard largo."""

    index: int
    slug: str
    start: float
    end: float
    scenes: list[dict[str, Any]]

    @property
    def duration(self) -> float:
        return max(0.1, round(self.end - self.start, 3))


@dataclass(frozen=True)
class ChapterRenderResult:
    """Resultado consolidado del renderizado por capítulos."""

    output_path: Path
    total_duration: float
    chapter_count: int
    rendered_chapters: int
    cached_chapters: int
    codec: str
    temp_dir: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "total_duration": round(self.total_duration, 3),
            "chapter_count": self.chapter_count,
            "rendered_chapters": self.rendered_chapters,
            "cached_chapters": self.cached_chapters,
            "codec": self.codec,
            "temp_dir": str(self.temp_dir),
        }


def detect_preferred_video_encoder(preferred: str = "auto") -> str:
    """Selecciona el codificador H.264/HEVC óptimo (NVENC GPU si está disponible)."""
    clean = (preferred or "auto").strip().lower()
    if clean in {"h264_nvenc", "hevc_nvenc", "libx264"}:
        return clean
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return "libx264"
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode == 0:
        out = proc.stdout or ""
        if "h264_nvenc" in out:
            return "h264_nvenc"
    return "libx264"


def split_storyboard_into_chapters(
    raw_spec: dict[str, Any],
    *,
    chunk_duration: float = 120.0,
) -> list[ChapterPlanItem]:
    """Divide un storyboard largo en capítulos continuos desplazando start/end a 0..dur."""
    if chunk_duration <= 5.0:
        raise ValueError(f"chunk_duration debe ser > 5.0s (recibido {chunk_duration}).")

    raw_scenes = list(raw_spec.get("scenes") or [])
    if not raw_scenes:
        total_dur = float(raw_spec.get("duration") or 0.0)
        if total_dur <= 0:
            raise ValueError("El storyboard no contiene escenas ni duración válida.")
        return [
            ChapterPlanItem(index=1, slug="cap_01", start=0.0, end=total_dur, scenes=[]),
        ]

    ordered = sorted(
        raw_scenes, key=lambda s: (float(s.get("start", 0.0)), float(s.get("end", 0.0)))
    )
    chapters: list[ChapterPlanItem] = []
    cur_scenes: list[dict[str, Any]] = []
    cur_start = float(ordered[0].get("start", 0.0))
    cur_end = cur_start

    for sc in ordered:
        s0 = float(sc.get("start", 0.0))
        s1 = float(sc.get("end", s0 + 0.1))
        if cur_scenes and (s1 - cur_start) > chunk_duration:
            chapters.append(_build_chapter_item(len(chapters) + 1, cur_start, cur_end, cur_scenes))
            cur_scenes = []
            cur_start = s0
            cur_end = s1
        cur_scenes.append(sc)
        cur_end = max(cur_end, s1)

    if cur_scenes:
        total_spec_dur = float(raw_spec.get("duration") or cur_end)
        final_end = max(cur_end, total_spec_dur) if total_spec_dur > cur_end else cur_end
        chapters.append(_build_chapter_item(len(chapters) + 1, cur_start, final_end, cur_scenes))

    return chapters


def _build_chapter_item(
    index: int,
    start: float,
    end: float,
    scenes: list[dict[str, Any]],
) -> ChapterPlanItem:
    shifted: list[dict[str, Any]] = []
    for sc in scenes:
        copy_sc = dict(sc)
        copy_sc["start"] = round(max(0.0, float(sc.get("start", 0.0)) - start), 3)
        copy_sc["end"] = round(max(copy_sc["start"] + 0.1, float(sc.get("end", 0.1)) - start), 3)
        shifted.append(copy_sc)
    return ChapterPlanItem(
        index=index,
        slug=f"cap_{index:02d}",
        start=round(start, 3),
        end=round(max(start + 0.1, end), 3),
        scenes=shifted,
    )


def _slice_audio_segment(
    ffmpeg_bin: str,
    src_audio: Path,
    dest_audio: Path,
    *,
    start: float,
    duration: float,
) -> None:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(src_audio),
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(dest_audio),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _concat_chapter_videos(
    ffmpeg_bin: str,
    chapter_videos: list[Path],
    output_path: Path,
    *,
    codec: str,
) -> None:
    if len(chapter_videos) == 1:
        shutil.copy2(chapter_videos[0], output_path)
        return

    list_file = output_path.parent / "_chapters_concat.txt"
    lines = []
    for vid in chapter_videos:
        safe = str(vid.resolve()).replace("'", "'\\''")
        lines.append(f"file '{safe}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        # Intento 1: concat demuxer sin re-encode (instantáneo y sin pérdida)
        cmd_copy = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        proc = subprocess.run(cmd_copy, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
            return

        # Fallback: re-encode limpio usando NVENC si está disponible o libx264
        vcodec_args = (
            ["-c:v", codec, "-preset", "p4", "-cq", "21"]
            if codec in {"h264_nvenc", "hevc_nvenc"}
            else ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
        )
        cmd_enc = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            *vcodec_args,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        subprocess.run(cmd_enc, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        list_file.unlink(missing_ok=True)


def render_project_by_chapters(
    project_dir: Path,
    *,
    chunk_duration: float = 120.0,
    output_path: Path | None = None,
    temp_dir: Path | None = None,
    encoder: str = "auto",
    resume: bool = True,
    force: bool = False,
) -> ChapterRenderResult:
    """
    Renderiza un proyecto largo dividiendo storyboard.json en capítulos cortos,
    aislando la caché temporal fuera de C: y concatenando el resultado final.
    """
    proj = project_dir.resolve()
    spec_path = proj / "storyboard.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Se requiere '{spec_path}' para renderizar por capítulos.")

    ffmpeg_bin = shutil.which("ffmpeg")
    pnpm_bin = shutil.which("pnpm")
    if not ffmpeg_bin:
        raise FileNotFoundError("No se encontró 'ffmpeg' en PATH.")
    if not pnpm_bin:
        raise FileNotFoundError("No se encontró 'pnpm' en PATH.")

    raw_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    chapters = split_storyboard_into_chapters(raw_spec, chunk_duration=chunk_duration)

    pkg_file = proj / "package.json"
    pkg_meta = json.loads(pkg_file.read_text(encoding="utf-8")) if pkg_file.is_file() else {}
    v_proj = pkg_meta.get("videoProject") if isinstance(pkg_meta.get("videoProject"), dict) else {}
    v_design = pkg_meta.get("videoDesign") if isinstance(pkg_meta.get("videoDesign"), dict) else {}

    aspect_ratio = str(raw_spec.get("aspect_ratio", "9:16")).strip()
    default_tpl = "explainer_scenes_16_9" if aspect_ratio == "16:9" else "explainer_scenes_9_16"
    template = str(v_proj.get("template") or default_tpl)
    if template not in AVAILABLE_TEMPLATES:
        template = default_tpl

    design = v_design.get("design")
    style = v_design.get("style")
    layout = v_design.get("layout")
    motion = v_design.get("motion")
    caption_style = v_design.get("caption_style")

    chapters_root = proj / "_chapters"
    chapters_root.mkdir(parents=True, exist_ok=True)
    effective_temp = (temp_dir or (proj / ".tmp_render")).resolve()
    effective_temp.mkdir(parents=True, exist_ok=True)

    # Buscar pista de audio maestra del proyecto si existe
    master_audio: Path | None = None
    for cand_name in ("audio_mix.wav", "cut.wav", "voz.wav"):
        cand = proj / cand_name
        if cand.is_file():
            master_audio = cand
            break

    resolved_codec = detect_preferred_video_encoder(encoder)
    rendered_count = 0
    cached_count = 0
    chapter_outputs: list[Path] = []

    render_env = os.environ.copy()
    render_env["TEMP"] = str(effective_temp)
    render_env["TMP"] = str(effective_temp)

    for ch in chapters:
        ch_dir = chapters_root / ch.slug
        ch_mp4 = chapters_root / f"{ch.slug}.mp4"
        chapter_outputs.append(ch_mp4)

        if resume and not force and ch_mp4.is_file() and ch_mp4.stat().st_size > 0:
            print(f"[Chapters] En caché: {ch_mp4.name} ({ch.duration:.1f}s)")
            cached_count += 1
            continue

        create_project(
            name=ch.slug,
            template=template,
            title=str(raw_spec.get("title", proj.name)),
            duration=ch.duration,
            force=True,
            design=design,
            style=style,
            layout=layout,
            motion=motion,
            caption_style=caption_style,
            output_dir=chapters_root,
            record_history=False,
        )

        # Copiar assets del proyecto padre si existen (omitiendo vendor/, ya sincronizado por scaffold)
        src_assets = proj / "assets"
        if src_assets.is_dir():
            shutil.copytree(
                src_assets,
                ch_dir / "assets",
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("vendor"),
            )

        ch_spec = dict(raw_spec)
        ch_spec["duration"] = ch.duration
        ch_spec["scenes"] = ch.scenes
        ch_spec_path = ch_dir / "storyboard.json"
        ch_spec_path.write_text(json.dumps(ch_spec, indent=2, ensure_ascii=False), encoding="utf-8")

        sb = load_storyboard(ch_spec_path)
        ch_html = ch_dir / "index.html"
        inject_storyboard_into_html(ch_html, sb)

        if master_audio is not None:
            ch_wav = ch_dir / "audio_mix.wav"
            _slice_audio_segment(
                ffmpeg_bin, master_audio, ch_wav, start=ch.start, duration=ch.duration
            )
            attach_audio_track_to_html(ch_html, ch_wav.name, ch.duration)
        else:
            events = extract_sfx_events(sb, include_sub_events=True)
            if events:
                from video_pipeline.audio.mix import mix_storyboard_audio

                mixed = mix_storyboard_audio(
                    project_dir=ch_dir,
                    events=events,
                    total_duration=ch.duration,
                    music_path=sb.music,
                    ambient_bed=sb.ambient_bed,
                    voice_polish=sb.voice_polish,
                )
                attach_audio_track_to_html(ch_html, mixed.name, ch.duration)

        print(
            f"[Chapters] Renderizando {ch.slug} ({ch.start:.1f}s -> {ch.end:.1f}s, {ch.duration:.1f}s)..."
        )
        subprocess.run(
            [pnpm_bin, "exec", "hyperframes", "render", str(ch_dir), "-o", str(ch_mp4)],
            cwd=str(REPO_ROOT),
            env=render_env,
            check=True,
        )
        rendered_count += 1

        # Limpiar frames temporales tras cada capítulo para mantener bajo el uso de disco
        for item in effective_temp.iterdir():
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)

    final_out = (output_path or (proj / f"video_{proj.name}.mp4")).resolve()
    final_out.parent.mkdir(parents=True, exist_ok=True)
    _concat_chapter_videos(ffmpeg_bin, chapter_outputs, final_out, codec=resolved_codec)

    total_dur = float(raw_spec.get("duration") or sum(c.duration for c in chapters))
    return ChapterRenderResult(
        output_path=final_out,
        total_duration=total_dur,
        chapter_count=len(chapters),
        rendered_chapters=rendered_count,
        cached_chapters=cached_count,
        codec=resolved_codec,
        temp_dir=effective_temp,
    )
