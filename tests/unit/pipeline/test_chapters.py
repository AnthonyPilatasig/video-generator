"""Pruebas unitarias para el renderizador por capítulos (`pipeline.chapters`)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from video_pipeline.pipeline.chapters import (
    detect_preferred_video_encoder,
    split_storyboard_into_chapters,
)


def test_split_storyboard_into_chapters_shifts_timings() -> None:
    spec = {
        "title": "Documental Largo",
        "duration": 250.0,
        "scenes": [
            {"id": "s1", "start": 0.0, "end": 60.0, "component": "quote_focus"},
            {"id": "s2", "start": 60.0, "end": 120.0, "component": "timeline_steps"},
            {"id": "s3", "start": 120.0, "end": 185.0, "component": "bar_chart"},
            {"id": "s4", "start": 185.0, "end": 250.0, "component": "stat_callout"},
        ],
    }
    chapters = split_storyboard_into_chapters(spec, chunk_duration=120.0)
    assert len(chapters) == 3
    assert chapters[0].slug == "cap_01"
    assert chapters[0].start == 0.0
    assert chapters[0].end == 120.0
    assert chapters[0].scenes[1]["start"] == 60.0

    assert chapters[1].slug == "cap_02"
    assert chapters[1].start == 120.0
    assert chapters[1].end == 185.0
    assert chapters[1].scenes[0]["start"] == 0.0
    assert chapters[1].scenes[0]["end"] == 65.0

    assert chapters[2].slug == "cap_03"
    assert chapters[2].start == 185.0
    assert chapters[2].end == 250.0
    assert chapters[2].scenes[0]["start"] == 0.0
    assert chapters[2].scenes[0]["end"] == 65.0


def test_split_storyboard_rejects_tiny_chunk_duration() -> None:
    with pytest.raises(ValueError, match="chunk_duration"):
        split_storyboard_into_chapters({"duration": 60.0, "scenes": []}, chunk_duration=2.0)


def test_detect_preferred_video_encoder_selects_nvenc_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout=" V....D h264_nvenc NVIDIA NVENC\n", stderr=""
        ),
    )
    assert detect_preferred_video_encoder("auto") == "h264_nvenc"
    assert detect_preferred_video_encoder("libx264") == "libx264"


def test_render_chapters_cli_dispatches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sys

    from video_pipeline.cli import app
    from video_pipeline.cli.commands import project as proj_cmd
    from video_pipeline.pipeline.chapters import ChapterRenderResult

    proj = tmp_path / "docu"
    proj.mkdir()
    captured: list[tuple[Path, float, str]] = []

    def _fake_render(project_dir: Path, **kwargs) -> ChapterRenderResult:
        captured.append((project_dir, kwargs["chunk_duration"], kwargs["encoder"]))
        return ChapterRenderResult(
            output_path=project_dir / "video_docu.mp4",
            total_duration=600.0,
            chapter_count=5,
            rendered_chapters=5,
            cached_chapters=0,
            codec=kwargs["encoder"],
            temp_dir=project_dir / ".tmp_render",
        )

    monkeypatch.setattr(app, "ensure_local_venv", lambda: None)
    monkeypatch.setattr(proj_cmd, "render_project_by_chapters", _fake_render)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "video-pipeline",
            "render-chapters",
            str(proj),
            "--chunk-duration",
            "90",
            "--encoder",
            "h264_nvenc",
        ],
    )
    app.main()
    assert captured == [(proj.resolve(), 90.0, "h264_nvenc")]
