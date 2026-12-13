"""Argumentos CLI para scaffolding de proyectos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_pipeline.cli.commands.design import add_design_arguments
from video_pipeline.design.facade import parse_set_overrides
from video_pipeline.domain.history import record_history_event
from video_pipeline.domain.paths import infer_workspace_root_from_project
from video_pipeline.domain.runtime import REPO_ROOT, resolve_project_dir
from video_pipeline.pipeline.chapters import render_project_by_chapters
from video_pipeline.pipeline.orchestrator import resolve_pnpm, run_command
from video_pipeline.pipeline.scaffold import AVAILABLE_TEMPLATES, create_project
from video_pipeline.scenes.preflight import run_composition_preflight


def register_scaffold_arguments(parser: argparse.ArgumentParser) -> None:
    """Registra los argumentos de creación/scaffolding de proyectos en el parser indicado."""
    parser.add_argument("name", help="Nombre o slug del nuevo proyecto")
    parser.add_argument(
        "-t",
        "--template",
        default=None,
        choices=list(AVAILABLE_TEMPLATES.keys()),
        help="Plantilla base a utilizar (defecto: del perfil o short_quote_9_16)",
    )
    parser.add_argument(
        "--profile",
        help="Perfil de canal/cliente en profiles/<slug>.json o ruta directa",
    )
    parser.add_argument(
        "--channel",
        help="Subcarpeta de canal o cliente (ej. tech, editorial, clientes/acme)",
    )
    parser.add_argument(
        "--output-dir",
        help="Directorio raíz del workspace de proyectos (o variable VIDEO_PIPELINE_WORKSPACE)",
    )
    parser.add_argument(
        "--dated",
        action="store_true",
        help="Prefijar fecha YYYY-MM-DD_ al nombre del directorio del proyecto",
    )
    add_design_arguments(parser, default_design=None)
    parser.add_argument("--title", help="Título principal para inyectar en el index.html")
    parser.add_argument(
        "--duration", type=float, help="Duración en segundos del video (data-duration)"
    )
    parser.add_argument(
        "-f", "--force", action="store_true", help="Sobrescribir si el directorio ya existe"
    )


def handle_scaffold(args: argparse.Namespace) -> None:
    parsed_overrides = parse_set_overrides(args.overrides)
    create_project(
        args.name,
        args.template,
        args.title,
        args.duration,
        args.force,
        design=args.design,
        style=args.style,
        layout=args.layout,
        motion=args.motion,
        caption_style=args.caption_style,
        overrides=parsed_overrides,
        profile=args.profile,
        channel=args.channel,
        output_dir=args.output_dir,
        dated=args.dated,
    )


def handle_check(args: argparse.Namespace) -> None:
    p_dir = resolve_project_dir(args.project).resolve()
    if not p_dir.is_dir():
        raise FileNotFoundError(f"El directorio del proyecto '{p_dir}' no existe.")

    if not getattr(args, "skip_preflight", False):
        report = run_composition_preflight(p_dir)
        if getattr(args, "preflight_only", False):
            if getattr(args, "global_json", False):
                print(json.dumps(report.to_dict(), ensure_ascii=False, separators=(",", ":")))
            else:
                for issue in report.issues:
                    tag = "ERROR" if issue.level == "error" else "WARN"
                    print(f"[Preflight:{tag}] ({issue.code}) {issue.file}: {issue.message}")
                if report.ok:
                    print(f"[Preflight] OK ({len(report.warnings)} advertencia(s)) -> {p_dir.name}")
            if not report.ok:
                raise RuntimeError(
                    f"Preflight estático falló con {len(report.errors)} error(es) en '{p_dir.name}'."
                )
            return

        if not report.ok:
            summary = "; ".join(f"[{i.code}] {i.message}" for i in report.errors)
            raise RuntimeError(
                f"Preflight estático detectó {len(report.errors)} error(es) antes de HyperFrames: {summary}"
            )

    run_command([resolve_pnpm(), "exec", "hyperframes", "check", str(p_dir)], cwd=REPO_ROOT)


def handle_render(args: argparse.Namespace) -> None:
    p_dir = resolve_project_dir(args.project).resolve()
    if not p_dir.is_dir():
        raise FileNotFoundError(f"El directorio del proyecto '{p_dir}' no existe.")
    out = (
        str(Path(args.output).resolve()) if args.output else str(p_dir / f"video_{p_dir.name}.mp4")
    )
    temp_dir = getattr(args, "temp_dir", None)
    if temp_dir:
        import os

        t_path = Path(temp_dir).resolve()
        t_path.mkdir(parents=True, exist_ok=True)
        os.environ["TEMP"] = str(t_path)
        os.environ["TMP"] = str(t_path)
    run_command(
        [resolve_pnpm(), "exec", "hyperframes", "render", str(p_dir), "-o", out],
        cwd=REPO_ROOT,
    )
    pkg_meta: dict = {}
    pkg_file = p_dir / "package.json"
    if pkg_file.exists():
        try:
            loaded = json.loads(pkg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                pkg_meta = loaded
        except (OSError, json.JSONDecodeError):
            pkg_meta = {}
    raw_proj = pkg_meta.get("videoProject")
    raw_design = pkg_meta.get("videoDesign")
    v_proj = raw_proj if isinstance(raw_proj, dict) else {}
    v_design = raw_design if isinstance(raw_design, dict) else {}
    record_history_event(
        infer_workspace_root_from_project(p_dir, v_proj.get("channel")),
        action="render",
        project_slug=p_dir.name,
        project_dir=p_dir,
        channel=v_proj.get("channel"),
        profile=v_proj.get("profile"),
        title=v_proj.get("title"),
        template=v_proj.get("template"),
        design=v_design.get("design"),
        style=v_design.get("style"),
        layout=v_design.get("layout"),
        motion=v_design.get("motion"),
        output_video=out,
    )


def handle_render_chapters(args: argparse.Namespace) -> None:
    p_dir = resolve_project_dir(args.project).resolve()
    if not p_dir.is_dir():
        raise FileNotFoundError(f"El directorio del proyecto '{p_dir}' no existe.")
    res = render_project_by_chapters(
        p_dir,
        chunk_duration=args.chunk_duration,
        output_path=Path(args.output).resolve() if args.output else None,
        temp_dir=Path(args.temp_dir).resolve() if args.temp_dir else None,
        encoder=args.encoder,
        resume=not args.no_resume,
        force=args.force,
    )
    if getattr(args, "global_json", False):
        print(json.dumps({"ok": True, **res.to_dict()}, ensure_ascii=False, separators=(",", ":")))
    else:
        print(
            f"[Chapters] Video final ({res.total_duration:.1f}s, {res.chapter_count} capítulos, "
            f"renderizados={res.rendered_chapters}, caché={res.cached_chapters}, codec={res.codec}) -> {res.output_path}"
        )


def register(subparsers: argparse._SubParsersAction) -> None:
    p_sc = subparsers.add_parser("scaffold", help="Crear nuevo proyecto desde plantilla")
    register_scaffold_arguments(p_sc)
    p_sc.set_defaults(_handler=handle_scaffold)

    p_chk = subparsers.add_parser(
        "check", help="Auditar proyecto con preflight estático y HyperFrames linter"
    )
    p_chk.add_argument("project", help="Ruta o nombre del proyecto")
    p_chk.add_argument(
        "--preflight-only",
        action="store_true",
        help="Ejecutar únicamente el preflight estático rápido (<0.2s) sin lanzar Chromium",
    )
    p_chk.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Omitir el preflight estático y delegar directamente a hyperframes check",
    )
    p_chk.set_defaults(_handler=handle_check)

    p_rnd = subparsers.add_parser("render", help="Renderizar proyecto a MP4")
    p_rnd.add_argument("project", help="Ruta o nombre del proyecto")
    p_rnd.add_argument("-o", "--output", help="Ruta del video MP4 de salida")
    p_rnd.add_argument(
        "--temp-dir",
        help="Directorio temporal para caché de fotogramas (ej. en E:\\ para evitar llenar C:)",
    )
    p_rnd.set_defaults(_handler=handle_render)

    p_ch = subparsers.add_parser(
        "render-chapters",
        help="Renderizar videos largos (hasta 20+ min) por capítulos con caché reanudable y NVENC",
    )
    p_ch.add_argument("project", help="Ruta o nombre del proyecto")
    p_ch.add_argument("-o", "--output", help="Ruta del video MP4 maestro de salida")
    p_ch.add_argument(
        "--chunk-duration",
        type=float,
        default=120.0,
        help="Duración máxima objetivo por capítulo en segundos (defecto: 120s)",
    )
    p_ch.add_argument(
        "--temp-dir",
        help="Directorio temporal para frames por capítulo (defecto: <proyecto>/.tmp_render)",
    )
    p_ch.add_argument(
        "--encoder",
        default="auto",
        choices=["auto", "h264_nvenc", "hevc_nvenc", "libx264"],
        help="Codificador para concatenación si requiere re-encode (defecto: auto/NVENC)",
    )
    p_ch.add_argument(
        "--no-resume",
        action="store_true",
        help="No reutilizar capítulos ya renderizados en _chapters/",
    )
    p_ch.add_argument(
        "-f", "--force", action="store_true", help="Forzar re-render de todos los capítulos"
    )
    p_ch.set_defaults(_handler=handle_render_chapters)
