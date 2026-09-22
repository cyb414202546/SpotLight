from __future__ import annotations

import argparse
import socket
from pathlib import Path

from highlight.convert import load_sdr_rgb
from highlight.curve import (
    MODE_LABELS,
    PRESET_LABELS,
    PRESET_ORDER,
    curve_with_overrides,
)
from highlight.demo import make_demo_sdr
from highlight.engine import convert_sdr_package
from highlight.segmenter import last_run
from highlight.subject import parse_rect, parse_xy


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="highlight",
        description="Convert an SDR image to Ultra HDR JPEG with a fixed highlight gain curve.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    convert = sub.add_parser("convert", help="SDR image → Ultra HDR JPEG")
    convert.add_argument("input", type=Path, help="SDR JPEG or PNG")
    convert.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output .jpg (default: <input>_uhdr_<preset>.jpg)",
    )
    convert.add_argument(
        "--preset",
        default="明亮",
        help="亮度映射：柔和/普通/明亮（或 soft/normal/bright）",
    )
    convert.add_argument(
        "--mode",
        default="highlight",
        help="提亮方式：高光提亮/全局提亮/主体提亮（或 highlight/global/subject）",
    )
    convert.add_argument(
        "--rect",
        default=None,
        help="主体框 x,y,w,h（0–1 归一化，或像素）。主体提亮时与 --seed 二选一",
    )
    convert.add_argument(
        "--seed",
        default=None,
        help="点选位置 x,y（0–1 归一化，或像素）",
    )
    convert.add_argument(
        "--model",
        default=None,
        help="分割模型：mobile / sam2-tiny / sam2-small / sam2-base / sam2-large（默认 SAM 2.1 Base+）",
    )
    convert.add_argument(
        "--max-boost",
        type=float,
        default=None,
        help="Override preset peak linear gain",
    )
    convert.add_argument("--knee", type=float, default=None, help="Override preset knee")
    convert.add_argument("--shoulder", type=float, default=None, help="Override preset shoulder")
    convert.add_argument("--quality", type=int, default=95, help="SDR JPEG quality 1-100")
    convert.add_argument("--gainmap-quality", type=int, default=90)
    convert.add_argument(
        "--gainmap-scale",
        type=int,
        default=2,
        help="Gain map downsample factor (1 = full res)",
    )
    demo = sub.add_parser("demo", help="Generate a sample SDR ramp and convert all presets")
    demo.add_argument("-o", "--output-dir", type=Path, default=Path("out"))
    bench = sub.add_parser("bench-sam", help="CPU 对比 MobileSAM 与 SAM 2.1 Tiny–Large")
    bench.add_argument("-o", "--output-dir", type=Path, default=Path("out/sam_bench"))
    bench.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="要测的模型，默认 mobile sam2-tiny sam2-small sam2-base sam2-large",
    )
    serve = sub.add_parser("serve", help="Open the HighLight web converter on the LAN")
    serve.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve.add_argument("--port", type=int, default=8080)
    return parser


def convert_file(
    src: Path,
    dest: Path,
    *,
    preset: str = "normal",
    mode: str = "highlight",
    max_boost: float | None = None,
    knee: float | None = None,
    shoulder: float | None = None,
    quality: int = 95,
    gainmap_quality: int = 90,
    gainmap_scale: int = 2,
    subject_rect: tuple[float, float, float, float] | None = None,
    subject_seed: tuple[float, float] | None = None,
    subject_model: str | None = None,
) -> None:
    sdr = load_sdr_rgb(str(src))
    key, curve, jpeg, conversion = convert_sdr_package(
        sdr,
        preset,
        mode=mode,
        max_boost=max_boost,
        knee=knee,
        shoulder=shoulder,
        quality=quality,
        gainmap_quality=gainmap_quality,
        gainmap_scale=gainmap_scale,
        subject_rect=subject_rect,
        subject_seed=subject_seed,
        subject_model=subject_model,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(jpeg)
    label = PRESET_LABELS[key]
    print(f"wrote {dest} ({len(jpeg) // 1024} KB)  preset={label}/{key}  mode={MODE_LABELS[curve.mode]}")
    print(
        f"peak={curve.max_boost:.1f}x SDR white "
        f"knee={curve.knee:.2f} shoulder={curve.shoulder:.2f}"
    )
    parts = []
    run = last_run()
    if run.get("label"):
        parts.append(str(run["label"]))
    parts.append(f"整体 {conversion.total_ms / 1000.0:.2f}s")
    if conversion.subject_ms is not None:
        parts.append(f"主体 {conversion.subject_ms / 1000.0:.2f}s")
    parts.append(f"GainMap {conversion.gainmap_ms / 1000.0:.2f}s")
    print("time: " + "  ".join(parts))


def write_all_presets(sdr_path: Path, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for key in PRESET_ORDER:
        dest = output_dir / f"sample_uhdr_{key}.jpg"
        convert_file(
            sdr_path,
            dest,
            preset=key,
            quality=100,
            gainmap_quality=98,
            gainmap_scale=1,
        )
        written[key] = dest
    # Keep the previous demo filename as the normal preset.
    (output_dir / "sample_uhdr.jpg").write_bytes(written["normal"].read_bytes())
    return written


def _lan_ips() -> list[str]:
    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ips.append(sock.getsockname()[0])
    except OSError:
        pass
    hostname = socket.gethostname()
    try:
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET, socket.SOCK_STREAM):
            ip = info[4][0]
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except OSError:
        pass
    return ips


def ensure_demo_images(root: Path) -> None:
    output_dir = root / "out"
    needed = [output_dir / f"sample_uhdr_{key}.jpg" for key in PRESET_ORDER]
    if all(path.exists() for path in needed):
        return
    sdr_path = output_dir / "sample_sdr.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    make_demo_sdr(str(sdr_path))
    write_all_presets(sdr_path, output_dir)


def serve_preview(host: str, port: int) -> int:
    import uvicorn

    from highlight.webapp import app

    print(f"this PC:  http://127.0.0.1:{port}/", flush=True)
    for ip in _lan_ips():
        print(f"phone:    http://{ip}:{port}/", flush=True)
    print(
        "phone must be on the same Wi-Fi; allow the port in Windows Firewall if it fails",
        flush=True,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "convert":
        try:
            key, curve = curve_with_overrides(args.preset, mode=args.mode)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        rect = seed = None
        if args.rect:
            try:
                rect = parse_rect(args.rect)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
        if args.seed:
            try:
                seed = parse_xy(args.seed)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
        if curve.mode == "subject" and rect is None and seed is None:
            raise SystemExit("主体提亮需要 --rect x,y,w,h 或 --seed x,y")
        model = None
        if args.model:
            from highlight.segmenter import resolve_model

            try:
                model = resolve_model(args.model)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
        dest = args.output or args.input.with_name(f"{args.input.stem}_uhdr_{key}.jpg")
        try:
            convert_file(
                args.input,
                dest,
                preset=args.preset,
                mode=args.mode,
                max_boost=args.max_boost,
                knee=args.knee,
                shoulder=args.shoulder,
                quality=args.quality,
                gainmap_quality=args.gainmap_quality,
                gainmap_scale=args.gainmap_scale,
                subject_rect=rect,
                subject_seed=seed,
                subject_model=model,
            )
        except (ValueError, RuntimeError) as exc:
            raise SystemExit(str(exc)) from exc
        return 0
    if args.command == "demo":
        sdr_path = args.output_dir / "sample_sdr.png"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        make_demo_sdr(str(sdr_path))
        write_all_presets(sdr_path, args.output_dir)
        return 0
    if args.command == "bench-sam":
        from highlight.bench_sam import run_bench

        run_bench(args.output_dir, args.models)
        return 0
    if args.command == "serve":
        return serve_preview(args.host, args.port)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())
