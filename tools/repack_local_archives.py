import argparse
import os
import pathlib
import sys
import tarfile

ASSETS_ROOT = pathlib.Path(r"C:\overturbo\assets\actions_stylized")
DEFAULT_OUT = pathlib.Path(r"C:\overturbo\_repack_out")
KEY_FRAMES = {"header": 35, "volley_l": 32, "volley_r": 32, "gk_idle_ball": 20}
EXPECTED_CAMS = 8
SKIP_NAMES = {"Thumbs.db", ".DS_Store", "__pycache__"}
SKIP_CLUBS = {"preview"}


def list_players(kit_dir: pathlib.Path) -> list[pathlib.Path]:
    if not kit_dir.is_dir():
        return []
    with os.scandir(kit_dir) as it:
        names = [
            e.name for e in it
            if e.is_dir(follow_symlinks=False)
            and not e.name.startswith(".")
            and e.name not in SKIP_NAMES
        ]
    return [kit_dir / n for n in sorted(names)]


def list_actions(player_dir: pathlib.Path) -> set[str]:
    with os.scandir(player_dir) as it:
        return {
            e.name for e in it
            if e.is_dir(follow_symlinks=False)
            and not e.name.startswith(".")
            and e.name not in SKIP_NAMES
        }


def check_key_action(action_dir: pathlib.Path, expected_f: int) -> str | None:
    with os.scandir(action_dir) as it:
        cams = sorted(
            e.path for e in it
            if e.is_dir(follow_symlinks=False) and e.name.startswith("CAM_")
        )
    if len(cams) != EXPECTED_CAMS:
        return f"{len(cams)} CAM-Ordner (erwartet {EXPECTED_CAMS})"
    for cam_path in cams:
        with os.scandir(cam_path) as it:
            n = sum(
                1 for e in it
                if e.is_file(follow_symlinks=False) and e.name.lower().endswith(".webp")
            )
        if n != expected_f:
            return f"{os.path.basename(cam_path)}={n}f (erwartet {expected_f}f)"
    return None


def scan_kit_stats(kit_dir: pathlib.Path) -> tuple[int, int]:
    count = 0
    total_bytes = 0
    stack = [str(kit_dir)]
    while stack:
        cur = stack.pop()
        subdirs = []
        with os.scandir(cur) as it:
            for e in it:
                name = e.name
                if name.startswith(".") or name in SKIP_NAMES or name.endswith(".tmp"):
                    continue
                if e.is_dir(follow_symlinks=False):
                    subdirs.append(e.path)
                elif e.is_file(follow_symlinks=False):
                    count += 1
                    total_bytes += e.stat(follow_symlinks=False).st_size
        stack.extend(subdirs)
    return count, total_bytes


def add_kit_to_tar(tf: tarfile.TarFile, kit_dir: pathlib.Path, club: str, kit: str) -> tuple[int, int]:
    count = 0
    total_bytes = 0
    stack = [(str(kit_dir), "")]
    while stack:
        cur, rel_prefix = stack.pop()
        raw = []
        with os.scandir(cur) as it:
            for e in it:
                name = e.name
                if name.startswith(".") or name in SKIP_NAMES or name.endswith(".tmp"):
                    continue
                is_dir = e.is_dir(follow_symlinks=False)
                is_file = (not is_dir) and e.is_file(follow_symlinks=False)
                if is_dir or is_file:
                    st = e.stat(follow_symlinks=False) if is_file else None
                    raw.append((name, e.path, is_dir, st))
        raw.sort(key=lambda x: x[0])
        dirs = []
        for name, full_path, is_dir, st in raw:
            if is_dir:
                dirs.append((full_path, f"{rel_prefix}{name}/"))
            else:
                ti = tarfile.TarInfo(name=f"{club}/{kit}/{rel_prefix}{name}")
                ti.size = st.st_size
                ti.mtime = int(st.st_mtime)
                ti.mode = 0o644
                with open(full_path, "rb") as src:
                    tf.addfile(ti, src)
                count += 1
                total_bytes += st.st_size
        stack.extend(reversed(dirs))
    return count, total_bytes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--ref-club", default="bayer_leverkusen")
    ap.add_argument("--kits", default="home,away,gk_home")
    ap.add_argument("--clubs", default="")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    kits = [k.strip() for k in args.kits.split(",") if k.strip()]
    club_filter = {c.strip() for c in args.clubs.split(",") if c.strip()}
    excludes = {e.strip() for e in args.exclude.split(",") if e.strip()}

    ref_reg: dict[str, set[str]] = {}
    ref_ghost: dict[str, set[str] | None] = {}
    for k in kits:
        ref_players = list_players(ASSETS_ROOT / args.ref_club / k)
        if not ref_players:
            print(f"[ERROR] Referenz fehlt: {args.ref_club}/{k}", file=sys.stderr, flush=True)
            return 2
        reg = [p for p in ref_players if p.name != "ghost_player"]
        ghosts = [p for p in ref_players if p.name == "ghost_player"]
        ref_reg[k] = set().union(*(list_actions(p) for p in reg)) if reg else set()
        ref_ghost[k] = list_actions(ghosts[0]) if ghosts else None
        extra = f" + ghost_player ({len(ref_ghost[k])} Actions)" if ref_ghost[k] is not None else ""
        print(f"[REF] {args.ref_club}/{k}: {len(reg)} Spieler ({len(ref_reg[k])} Actions){extra}", flush=True)

    clubs = sorted(
        d.name for d in ASSETS_ROOT.iterdir()
        if d.is_dir()
        and not d.name.startswith(".")
        and d.name not in SKIP_CLUBS
        and (not club_filter or d.name in club_filter)
    )

    print(f"\n=== SCAN ({'APPLY' if args.apply else 'DRY-RUN'}) | Ziel={out_dir} ===", flush=True)
    plan, skipped, errors, warnings = [], [], [], []
    for club in clubs:
        for kit in kits:
            key = f"{club}/{kit}"
            if key in excludes:
                skipped.append((key, "exclude"))
                print(f"  [SKIP] {key}: exclude", flush=True)
                continue
            dst = out_dir / f"{club}__{kit}.tar"
            if args.skip_existing and dst.exists():
                skipped.append((key, "existiert bereits"))
                print(f"  [SKIP] {key}: existiert bereits", flush=True)
                continue
            kit_dir = ASSETS_ROOT / club / kit
            players = list_players(kit_dir)
            if not players:
                skipped.append((key, "leer/fehlt"))
                print(f"  [SKIP] {key}: leer/fehlt", flush=True)
                continue
            if club == "koeln" and any(p.name == "mala" for p in players):
                msg = "alter Ordner 'mala' vorhanden"
                errors.append((key, msg))
                print(f"  [ERR]  {key}: {msg}", flush=True)
                continue
            meta = kit_dir / "cache_metadata.json"
            if club == "koeln" and meta.is_file() and '"mala"' in meta.read_text(encoding="utf-8", errors="ignore"):
                w = f"{key}: '\"mala\"' noch in cache_metadata.json"
                warnings.append(w)
                print(f"  [WARN] {w}", flush=True)

            missing_examples: dict[str, str] = {}
            key_bad: list[str] = []
            for p in players:
                acts = list_actions(p)
                expected = (
                    ref_ghost[kit]
                    if (p.name == "ghost_player" and ref_ghost[kit] is not None)
                    else ref_reg[kit]
                )
                for a in expected - acts:
                    missing_examples.setdefault(a, p.name)
                for act_name, exp_f in KEY_FRAMES.items():
                    if act_name in acts:
                        err = check_key_action(p / act_name, exp_f)
                        if err:
                            key_bad.append(f"{p.name}/{act_name}: {err}")

            missing_all = set(missing_examples.keys())
            if len(missing_all) >= 3:
                msg = f"SKIP-PARTIAL (fehlen {len(missing_all)}: {sorted(missing_all)[:5]})"
                skipped.append((key, msg))
                print(f"  [SKIP] {key}: {msg}", flush=True)
                continue
            if missing_all:
                sample = [f"{a} ({missing_examples[a]})" for a in sorted(missing_all)[:5]]
                msg = f"fehlen einzelne Actions: {sample}"
                errors.append((key, msg))
                print(f"  [ERR]  {key}: {msg}", flush=True)
                continue
            if key_bad:
                msg = f"Frame-Check: {key_bad[:3]}"
                errors.append((key, msg))
                print(f"  [ERR]  {key}: {msg}", flush=True)
                continue

            n_files, total_bytes = scan_kit_stats(kit_dir)
            est_mb = total_bytes / (1024 * 1024)
            plan.append((club, kit, kit_dir, dst, n_files, est_mb, len(players)))
            print(f"  [OK]   {key:<38} {len(players):>2} Sp. | {n_files:>7} Dateien | {est_mb:>7.1f} MiB", flush=True)

    total_gib = sum(x[5] for x in plan) / 1024
    print(
        f"\nZu packen: {len(plan)} Archive (~{total_gib:.1f} GiB) | "
        f"Uebersprungen: {len(skipped)} | Fehler: {len(errors)} | Warnungen: {len(warnings)}",
        flush=True,
    )

    if not args.apply:
        print("Dry-Run beendet. Keine Archive geschrieben.", flush=True)
        return 1 if errors else 0
    if errors:
        print("ABBRUCH wegen Fehlern oben.", file=sys.stderr, flush=True)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, (club, kit, kit_dir, dst, n_files, est_mb, n_players) in enumerate(plan, 1):
        tmp = dst.with_suffix(".tar.tmp")
        if tmp.exists():
            tmp.unlink()
        print(f"[{idx}/{len(plan)}] Packe {dst.name} ({n_players} Sp., {n_files} Dateien, ~{est_mb:.1f} MiB) ...", flush=True)
        with tarfile.open(tmp, "w", format=tarfile.GNU_FORMAT) as tf:
            written, _ = add_kit_to_tar(tf, kit_dir, club, kit)
        tmp.replace(dst)
        size_mb = dst.stat().st_size / (1024 * 1024)
        print(f"   [OK] {dst.name} ({size_mb:.1f} MiB, {written} Dateien)", flush=True)

    print(f"\nFERTIG: {len(plan)} Archive erstellt in {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())