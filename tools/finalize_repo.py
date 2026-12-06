#!/usr/bin/env python3
"""Drop the two Colab notebooks into place and verify the repo is complete.

Stages 1 and 2 live in Colab notebooks that are not checked in (see README). Download
each with File > Download > Download .ipynb, then run:

    python tools/finalize_repo.py ~/Downloads

It finds them by name, strips outputs and Colab cell ids so they match the notebooks
already here, writes them into notebooks/, and then audits the whole repo. Exits
non-zero while anything is still missing, so you know when it is ready to push.

Normalise a single file instead:

    python tools/finalize_repo.py --one ~/Downloads/foo.ipynb notebooks/foo.ipynb
"""
import argparse, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# substring to match in the downloaded filename -> where it belongs
WANTED = {
    "dfm_hybrid_antibody_lead_optimization": (
        "generation/notebooks/00_data_build_and_training.ipynb",
        "stage 1 + 2: the run that produced evodiff_hybrid_v2_final.pt"),
    "10_train_hybrid_dfm": (
        "generation/notebooks/10_train_backbone.ipynb",
        "stage 2: clean re-implementation of the same recipe"),
}

REQUIRED = [
    "README.md", "requirements.txt", "LICENSE",
    "src/exp_samplers.py",
    "src/abdev/backbone/hybrid_dfm.py",
    # generation half (stages 1-3)
    "generation/README.md",
    "generation/notebooks/70_exp1_generation.ipynb",
    "generation/notebooks/71_exp2_validation.ipynb",
    # oracle half (stage 4)
    "oracle/README.md",
    "oracle/requirements.txt",
    "oracle/data/oas_bulk_download.sh",
    "oracle/scripts/build_oas_subset.py",
    "oracle/scripts/embed_sequences.py",
    "oracle/scripts/pseudolabel_oas.py",
    "oracle/scripts/run_hic_experiment.py",
    "oracle/notebooks/01_ssh2_gdpa1_contamination.ipynb",
    "oracle/notebooks/02_hic_oracle_experiment.ipynb",
    "oracle/notebooks/lora_hic_oracle.ipynb",
]

OPTIONAL = [
    ("metadata/evodiff_hybrid_v2_split.json", "training split - reproducibility of the partition"),
    ("metadata/metrics.csv", "training loss curve"),
]


def normalise(src: pathlib.Path, dst: pathlib.Path, keep_outputs=False) -> bool:
    try:
        nb = json.loads(src.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"  ERROR  {src.name}: not valid notebook JSON ({e})")
        print("         Use File > Download > Download .ipynb in Colab. Copying text out")
        print("         of a viewer escapes backslashes and underscores and corrupts code.")
        return False
    if nb.get("nbformat") != 4:
        print(f"  ERROR  {src.name}: expected nbformat 4, found {nb.get('nbformat')!r}")
        return False

    for c in nb.get("cells", []):
        c["metadata"] = {}
        if c.get("cell_type") == "code" and not keep_outputs:
            c["outputs"] = []
            c["execution_count"] = None

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"  ok     {src.name} -> {dst.relative_to(ROOT)} "
          f"({len(nb['cells'])} cells, {dst.stat().st_size // 1024} KB)")
    return True


def audit() -> bool:
    print("\nrepo audit")
    ok = True
    for rel in REQUIRED:
        p = ROOT / rel
        mark = "ok    " if p.exists() else "MISSING"
        if not p.exists():
            ok = False
        print(f"  {mark} {rel}")
    for key, (rel, why) in WANTED.items():
        p = ROOT / rel
        if p.exists():
            print(f"  ok     {rel}")
        else:
            ok = False
            print(f"  MISSING {rel}  <- {why}")

    for rel, why in OPTIONAL:
        if not (ROOT / rel).exists():
            print(f"  --     {rel} absent (optional: {why})")

    for p in sorted(ROOT.glob("*/notebooks/*.ipynb")):
        try:
            nb = json.loads(p.read_text(encoding="utf-8"))
            assert nb.get("nbformat") == 4
            left = sum(len(c.get("outputs", [])) for c in nb["cells"])
            if left:
                print(f"  note   {p.name} still carries {left} output(s)")
        except Exception as e:
            ok = False
            print(f"  BROKEN {p.name}: {e}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("downloads", nargs="?", type=pathlib.Path,
                    default=pathlib.Path.home() / "Downloads")
    ap.add_argument("--one", nargs=2, metavar=("SRC", "DST"))
    ap.add_argument("--keep-outputs", action="store_true")
    a = ap.parse_args()

    if a.one:
        src, dst = pathlib.Path(a.one[0]), pathlib.Path(a.one[1])
        return 0 if normalise(src, dst, a.keep_outputs) else 1

    if not a.downloads.is_dir():
        print(f"no downloads directory at {a.downloads} - auditing only")
        ready = audit()
        print("\nREADY TO PUSH" if ready else "\nnot complete yet - see MISSING above")
        return 0 if ready else 1

    print(f"looking for notebooks in {a.downloads}")
    found = 0
    for key, (rel, _) in WANTED.items():
        hits = sorted(a.downloads.glob(f"*{key}*.ipynb"))
        if not hits:
            print(f"  ..     no download matching *{key}*.ipynb")
            continue
        if normalise(max(hits, key=lambda p: p.stat().st_mtime),
                     ROOT / rel, a.keep_outputs):
            found += 1
    if not found:
        print("  nothing copied")

    ready = audit()
    print("\nREADY TO PUSH" if ready else
          "\nnot complete yet - see MISSING above")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
