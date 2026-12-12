"""Basic mode (default) vs debug mode (--debug)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect import main  # noqa: E402

LAB = Path(__file__).resolve().parents[2] / "rooms" / "don_pablo" / "lab"
FRAME = LAB / "frames" / "frame_10-41-21.webp"
IMAGES = {"1_raw_differences.png", "2_filtered_differences.png", "3_annotated.png"}


def test_basic_mode_writes_only_json(tmp_path):
    res = main(["--image", str(FRAME), "--config", str(LAB), "--out", str(tmp_path)])
    assert {p.name for p in tmp_path.iterdir()} == {"result.json"}
    saved = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert saved["summary"] == res["summary"]
    assert all("debug" not in d for d in saved["detections"])   # no internal/colour info


def test_debug_mode_writes_three_images(tmp_path):
    main(["--image", str(FRAME), "--config", str(LAB), "--out", str(tmp_path), "--debug"])
    assert {p.name for p in tmp_path.iterdir()} == IMAGES | {"result.json"}


def test_non_ascii_paths(tmp_path):
    out = tmp_path / "תוצאות"           # Hebrew folder name
    src = tmp_path / "חדר.webp"
    src.write_bytes(FRAME.read_bytes())
    main(["--image", str(src), "--config", str(LAB), "--out", str(out), "--debug"])
    assert (out / "3_annotated.png").exists()


def test_runtime_is_reported(tmp_path, capsys):
    res = main(["--image", str(FRAME), "--config", str(LAB), "--out", str(tmp_path)])
    err = capsys.readouterr().err
    assert "Runtime:" in err and "TOTAL (end to end)" in err and "detection" in err
    t = res["runtime_seconds"]
    assert t["total"] > 0 and t["detect"] > 0
    parts = sum(v for k, v in t.items() if k != "total")
    assert abs(parts - t["total"]) < 0.05              # steps add up to the total
    saved = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert saved["runtime_seconds"] == t


def test_runtime_includes_startup_from_command_line(tmp_path):
    import subprocess
    script = Path(__file__).resolve().parents[1] / "detect.py"
    p = subprocess.run([sys.executable, str(script), "--image", str(FRAME), "--config", str(LAB),
                        "--out", str(tmp_path)], capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0
    assert "startup (loading libraries)" in p.stderr and "TOTAL (end to end)" in p.stderr
    res = json.loads(p.stdout)                         # stdout stays pure JSON
    assert res["runtime_seconds"]["startup"] > 0
