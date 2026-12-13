import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/lidar_design.py"
DESIGNS = ["near_fixed", "mode_fixed", "near_extent", "mode_extent"]


def stats(bias=0.0, mean=1.0):
    return {"along_bias_m": bias, "mean_err_m": mean, "along_std_m": 0.6, "across_std_m": 0.05}


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], check=True,
                          capture_output=True, text=True).stdout.strip()


def test_calibrate_and_choose(tmp_path):
    m = {f"lidar64_{d}": {"car": stats(-1.5 - i), "pedestrian": stats(0.2), "all": stats()}
         for i, d in enumerate(DESIGNS)}
    (tmp_path / "u.json").write_text(json.dumps({"methods": m}))
    spec = run("calibrate", tmp_path / "u.json")
    assert spec.split(",")[0] == "near:fixed:1.500:-0.200"
    assert spec.split(",")[3] == "mode:extent:4.500:-0.200"
    m["lidar64_mode_fixed"]["all"]["mean_err_m"] = 0.5  # best on the training split
    (tmp_path / "c.json").write_text(json.dumps({"methods": m}))
    flags = run("choose", tmp_path / "c.json", spec).split()
    assert flags[:8] == ["--lidar-cluster", "mode", "--lidar-offset-model", "fixed",
                         "--lidar-offset-car", "2.500", "--lidar-offset-ped", "-0.200"]
    assert flags[8:] == ["--lidar-std-car", "0.600,0.100", "--lidar-std-ped", "0.600,0.100"]


def test_choose_fusion(tmp_path):
    paths = []
    for k, c, car, ped in ((1, 0, 0.70, 0.70), (3, 0.15, 0.95, 0.90), (10, 0.3, 0.97, 0.80)):
        p = tmp_path / f"f{k}.json"
        p.write_text(json.dumps({"extra_flags": ["--lidar-cluster", "mode", "--lidar-std-scale", str(k),
                                                 "--lidar-check-rel", str(c)],
                                 "variants": [{"name": "cv_fusion", "car": {"HOTA": car},
                                               "pedestrian": {"HOTA": ped},
                                               "lidar_usage": {"lidar_fraction": 0.9}}]}))
        paths.append(p)
    out = tmp_path / "sel.json"
    assert run("choose-fusion", out, *paths) == "--lidar-std-scale 3 --lidar-check-rel 0.15"
    sel = json.loads(out.read_text())
    assert len(sel["runs"]) == 3 and sel["chosen"]["score"] == 0.925
