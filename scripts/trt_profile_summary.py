"""Summarises scripts/trt_profile.sh output into results/trt_profile/summary.json.

Per (batch, precision): trtexec GPU compute time (no host transfers) with and without CUDA
graphs. Per batch-1 engine: layers by output precision, and (joined with the per-layer
profile) the share of GPU time per precision, per layer type, and the slowest layers.

    python scripts/trt_profile_summary.py --dir results/trt_profile --gpu "Tesla V100-PCIE-16GB"
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

TIME_RE = re.compile(r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, "
                     r"median = ([\d.]+) ms, percentile\(90%\) = ([\d.]+) ms, percentile\(95%\) = ([\d.]+) ms, "
                     r"percentile\(99%\) = ([\d.]+) ms")
QPS_RE = re.compile(r"Throughput: ([\d.]+) qps")


def read_text(path: Path) -> str | None:
    if path.exists():
        return path.read_text(errors="replace")
    gz = path.with_name(path.name + ".gz")
    return gzip.open(gz, "rt", errors="replace").read() if gz.exists() else None


def timing(log: str | None) -> dict | None:
    if not log:
        return None
    m = TIME_RE.search(log)
    q = QPS_RE.search(log)
    if not m:
        return None
    v = [float(x) for x in m.groups()]
    return {"mean_ms": v[2], "median_ms": v[3], "p99_ms": v[6], "qps": float(q.group(1)) if q else None}


def precision(fmt: str) -> str:
    f = fmt.lower()
    if "int8" in f:
        return "int8"
    if "fp16" in f or "half" in f:
        return "fp16"
    if "fp32" in f or "float" in f:
        return "fp32"
    if "int32" in f or "int64" in f or "bool" in f:
        return "int"
    return "other"


def layer_table(path: Path) -> dict[str, dict]:
    """name -> {type, precision} from trtexec --exportLayerInfo (detailed verbosity)."""
    d = json.loads(path.read_text())
    out = {}
    for layer in d.get("Layers", []):
        if isinstance(layer, str):  # names only: built without detailed verbosity
            out[layer] = {"type": "unknown", "precision": "unknown"}
            continue
        outs = layer.get("Outputs") or []
        fmt = outs[0].get("Format/Datatype", "") if outs else ""
        out[layer["Name"]] = {"type": layer.get("LayerType", "unknown"), "precision": precision(fmt)}
    return out


def profile(path: Path) -> list[dict]:
    d = json.loads(path.read_text())
    return [x for x in d if "name" in x]


def summarise_engine(dir_: Path, p: str) -> dict | None:
    lp = dir_ / f"layers_b1_{p}.json"
    if not lp.exists():
        return None
    layers = layer_table(lp)
    by_prec = defaultdict(int)
    for v in layers.values():
        by_prec[v["precision"]] += 1
    res = {"layers": len(layers), "layers_by_output_precision": dict(by_prec)}
    pp = dir_ / f"profile_b1_{p}.json"
    if pp.exists():
        prof = profile(pp)
        total = sum(x["averageMs"] for x in prof)
        t_prec, t_type = defaultdict(float), defaultdict(float)
        rows = []
        for x in prof:
            info = layers.get(x["name"], {"type": "unknown", "precision": "unknown"})
            t_prec[info["precision"]] += x["averageMs"]
            t_type[info["type"]] += x["averageMs"]
            rows.append({"name": x["name"][:120], "type": info["type"], "precision": info["precision"],
                         "ms": round(x["averageMs"], 4)})
        rows.sort(key=lambda r: -r["ms"])
        res.update({
            "profiled_layers": len(prof),
            "profile_total_ms": round(total, 4),
            "time_share_by_precision": {k: round(v / total, 4) for k, v in sorted(t_prec.items())},
            "time_share_by_layer_type": {k: round(v / total, 4)
                                         for k, v in sorted(t_type.items(), key=lambda kv: -kv[1])[:8]},
            "slowest_layers": rows[:10],
        })
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/trt_profile")
    ap.add_argument("--gpu", default="GPU")
    a = ap.parse_args()
    d = Path(a.dir)
    runs = []
    for b in (1, 4, 8):
        for p in ("fp32", "fp16", "int8"):
            plain = timing(read_text(d / f"trtexec_b{b}_{p}.build.log"))
            graph = timing(read_text(d / f"trtexec_b{b}_{p}.graph.log"))
            if plain is None and graph is None:
                continue
            runs.append({"batch": b, "precision": p, "plain": plain, "cuda_graph": graph,
                         "per_image_ms": round(plain["median_ms"] / b, 4) if plain else None,
                         "per_image_ms_cuda_graph": round(graph["median_ms"] / b, 4) if graph else None})
    out = {"gpu": a.gpu, "tool": "trtexec (TensorRT 8.6), --noDataTransfers, median GPU compute time",
           "runs": runs, "engines_b1": {p: summarise_engine(d, p) for p in ("fp32", "fp16", "int8")}}
    (d / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in runs:
        print(f"b{r['batch']} {r['precision']}: per image {r['per_image_ms']} ms, "
              f"with CUDA graph {r['per_image_ms_cuda_graph']} ms")
    for p, e in out["engines_b1"].items():
        if e:
            print(p, e.get("layers_by_output_precision"), e.get("time_share_by_precision"))


if __name__ == "__main__":
    main()
