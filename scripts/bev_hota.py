"""TrackEval on KITTI tracking, scored either on 2-D boxes (Kitti2DBox, the benchmark) or on
bird's-eye-view positions (BEV-HOTA): the same Kitti2DBox preprocessing (distractors, ignore
regions, minimum height, all decided on image IoU), but similarity = max(0, 1 - d / (2 r)) with d
the BEV distance between a track's output position and the labelled 3-D location,
r = 2 m (car) and 1 m (pedestrian); CLEAR's 0.5 threshold therefore means d < r.

From the DispCov pilot (branch pilot/dispcov, scripts/pilot_dispcov.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def te_eval(gt: Path, trackers: Path, names: list[str], bev: bool) -> dict:
    for alias, typ in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, alias):
            setattr(np, alias, typ)
    import trackeval as te

    class KittiBEV(te.datasets.Kitti2DBox):
        """Kitti2DBox with the same preprocessing (distractors, ignore regions, min height,
        all decided on image IoU), but scored on BEV centre distance:
        similarity = max(0, 1 - d / (2 r)), r = 2 m car, 1 m pedestrian."""
        R = {"car": 2.0, "pedestrian": 1.0}

        @staticmethod
        def _calculate_box_ious(b1, b2, box_format="xywh", do_ioa=False):
            # dets carry two extra BEV columns; image-box geometry uses the first four only
            return te.datasets.Kitti2DBox._calculate_box_ious(
                np.atleast_2d(b1)[:, :4], np.atleast_2d(b2)[:, :4], box_format, do_ioa)

        def _load_simple_text_file(self, *args, **kw):
            read, ign = super()._load_simple_text_file(*args, **kw)
            self._last_read = read
            return read, ign

        def _load_raw_file(self, tracker, seq, is_gt):
            raw = super()._load_raw_file(tracker, seq, is_gt)
            read = self._last_read
            key = "gt_dets" if is_gt else "tracker_dets"
            for t in range(raw["num_timesteps"]):
                rows = read.get(str(t))
                xz = np.asarray(rows, dtype=float)[:, [13, 15]] if rows else np.empty((0, 2))
                raw[key][t] = np.hstack([np.atleast_2d(raw[key][t]), xz.reshape(-1, 2)])
            return raw

        def get_preprocessed_seq_data(self, raw_data, cls):
            data = super().get_preprocessed_seq_data(raw_data, cls)
            r = self.R[cls]
            for t in range(data["num_timesteps"]):
                g, k = data["gt_dets"][t][:, 4:6], data["tracker_dets"][t][:, 4:6]
                dist = np.linalg.norm(g[:, None, :] - k[None, :, :], axis=2)
                data["similarity_scores"][t] = np.clip(1 - dist / (2 * r), 0, None)
            return data

    ds = KittiBEV if bev else te.datasets.Kitti2DBox
    cfg = ds.get_default_dataset_config()
    cfg.update({"GT_FOLDER": str(gt), "TRACKERS_FOLDER": str(trackers), "TRACKERS_TO_EVAL": names,
                "SPLIT_TO_EVAL": "val", "PRINT_CONFIG": False,
                "OUTPUT_FOLDER": str(trackers.parent / ("te_bev" if bev else "te_2d"))})
    ecfg = te.Evaluator.get_default_eval_config()
    ecfg.update({"PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                 "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                 "USE_PARALLEL": False})
    dataset = ds(cfg)
    q = {"PRINT_CONFIG": False}
    res, _ = te.Evaluator(ecfg).evaluate([dataset], [te.metrics.HOTA(q), te.metrics.CLEAR(q), te.metrics.Identity(q)])
    return res[dataset.get_name()]
