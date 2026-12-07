from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from evuav import EvUAV, collate_single_clip
from model import SpTopoNet

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / "EV-UAV-data"
CHECKPOINT = ROOT / "weights" / "sptoponet_evuav_best.pth"
EVALUATOR = ROOT.parent / "EV-UAV" / "utils" / "eval.py"
THRESHOLD = 0.66


def load_evaluator():
    if not EVALUATOR.is_file():
        raise FileNotFoundError(f"Clone the official EV-UAV repository next to SpTopoNet. Missing {EVALUATOR}.")
    spec = spec_from_file_location("evuav_official_eval", EVALUATOR)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evalute(SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001))


@torch.no_grad()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("SpTopoNet requires CUDA.")
    if not (DATA_ROOT / "test").is_dir():
        raise FileNotFoundError(f"Set DATA_ROOT in test.py to the EV-UAV dataset directory. Missing {DATA_ROOT / 'test'}.")

    torch.manual_seed(37)
    model = SpTopoNet().cuda().eval()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    dataset = EvUAV(DATA_ROOT, "test")
    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_single_clip)
    metric = load_evaluator()

    for index, event in enumerate(tqdm(loader, desc="Testing", unit="clip")):
        probability, _ = model(event["voxel_ev"])
        prediction = probability[event["p2v_map"].cuda()].flatten().cpu()
        labels = event["seg_label"].float()
        locations = event["locs"].float()
        metric.matches[str(index)] = {"seg_pred": prediction, "seg_gt": labels}
        metric.roc_update(locations[:, 3], prediction, event["idx_label"], labels, locations, thresh=THRESHOLD)

    pd, fa = metric.cal_roc()
    print(json.dumps({
        "iou": float(metric.evaluate_semantic_segmantation_miou(thresh=THRESHOLD)),
        "seg_acc": float(metric.evaluate_semantic_segmantation_accuracy(thresh=THRESHOLD)),
        "pd": float(pd),
        "fa": float(fa),
    }))


if __name__ == "__main__":
    main()
