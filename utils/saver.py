import json
from pathlib import Path
from torchvision.ops import box_convert

class JSONSaver:
    def save(self, img_path: Path, pred_boxes_xyxy, pred_labels, save_dir: Path):
        save_dir.mkdir(parents=True, exist_ok=True)
        pred_xywh = box_convert(pred_boxes_xyxy, "xyxy", "xywh")
        annotations = [{"bbox": b, "category_id": int(l)}
                      for b, l in zip(pred_xywh.tolist(), pred_labels.tolist())]
        obj = {"file_name": img_path.name, "annotations": annotations}
        json_path = save_dir / f"{img_path.stem}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=4, ensure_ascii=False)