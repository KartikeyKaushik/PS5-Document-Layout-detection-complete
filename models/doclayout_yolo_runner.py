import torch
from pathlib import Path
import cv2
from doclayout_yolo import  YOLOv10
from utils.preprocessor import ImagePreprocessor

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
torch.backends.cudnn.benchmark = True


CUSTOM_LABEL_MAP = {
    "Background": 0,
    "Text": 1,
    "Title": 2,
    "List": 3,
    "Table": 4,
    "Figure": 5
}


class DoclayoutYOLORunner:
    def __init__(self, model_path: str, threshold: float = 0.5, micro_batch_size: int = 1):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.model = YOLOv10(model_path)
        self.threshold = threshold
        self.micro_batch_size = micro_batch_size
        self.preprocessor = ImagePreprocessor()

        self.default_labels = self.model.names
        self.inverse_map = self._build_inverse_map()

    def _build_inverse_map(self):
        inv = {}
        for idx, label_str in self.default_labels.items():
            lower = label_str.lower()
            if lower in ["text", "caption", "footnote", "formula"]:
                inv[idx] = CUSTOM_LABEL_MAP["Text"]
            elif lower in ["title", "section-header"]:
                inv[idx] = CUSTOM_LABEL_MAP["Title"]
            elif lower in ["list-item"]:
                inv[idx] = CUSTOM_LABEL_MAP["List"]
            elif lower in ["table"]:
                inv[idx] = CUSTOM_LABEL_MAP["Table"]
            elif lower in ["picture", "figure"]:
                inv[idx] = CUSTOM_LABEL_MAP["Figure"]
            else:
                inv[idx] = CUSTOM_LABEL_MAP["Background"]
        return inv

    # def run(self, image_path: Path):
    #     proc_path = self.preprocessor.preprocess(image_path)
    #     img = cv2.cvtColor(cv2.imread(str(proc_path)), cv2.COLOR_BGR2RGB)

    #     results = self.model.predict(
    #         source=img,
    #         conf=self.threshold,
    #         device=self.device,
    #         verbose=False
    #     )[0]

    #     boxes = torch.tensor(results.boxes.xyxy, dtype=torch.float32, device=self.device)
    #     scores = torch.tensor(results.boxes.conf, dtype=torch.float32, device=self.device)
    #     orig_labels = results.boxes.cls

    #     labels = torch.tensor(
    #         [self.inverse_map[int(lbl)] for lbl in orig_labels],
    #         dtype=torch.int64,
    #         device=self.device
    #     )

    #     return img, boxes, scores, labels




    def run_batch(self, image_paths):

        """Memory-optimized batch inference for YOLO."""
        results_all = []

        for i in range(0, len(image_paths), self.micro_batch_size):
            sub_paths = image_paths[i:i + self.micro_batch_size]

            imgs = []
            proc_paths = []  

            for image_path in sub_paths:
                proc_path = self.preprocessor.preprocess(image_path)
                img = cv2.cvtColor(cv2.imread(str(proc_path)), cv2.COLOR_BGR2RGB)
                imgs.append(img)
                proc_paths.append(proc_path)  # NEW

            with torch.inference_mode():
                results = self.model.predict(
                    source=imgs, conf=self.threshold, device=self.device, verbose=False
                )

            for img, proc_path, res in zip(imgs, proc_paths, results):
                boxes = torch.tensor(res.boxes.xyxy, dtype=torch.float32, device="cpu")
                scores = torch.tensor(res.boxes.conf, dtype=torch.float32, device="cpu")
                orig_labels = res.boxes.cls
                labels = torch.tensor(
                    [self.inverse_map[int(lbl)] for lbl in orig_labels],
                    dtype=torch.int64,
                    device="cpu",
                )

                results_all.append({
                    "img": img,
                    "boxes": boxes,
                    "scores": scores,
                    "labels": labels,
                    "preprocessed_path": proc_path,
                })

            del results
            torch.cuda.empty_cache()

        return results_all

