import torch
from pathlib import Path
import cv2
from transformers import AutoImageProcessor
from transformers.models.detr import DetrForSegmentation
from utils.preprocessor import ImagePreprocessor
    
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
torch.backends.cudnn.benchmark = True


# Custom label mapping
CUSTOM_LABEL_MAP = {
    "Text": 1,
    "Title": 2,
    "List": 3,
    "Table": 4,
    "Figure": 5
}

class DETRRunner:
    def __init__(self, threshold: float = 0.5, micro_batch_size: int = 1):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained("cmarkea/detr-layout-detection", use_fast=True)
        self.model = DetrForSegmentation.from_pretrained("cmarkea/detr-layout-detection").to(self.device)
        self.model.eval()
        self.threshold = threshold
        self.micro_batch_size = micro_batch_size
        self.preprocessor = ImagePreprocessor()

        # Build inverse mapping from model's own labels to custom categories
        self.default_labels = self.model.config.id2label
        self.inverse_map = self._build_inverse_mapping()

        max_label_idx = max(self.default_labels.keys())
        mapping_list = [0] * (max_label_idx + 1)
        for orig_idx, custom in self.inverse_map.items():
            mapping_list[orig_idx] = custom
        self.mapping_tensor = torch.tensor(mapping_list, dtype=torch.long, device=self.device)  # shape (num_labels,)

    def _build_inverse_mapping(self):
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
            elif lower in ["picture"]:
                inv[idx] = CUSTOM_LABEL_MAP["Figure"]
        return inv

    # def run(self, image_path: Path):
    #     proc_path = self.preprocessor.preprocess(image_path)
    #     img = cv2.cvtColor(cv2.imread(str(proc_path)), cv2.COLOR_BGR2RGB)
    #     inputs = self.processor(img, return_tensors="pt").to(self.device)
    #     with torch.no_grad():
    #         outputs = self.model(**inputs)
    #     pred = self.processor.post_process_object_detection(
    #         outputs,
    #         threshold=self.threshold,
    #         target_sizes=[img.shape[:2]]
    #     )[0]

    #     boxes = torch.tensor(pred["boxes"], device=self.device)
    #     scores = torch.tensor(pred["scores"], device=self.device)
    #     orig_labels = torch.tensor(pred["labels"], dtype=torch.long, device=self.device)  # shape (N,)

    #     # Vectorized mapping of original labels → custom labels (0 for background / to skip)
    #     mapped_labels = self.mapping_tensor[orig_labels]  # shape (N,)

    #     # Generate a boolean mask: keep only those with mapped_labels != 0
    #     keep_mask = mapped_labels != 0  # shape (N,)

    #     boxes = boxes[keep_mask]
    #     scores = scores[keep_mask]
    #     labels = mapped_labels[keep_mask]

    #     return img, boxes, scores, labels





    def run_batch(self, image_paths):

        """Memory-optimized batch inference for DETR."""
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

            inputs = self.processor(imgs, return_tensors="pt").to(self.device)

            with torch.inference_mode():
                outputs = self.model(**inputs)

            predictions = self.processor.post_process_object_detection(
                outputs,
                threshold=self.threshold,
                target_sizes=[img.shape[:2] for img in imgs],
            )

            for img, proc_path, pred in zip(imgs, proc_paths, predictions):
                boxes = torch.tensor(pred["boxes"], device="cpu")
                scores = torch.tensor(pred["scores"], device="cpu")
                orig_labels = torch.tensor(pred["labels"], dtype=torch.long, device="cpu")
                mapped_labels = self.mapping_tensor.to("cpu")[orig_labels]
                keep_mask = mapped_labels != 0

                results_all.append({
                    "img": img,
                    "boxes": boxes[keep_mask],
                    "scores": scores[keep_mask],
                    "labels": mapped_labels[keep_mask],
                    "preprocessed_path": proc_path,  
                })

            del outputs, inputs
            torch.cuda.empty_cache()

        return results_all
