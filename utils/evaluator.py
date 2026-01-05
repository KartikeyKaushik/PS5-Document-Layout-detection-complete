import torch
import json
from pathlib import Path
from torchvision.ops import box_convert, box_iou
from torchmetrics.detection.mean_ap import MeanAveragePrecision

class Evaluator:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox").to(self.device)

    def evaluate(self, image_path: Path, pred_boxes: torch.Tensor, pred_scores: torch.Tensor, pred_labels: torch.Tensor):
        # Load and parse ground truth JSON
        gt_path = image_path.with_suffix('.json')
        if not gt_path.exists():
            return 0
        with open(gt_path) as f:
            gt_json = json.load(f)
        ann = gt_json.get("annotations", [])
        gt_boxes_xywh = torch.tensor([a["bbox"] for a in ann], device=self.device)
        gt_labels = torch.tensor([a["category_id"] for a in ann], device=self.device)

        # Convert GT boxes to xyxy format
        gt_boxes = box_convert(gt_boxes_xywh, "xywh", "xyxy")

        pred = {"boxes": pred_boxes, "scores": pred_scores, "labels": pred_labels}
        target = {"boxes": gt_boxes, "labels": gt_labels}

        self.metric.update([pred], [target])
        res = self.metric.compute()
        mAP = res['map'].item()
        return mAP

    def confidence_consensus(self, results,
                            confidence_weight: float = 0.5,
                            consensus_weight: float = 0.5,
                            iou_threshold: float = 0.5):
        """
        Combine two metrics to choose the best model:
        - average confidence
        - consensus (IoU + label overlap)

        Preconditions:
        - results: list of dicts with:
                "model", "boxes", "scores", "labels"
        - confidence_weight + consensus_weight == 1.0

        Returns:
        best_result, debug_metrics
        """

        device = self.device
        num_models = len(results)
        assert num_models >= 1
        assert abs((confidence_weight + consensus_weight) - 1.0) < 1e-6

        # Move all tensors to device once
        for r in results:
            r["boxes"] = r["boxes"].to(device).float()
            r["scores"] = r["scores"].to(device).float()
            r["labels"] = r["labels"].to(device).long()

        debug_metrics = {}

        # ------------------------------------------
        # 1) Average Confidence (simple)
        # ------------------------------------------
        for r in results:
            scores = r["scores"]
            avg_conf = float(scores.mean().item()) if scores.numel() else 0.0

            debug_metrics[r["model"]] = {
                "avg_conf": avg_conf,
                "consensus": 0.0,
                "combined_score": 0.0,
            }

        # ------------------------------------------
        # 2) Vectorized Consensus Computation
        # ------------------------------------------
        for i, rA in enumerate(results):

            boxes_A = rA["boxes"]
            labels_A = rA["labels"]

            N_A = boxes_A.shape[0]
            if N_A == 0:
                debug_metrics[rA["model"]]["consensus"] = 0.0
                continue

            # Will accumulate #matches per detection
            total_match_counts = 0.0

            # Compare model A with all other models in one loop
            for j, rB in enumerate(results):
                if j == i:
                    continue

                boxes_B = rB["boxes"]
                labels_B = rB["labels"]

                if boxes_B.numel() == 0:
                    continue

                # IoU matrix: [N_A, N_B]
                iou_mat = box_iou(boxes_A, boxes_B)

                # Label equality mask: [N_A, N_B]
                label_mask = (labels_A[:, None] == labels_B[None, :])

                # Combine IoU >= threshold AND label equal
                match_mask = (iou_mat >= iou_threshold) & label_mask

                # For each detection in A: True if any matching in B
                # vectorized "any"
                match_counts = match_mask.any(dim=1).float()  # [N_A]

                total_match_counts += match_counts.mean().item()

            # Normalize by number of other models
            consensus = total_match_counts / max(1, (num_models - 1))
            debug_metrics[rA["model"]]["consensus"] = float(consensus)

        # ------------------------------------------
        # 3) Combined Score
        # ------------------------------------------
        best = None
        best_score = -1e9

        for r in results:
            m = debug_metrics[r["model"]]

            combined = (
                confidence_weight * m["avg_conf"]
                + consensus_weight * m["consensus"]
            )

            debug_metrics[r["model"]]["combined_score"] = combined

            if combined > best_score:
                best_score = combined
                best = r

        return best, debug_metrics


