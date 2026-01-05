import argparse
import torch
import logging
import warnings
from pathlib import Path
from tqdm import tqdm
from models.doclayout_yolo_runner import DoclayoutYOLORunner
from models.detr_runner import DETRRunner
from utils.evaluator import Evaluator
from utils.saver import JSONSaver
from utils.visualizer import Visualizer
from utils.ocr import OCR

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# ---------- Dataset ----------
class ImageDataset:
    def __init__(self, image_dir):
        self.image_paths = [p for p in image_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]

    def __len__(self):
        return len(self.image_paths)


# ---------- Core Processing ----------
def process_batch(image_paths, args, txt_file, yolo_runner, detr_runner, visualizer, evaluator, saver):
    print("===== PROCESS_BATCH START =====")
    print("args.ocr =", getattr(args, "ocr", "MISSING"))
    print("args.image =", args.image)
    """Process a batch of images using both YOLO and DETR."""
    yolo_results = yolo_runner.run_batch(image_paths)
    detr_results = detr_runner.run_batch(image_paths)

    for img_path, yolo_out, detr_out in zip(image_paths, yolo_results, detr_results):
        results = [
            {"model": "DoclayoutYOLO", **yolo_out},
            {"model": "DETR", **detr_out}
        ]

        best, debug_metrics = evaluator.confidence_consensus(
            results,
            confidence_weight=args.confidence_weight,
            consensus_weight=args.consensus_weight,
            iou_threshold=args.iou_threshold
        )

        # Save low confidence images
        for m, mm in debug_metrics.items():
            if mm['avg_conf'] <= 0.8:
                with open(txt_file, 'a') as f:
                    f.write(f"{img_path.name} ({m}): {mm['avg_conf']:.4f}\n")

        # Save best model output
        output_dir = args.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        saver.save(img_path, best["boxes"], best["labels"], output_dir)

        if args.visualize:
            visualizer.visualize(
                img=best["img"],
                img_path=img_path,
                pred_boxes=best["boxes"],
                pred_scores=best["scores"],
                pred_labels=best["labels"],
                save_dir=output_dir
            )

        # Perform OCR and save markdown
        if args.ocr:
            print("🔥 ENTERED OCR BLOCK 🔥")
            ocr = OCR()
            ocr_image_path = best.get("preprocessed_path", img_path)
            ocr.ocr_image_to_markdown(
                image_path=ocr_image_path,
                output_dir=output_dir
            )
            # Zip OCR output
    ocr_dir = Path(output_dir) / "ocr"
    if ocr_dir.exists():
        import shutil
        zip_path = Path(output_dir) / "ocr.zip"
        shutil.make_archive(
            base_name=str(zip_path).replace(".zip", ""),
            format="zip",
            root_dir=ocr_dir
        )


# ---------- Batch Pipeline ----------
def pipeline_batch(args):
    dataset = ImageDataset(args.dataset)
    total_images = len(dataset.image_paths)
    txt_file = Path('LowConfidenceImages.txt')
    if txt_file.exists():
        txt_file.unlink()

    yolo_runner = DoclayoutYOLORunner(str(args.doclayoutmodel))
    detr_runner = DETRRunner()
    evaluator = Evaluator()
    saver = JSONSaver()
    visualizer = Visualizer()

    logger.info(f"Found {total_images} images in dataset.")
    logger.info(f"Processing in batches of {args.batch_size}...")

    batch_size = args.batch_size

    with tqdm(total=total_images, desc="Processing images", unit="img") as pbar:
        i = 0
        while i < total_images:
            batch_paths = dataset.image_paths[i:i + batch_size]
            process_batch(batch_paths, args, txt_file, yolo_runner, detr_runner, visualizer, evaluator, saver)
            i += batch_size
            pbar.update(len(batch_paths))
            torch.cuda.empty_cache()

    logger.info("✅ All images processed successfully!")


# ---------- Single Image Pipeline ----------
def pipeline_single(args):
    args.ocr = bool(getattr(args, "ocr", False))
    txt_file = Path('LowConfidenceImages.txt')
    if txt_file.exists():
        txt_file.unlink()
    yolo_runner = DoclayoutYOLORunner(str(args.doclayoutmodel))
    detr_runner = DETRRunner()
    evaluator = Evaluator()
    saver = JSONSaver()
    visualizer = Visualizer()
    args.ocr = bool(getattr(args, "ocr", False))
    process_batch([args.image], args, txt_file, yolo_runner, detr_runner, visualizer, evaluator, saver)

    # ---------------- OCR CALL (THIS WAS MISSING) ----------------
    if args.ocr:
        print("RUNNING OCR PIPELINE")
        ocr_engine = OCR()
        ocr_engine.ocr_image_to_markdown(
            image_path=args.image,
            output_dir=args.output_dir
        )


# ---------- Entry ----------
def main():
    parser = argparse.ArgumentParser(description="DoclayoutYOLO + DETR Ensemble (Batch Inference + tqdm)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-i", "--image", type=Path, help="Single image to process")
    group.add_argument("-d", "--dataset", type=Path, help="Dataset directory")

    parser.add_argument("--doclayoutmodel", type=Path, default="publaynet_best.pt", help="Path to Doclayout YOLO model")
    parser.add_argument("--output_dir", type=Path, default=Path("ensemble_output"), help="Output directory for JSONs")
    parser.add_argument("--confidence_weight", type=float, default=0.6, help="Weight for confidence score")
    parser.add_argument("--consensus_weight", type=float, default=0.4, help="Weight for consensus score")
    parser.add_argument("--iou_threshold", type=float, default=0.5, help="IoU threshold for overlap matching")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for processing")
    parser.add_argument("-v", "--visualize", action="store_true", help="Visualize and save output images")
    parser.add_argument("--ocr", action="store_true", help="Perform OCR")

    args = parser.parse_args()

    if args.image:
        pipeline_single(args)
    else:
        pipeline_batch(args)


if __name__ == "__main__":
    main()
