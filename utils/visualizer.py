import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

class Visualizer:
    def visualize(self, img, img_path: Path, pred_boxes, pred_scores, pred_labels, save_dir: Path):
        _, ax = plt.subplots(figsize=(12, 12))
        ax.imshow(img)

        for pb, sc, lbl in zip(pred_boxes, pred_scores, pred_labels):
            x0, y0, x1, y1 = pb.tolist()
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                           edgecolor="r", fill=False, linewidth=2))
            ax.text(x0, y1 + 5, f"{int(lbl)} ({sc:.2f})",
                    color="r", bbox=dict(facecolor="r", alpha=0.3))
        plt.axis("off")
        save_path = save_dir / f"{img_path.stem}_output{img_path.suffix}"
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()