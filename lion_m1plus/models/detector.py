"""Voxel R-CNN loss topology with padding-safe inherited post-processing."""
import torch
from pcdet.models.detectors.voxel_rcnn import VoxelRCNN


class LIONVoxelRCNN(VoxelRCNN):
    def post_processing(self, batch_dict):
        # Filter before NMS, even when its score threshold is zero. Keep class labels aligned.
        predictions, recall = [], {}
        for index in range(batch_dict["batch_size"]):
            valid = batch_dict["roi_valid_mask"][index]
            frame = {"batch_size": 1, "cls_preds_normalized": False, "has_class_labels": True}
            for key in ("batch_box_preds", "batch_cls_preds", "roi_labels", "rois"):
                frame[key] = batch_dict[key][index:index + 1, valid]
            if "gt_boxes" in batch_dict:
                frame["gt_boxes"] = batch_dict["gt_boxes"][index:index + 1]
            if valid.any():
                pred, counts = super().post_processing(frame)
                predictions.extend(pred)
            else:
                boxes = batch_dict["batch_box_preds"]
                predictions.append({"pred_boxes": boxes.new_empty((0, 7)), "pred_scores": boxes.new_empty(0),
                                    "pred_labels": torch.empty(0, device=boxes.device, dtype=torch.int64)})
                counts = {}
                if "gt_boxes" in frame:
                    # Match upstream's trailing zero-row removal, without launching empty IoU kernels.
                    rows = (frame["gt_boxes"][0].sum(-1) != 0).nonzero().flatten()
                    counts["gt"] = int(rows[-1]) + 1 if len(rows) else 0
                    for threshold in self.model_cfg.POST_PROCESSING.RECALL_THRESH_LIST:
                        counts[f"roi_{threshold}"] = counts[f"rcnn_{threshold}"] = 0
            for key, count in counts.items():
                recall[key] = recall.get(key, 0) + count
        return predictions, recall
