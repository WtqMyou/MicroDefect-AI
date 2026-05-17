from __future__ import annotations

from copy import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models import yolo
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.nms import non_max_suppression


class DetectionDistillationCriterion:
    def __init__(
        self,
        student_model: torch.nn.Module,
        teacher_model: torch.nn.Module,
        alpha_cls: float,
        beta_box: float,
        gamma_feat: float,
        temperature: float,
        pseudo_conf: float,
        pseudo_iou: float,
        pseudo_max_det: int,
    ) -> None:
        self.base = v8DetectionLoss(student_model)
        self.teacher_model = teacher_model.eval()
        self.alpha_cls = alpha_cls
        self.beta_box = beta_box
        self.gamma_feat = gamma_feat
        self.temperature = max(float(temperature), 1e-6)
        self.pseudo_conf = pseudo_conf
        self.pseudo_iou = pseudo_iou
        self.pseudo_max_det = pseudo_max_det

    def __call__(
        self,
        preds: dict[str, torch.Tensor] | tuple[torch.Tensor, dict[str, torch.Tensor]],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        student_preds = self.base.parse_output(preds)
        batch_size = student_preds["boxes"].shape[0]

        _, gt_loss, gt_loss_detach = self.base.get_assigned_targets_and_loss(student_preds, batch)

        with torch.no_grad():
            teacher_dtype = next(self.teacher_model.parameters()).dtype
            with torch.amp.autocast(device_type=batch["img"].device.type, enabled=False):
                teacher_infer, teacher_preds = self.teacher_model(batch["img"].to(dtype=teacher_dtype))

        cls_kd = self._classification_kd(student_preds, teacher_preds)
        box_kd = self._box_kd(student_preds, teacher_infer, batch["img"].shape[2:])
        feat_kd = self._feature_kd(student_preds["feats"], teacher_preds["feats"])

        total = (gt_loss.sum() + self.alpha_cls * cls_kd + self.beta_box * box_kd + self.gamma_feat * feat_kd) * batch_size
        loss_items = torch.cat((gt_loss_detach, torch.stack((cls_kd.detach(), box_kd.detach(), feat_kd.detach()))))
        return total, loss_items

    def _classification_kd(
        self,
        student_preds: dict[str, torch.Tensor],
        teacher_preds: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        student_maps = self._split_level_maps(student_preds["scores"], student_preds["feats"])
        teacher_maps = self._split_level_maps(teacher_preds["scores"], teacher_preds["feats"])
        if not student_maps or not teacher_maps:
            return torch.zeros((), device=self.base.device)

        losses = []
        for student_map, teacher_map in zip(student_maps, teacher_maps):
            teacher_map = F.interpolate(
                teacher_map / self.temperature,
                size=student_map.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            soft_targets = torch.sigmoid(teacher_map)
            losses.append(F.binary_cross_entropy_with_logits(student_map / self.temperature, soft_targets))
        return (sum(losses) / len(losses)) * (self.temperature ** 2)

    def _box_kd(
        self,
        student_preds: dict[str, torch.Tensor],
        teacher_infer: torch.Tensor,
        image_hw: tuple[int, int],
    ) -> torch.Tensor:
        pseudo_batch = self._build_pseudo_batch(teacher_infer, image_hw)
        if pseudo_batch["cls"].numel() == 0:
            return torch.zeros((), device=self.base.device)
        _, pseudo_loss, _ = self.base.get_assigned_targets_and_loss(student_preds, pseudo_batch)
        return pseudo_loss[0] + pseudo_loss[2]

    def _feature_kd(self, student_feats: list[torch.Tensor], teacher_feats: list[torch.Tensor]) -> torch.Tensor:
        if not student_feats or not teacher_feats:
            return torch.zeros((), device=self.base.device)

        losses = []
        for student_feat, teacher_feat in zip(student_feats, teacher_feats):
            teacher_feat = F.interpolate(
                teacher_feat,
                size=student_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            student_attention = self._attention_map(student_feat)
            teacher_attention = self._attention_map(teacher_feat)
            losses.append(F.mse_loss(student_attention, teacher_attention))
        return sum(losses) / len(losses)

    @staticmethod
    def _attention_map(feature_map: torch.Tensor) -> torch.Tensor:
        attention = feature_map.float().pow(2).mean(dim=1, keepdim=True)
        scale = attention.flatten(1).amax(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp(min=1e-6)
        return attention / scale

    @staticmethod
    def _split_level_maps(score_tensor: torch.Tensor, feature_pyramid: list[torch.Tensor]) -> list[torch.Tensor]:
        offset = 0
        maps: list[torch.Tensor] = []
        batch_size, channels, _ = score_tensor.shape
        for feat in feature_pyramid:
            height, width = feat.shape[-2:]
            count = height * width
            level_tensor = score_tensor[:, :, offset : offset + count]
            maps.append(level_tensor.view(batch_size, channels, height, width))
            offset += count
        return maps

    def _build_pseudo_batch(self, teacher_infer: torch.Tensor, image_hw: tuple[int, int]) -> dict[str, torch.Tensor]:
        height, width = image_hw
        detections = non_max_suppression(
            teacher_infer,
            conf_thres=self.pseudo_conf,
            iou_thres=self.pseudo_iou,
            max_det=self.pseudo_max_det,
            nc=self.base.nc,
        )

        batch_indices: list[torch.Tensor] = []
        classes: list[torch.Tensor] = []
        bboxes: list[torch.Tensor] = []
        for image_index, detection in enumerate(detections):
            if detection.numel() == 0:
                continue
            boxes_xywh = self._xyxy_to_normalized_xywh(detection[:, :4], width=width, height=height)
            batch_indices.append(
                torch.full((detection.shape[0],), image_index, device=self.base.device, dtype=torch.long)
            )
            classes.append(detection[:, 5:6].to(self.base.device))
            bboxes.append(boxes_xywh.to(self.base.device))

        if not classes:
            return {
                "batch_idx": torch.empty((0,), device=self.base.device, dtype=torch.long),
                "cls": torch.empty((0, 1), device=self.base.device),
                "bboxes": torch.empty((0, 4), device=self.base.device),
            }

        return {
            "batch_idx": torch.cat(batch_indices, dim=0),
            "cls": torch.cat(classes, dim=0),
            "bboxes": torch.cat(bboxes, dim=0),
        }

    @staticmethod
    def _xyxy_to_normalized_xywh(boxes: torch.Tensor, width: int, height: int) -> torch.Tensor:
        x1, y1, x2, y2 = boxes.unbind(dim=1)
        xywh = torch.stack(
            (
                ((x1 + x2) * 0.5) / width,
                ((y1 + y2) * 0.5) / height,
                (x2 - x1) / width,
                (y2 - y1) / height,
            ),
            dim=1,
        )
        return xywh.clamp_(0.0, 1.0)


class DistillationTrainer(DetectionTrainer):
    def __init__(
        self,
        teacher_weights: str | Path,
        kd_params: dict[str, float],
        pseudo_conf: float,
        pseudo_iou: float,
        pseudo_max_det: int,
        **kwargs,
    ) -> None:
        self.teacher_weights = Path(teacher_weights)
        self.kd_params = kd_params
        self.pseudo_conf = pseudo_conf
        self.pseudo_iou = pseudo_iou
        self.pseudo_max_det = pseudo_max_det
        self.teacher_model: torch.nn.Module | None = None
        super().__init__(**kwargs)

    def set_model_attributes(self):
        super().set_model_attributes()
        if self.teacher_model is None:
            self.teacher_model = YOLO(str(self.teacher_weights)).model.to(self.device)
            self.teacher_model.eval()
            self.teacher_model.requires_grad_(False)
        self.model.criterion = DetectionDistillationCriterion(
            self.model,
            self.teacher_model,
            alpha_cls=float(self.kd_params["alpha_cls"]),
            beta_box=float(self.kd_params["beta_box"]),
            gamma_feat=float(self.kd_params["gamma_feat"]),
            temperature=float(self.kd_params["temperature"]),
            pseudo_conf=self.pseudo_conf,
            pseudo_iou=self.pseudo_iou,
            pseudo_max_det=self.pseudo_max_det,
        )

    def get_validator(self):
        self.loss_names = ("box_loss", "cls_loss", "dfl_loss", "cls_kd", "box_kd", "feat_kd")
        return yolo.detect.DetectionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks,
        )
