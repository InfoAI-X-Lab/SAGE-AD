import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from .metrics import compute_pro, denormalize_image, robust_zscore_np, topk_mean_np


def evaluate(
    model,
    memory_bank,
    test_loader,
    device,
    save_dir,
    normal_text_vector,
    anomaly_text_vector,
    config,
):
    """Evaluate image- and pixel-level anomaly detection metrics."""
    heatmap_dir = os.path.join(save_dir, "heatmaps")
    os.makedirs(heatmap_dir, exist_ok=True)

    normal_text_vector = normal_text_vector.view(1, -1, 1, 1).to(device)
    anomaly_text_vector = anomaly_text_vector.view(1, -1, 1, 1).to(device)

    image_pool_scores = []
    image_text_scores = []
    image_labels = []
    normal_pool_debug = []
    dual_pool_debug = []
    anomaly_affinity_debug = []
    pixel_predictions = []
    pixel_ground_truth = []
    pro_predictions = []
    pro_ground_truth = []

    def max_pool(score_map):
        kernel = int(config.get("IMG_POOL_KERNEL", 7))
        if kernel % 2 == 0:
            kernel += 1
        kernel = max(1, kernel)
        return F.max_pool2d(
            score_map,
            kernel_size=kernel,
            stride=1,
            padding=kernel // 2,
        )

    for images, masks, is_anomaly, paths in tqdm(
        test_loader,
        desc="   [Eval] Testing",
        leave=False,
    ):
        images = images.to(device)
        masks_np = masks.cpu().numpy() > 0.5

        with torch.no_grad():
            memory_features, text_aligned_features = model(images)
            normal_distance, anomaly_distance = memory_bank.predict_both(
                memory_features
            )
            normal_map = F.interpolate(
                normal_distance,
                size=images.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            anomaly_distance_map = F.interpolate(
                anomaly_distance,
                size=images.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            anomaly_affinity_map = torch.clamp(
                1.0 - anomaly_distance_map,
                min=0.0,
            )

            anomaly_weight = float(config.get("ABN_BANK_WEIGHT", 0.35))
            if config.get("ABN_BANK_MODE", "affinity_boost") == "margin":
                dual_map = normal_map + anomaly_weight * (
                    normal_map - anomaly_distance_map
                )
            else:
                dual_map = normal_map + anomaly_weight * anomaly_affinity_map

            normal_similarity = torch.sum(
                text_aligned_features * normal_text_vector,
                dim=1,
                keepdim=True,
            )
            anomaly_similarity = torch.sum(
                text_aligned_features * anomaly_text_vector,
                dim=1,
                keepdim=True,
            )
            text_map = F.interpolate(
                anomaly_similarity - normal_similarity,
                size=images.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            text_probability = torch.sigmoid(text_map * config["TEXT_TEMP"])
            text_multiplier = 1.0 + config["TEXT_WEIGHT"] * text_probability

            pixel_map = normal_map * text_multiplier
            image_map = dual_map * text_multiplier
            anomaly_map_np = pixel_map.squeeze(1).cpu().numpy()

            pooled_final_np = max_pool(image_map).squeeze(1).cpu().numpy()
            pooled_normal_np = max_pool(
                normal_map * text_multiplier
            ).squeeze(1).cpu().numpy()
            pooled_dual_np = max_pool(
                dual_map * text_multiplier
            ).squeeze(1).cpu().numpy()
            text_probability_np = text_probability.squeeze(1).cpu().numpy()
            anomaly_affinity_np = anomaly_affinity_map.squeeze(1).cpu().numpy()

            for batch_index in range(anomaly_map_np.shape[0]):
                smooth_map = scipy.ndimage.gaussian_filter(
                    anomaly_map_np[batch_index],
                    sigma=2,
                )
                anomaly_map_np[batch_index] = smooth_map
                if config["SAVE_HEATMAPS"] and is_anomaly[batch_index].item() == 1:
                    _save_heatmap(
                        images[batch_index],
                        smooth_map,
                        paths[batch_index],
                        heatmap_dir,
                    )

        image_pool_scores.extend(
            topk_mean_np(
                pooled_final_np,
                ratio=config.get("IMG_POOL_TOPK_RATIO", 0.005),
            )
        )
        image_text_scores.extend(
            topk_mean_np(
                text_probability_np,
                ratio=config.get("TEXT_TOPK_RATIO", 0.005),
            )
        )
        if config.get("ABN_BANK_LOG_BRANCHES", True):
            normal_pool_debug.extend(
                topk_mean_np(
                    pooled_normal_np,
                    ratio=config.get("IMG_POOL_TOPK_RATIO", 0.005),
                )
            )
            dual_pool_debug.extend(
                topk_mean_np(
                    pooled_dual_np,
                    ratio=config.get("IMG_POOL_TOPK_RATIO", 0.005),
                )
            )
            anomaly_affinity_debug.extend(
                topk_mean_np(
                    anomaly_affinity_np,
                    ratio=config.get("IMG_POOL_TOPK_RATIO", 0.005),
                )
            )

        image_labels.extend(is_anomaly.numpy())
        pixel_predictions.extend(anomaly_map_np.flatten())
        pixel_ground_truth.extend(masks_np.flatten())
        pro_predictions.append(anomaly_map_np)
        pro_ground_truth.append(masks_np.squeeze(1))

    image_pool_scores = np.asarray(image_pool_scores, dtype=np.float32)
    image_text_scores = np.asarray(image_text_scores, dtype=np.float32)
    if config.get("IMG_SCORE_NORM", False):
        image_pool_scores = robust_zscore_np(image_pool_scores)
        image_text_scores = robust_zscore_np(image_text_scores)

    image_scores = (
        config.get("IMG_SCORE_POOL_WEIGHT", 0.7) * image_pool_scores
        + config.get("IMG_SCORE_TEXT_WEIGHT", 0.3) * image_text_scores
    )
    _log_branch_auc(
        image_labels,
        normal_pool_debug,
        dual_pool_debug,
        anomaly_affinity_debug,
        config,
    )

    return (
        roc_auc_score(image_labels, image_scores),
        average_precision_score(image_labels, image_scores),
        roc_auc_score(pixel_ground_truth, pixel_predictions),
        compute_pro(
            np.concatenate(pro_predictions, axis=0),
            np.concatenate(pro_ground_truth, axis=0),
        ),
    )


def _save_heatmap(image, anomaly_map, path, heatmap_dir):
    defect_name = os.path.basename(os.path.dirname(path))
    base_name = os.path.splitext(os.path.basename(path))[0]
    filename = f"{defect_name}_{base_name}.png"

    value_min = np.percentile(anomaly_map, 90)
    value_max = np.percentile(anomaly_map, 99.7)
    visible_map = np.clip(
        (anomaly_map - value_min) / (value_max - value_min + 1e-8),
        0,
        1,
    )
    visible_map = visible_map ** 2
    visible_map[visible_map < 0.15] = 0.0

    rgb_image = denormalize_image(image)
    heatmap_color = plt.get_cmap("jet")(visible_map)[..., :3]
    overlay = np.clip(0.55 * rgb_image + 0.45 * heatmap_color, 0, 1)
    plt.figure(figsize=(5, 5), dpi=100)
    plt.imshow(overlay)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(
        os.path.join(heatmap_dir, filename),
        format="png",
        bbox_inches="tight",
        pad_inches=0,
        dpi=100,
    )
    plt.close()


def _log_branch_auc(labels, normal_scores, dual_scores, affinity_scores, config):
    if not config.get("ABN_BANK_LOG_BRANCHES", True):
        return
    try:
        labels = np.asarray(labels, dtype=np.int32)
        print(
            "   [ImgBranch AUC] "
            f"normal_pool={roc_auc_score(labels, np.asarray(normal_scores)):.4f} | "
            f"dual_pool={roc_auc_score(labels, np.asarray(dual_scores)):.4f} | "
            f"abn_affinity={roc_auc_score(labels, np.asarray(affinity_scores)):.4f}"
        )
    except Exception as error:
        print(f"   [ImgBranch AUC] skipped: {error}")
