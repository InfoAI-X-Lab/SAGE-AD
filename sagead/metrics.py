import numpy as np
import torch
from sklearn.metrics import auc
from skimage import measure


def compute_pro(anomaly_maps, ground_truth_maps, num_thresholds=50):
    """Compute normalized pixel-level PRO AUC for FPR <= 0.3."""
    if isinstance(anomaly_maps, torch.Tensor):
        anomaly_maps = anomaly_maps.cpu().numpy()
    if isinstance(ground_truth_maps, torch.Tensor):
        ground_truth_maps = ground_truth_maps.cpu().numpy()

    anomaly_maps = anomaly_maps.astype(np.float32)
    ground_truth_maps = ground_truth_maps.astype(np.float32)
    anomaly_maps = (anomaly_maps - anomaly_maps.min()) / (
        anomaly_maps.max() - anomaly_maps.min() + 1e-6
    )

    gt_binary = ground_truth_maps > 0.5
    labeled_regions = []
    total_regions = 0
    for index in range(gt_binary.shape[0]):
        labeled_gt, region_count = measure.label(
            gt_binary[index],
            return_num=True,
            connectivity=2,
        )
        labeled_regions.append((labeled_gt, region_count))
        total_regions += region_count

    if total_regions == 0:
        return 1.0

    total_normal_pixels = np.sum(~gt_binary)
    pros = []
    fprs = []
    for threshold in np.linspace(0, 1, num_thresholds):
        binary_prediction = anomaly_maps > threshold
        pro_sum = 0.0
        region_count = 0
        false_positive = 0

        for index in range(gt_binary.shape[0]):
            labeled_gt, image_region_count = labeled_regions[index]
            for region_index in range(1, image_region_count + 1):
                region_mask = labeled_gt == region_index
                intersection = np.sum(binary_prediction[index] & region_mask)
                pro_sum += intersection / (np.sum(region_mask) + 1e-6)
                region_count += 1
            false_positive += np.sum(binary_prediction[index] & (~gt_binary[index]))

        pros.append(pro_sum / max(region_count, 1))
        fprs.append(false_positive / (total_normal_pixels + 1e-6))

    fprs = np.asarray(fprs)
    pros = np.asarray(pros)
    order = np.argsort(fprs)
    fprs = fprs[order]
    pros = pros[order]

    target_fpr = 0.3
    valid = fprs <= target_fpr
    valid_fprs = fprs[valid]
    valid_pros = pros[valid]
    if len(valid_fprs) == 0:
        return 0.0
    if valid_fprs[-1] < target_fpr:
        valid_fprs = np.append(valid_fprs, target_fpr)
        valid_pros = np.append(valid_pros, valid_pros[-1])
    return auc(valid_fprs, valid_pros) / target_fpr


def denormalize_image(image_tensor):
    mean = torch.tensor(
        [0.481, 0.457, 0.408],
        device=image_tensor.device,
    ).view(3, 1, 1)
    std = torch.tensor(
        [0.268, 0.261, 0.275],
        device=image_tensor.device,
    ).view(3, 1, 1)
    image = torch.clamp(image_tensor * std + mean, 0, 1)
    return image.permute(1, 2, 0).detach().cpu().numpy()


def topk_mean_np(maps, ratio=0.005):
    maps = np.asarray(maps, dtype=np.float32)
    flat = maps.reshape(maps.shape[0], -1)
    k = max(1, int(flat.shape[1] * float(ratio)))
    return np.partition(flat, -k, axis=1)[:, -k:].mean(axis=1)


def robust_zscore_np(values):
    values = np.asarray(values, dtype=np.float32)
    median = np.median(values)
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    if iqr < 1e-8:
        std = np.std(values)
        if std < 1e-8:
            return np.zeros_like(values, dtype=np.float32)
        return (values - np.mean(values)) / (std + 1e-6)
    return (values - median) / (iqr + 1e-6)
