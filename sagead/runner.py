import argparse
import os
import random

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from .config import (
    DATASET_PROFILE,
    apply_dataset_hparams,
    create_config,
)
from .datasets import NormalDataset, get_class_names
from .evaluation import evaluate
from .models import DualMemoryBankModel, FeatureExtractor
from .prompts import get_text_embeddings
from .sgfg import build_pseudo_anomaly_patches


METHOD_ID = "ours_sgfg_gaussian"
METHOD_NAME = "Ours (SGFG + Gaussian)"


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args(config):
    parser = argparse.ArgumentParser(
        description="Complete SAGE-AD runner with SGFG + Gaussian noise"
    )
    parser.add_argument("--data_root", default=config["DATASET_ROOT"])
    parser.add_argument(
        "--dataset",
        default=config["DATASET_NAME"],
        choices=list(DATASET_PROFILE.keys()),
    )
    parser.add_argument(
        "--category",
        default=config["CATEGORY"],
        help="Class name or 'all'.",
    )
    parser.add_argument("--shots", type=int, default=config["K_SHOT"])
    parser.add_argument("--runs", type=int, default=config["NUM_RUNS"])
    parser.add_argument("--device", default=config["DEVICE"])
    parser.add_argument("--img_size", type=int, default=config["IMG_SIZE"])
    parser.add_argument("--batch_size", type=int, default=config["BATCH_SIZE"])
    parser.add_argument("--clip_path", default=config["CLIP_PATH"])
    parser.add_argument("--wrn_path", default=config["WRN_PATH"])
    parser.add_argument("--result_root", default=config["BASE_RESULT_DIR"])
    parser.add_argument("--output_root", default=config["OUTPUT_ROOT"])
    parser.add_argument("--base_seed", type=int, default=config["BASE_SEED"])
    parser.add_argument("--save_heatmaps", action="store_true")
    return parser.parse_args()


def update_config_from_args(config, args):
    config.update({
        "DATASET_ROOT": args.data_root,
        "DATASET_NAME": args.dataset.lower(),
        "CATEGORY": args.category,
        "K_SHOT": int(args.shots),
        "NUM_RUNS": int(args.runs),
        "DEVICE": args.device,
        "IMG_SIZE": int(args.img_size),
        "BATCH_SIZE": int(args.batch_size),
        "CLIP_PATH": args.clip_path,
        "WRN_PATH": args.wrn_path,
        "BASE_RESULT_DIR": args.result_root,
        "OUTPUT_ROOT": args.output_root,
        "BASE_SEED": int(args.base_seed),
        "SAVE_HEATMAPS": bool(args.save_heatmaps),
    })


def build_transforms(config):
    image_transform = transforms.Compose([
        transforms.Resize((config["IMG_SIZE"], config["IMG_SIZE"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.481, 0.457, 0.408],
            std=[0.268, 0.261, 0.275],
        ),
    ])
    mask_transform = transforms.Compose([
        transforms.Resize(
            (config["IMG_SIZE"], config["IMG_SIZE"]),
            interpolation=transforms.InterpolationMode.NEAREST,
        ),
        transforms.ToTensor(),
    ])
    return image_transform, mask_transform


def run_class(
    config,
    class_name,
    class_seed,
    class_dir,
    image_transform,
    mask_transform,
):
    setup_seed(class_seed)
    model = FeatureExtractor(config).to(config["DEVICE"]).eval()
    object_vector, normal_vector, anomaly_vector = get_text_embeddings(
        config["DATASET_NAME"],
        class_name,
        model.clip_model,
        config["DEVICE"],
    )
    model.set_object_text(object_vector)

    train_dataset = NormalDataset(
        config["DATASET_ROOT"],
        config["DATASET_NAME"],
        class_name,
        k_shot=config["K_SHOT"],
        train=True,
        tfm=image_transform,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["BATCH_SIZE"],
        shuffle=False,
    )

    normal_features = []
    anomaly_features = []
    pseudo_info = ""
    with torch.no_grad():
        for images, _ in train_loader:
            images = images.to(config["DEVICE"])
            augmented = torch.cat([
                images,
                torch.rot90(images, 1, [2, 3]),
                torch.rot90(images, 2, [2, 3]),
                torch.rot90(images, 3, [2, 3]),
            ], dim=0)

            memory_feature, text_aligned_feature = model(augmented)
            normal_features.append(
                memory_feature.permute(0, 2, 3, 1).reshape(
                    -1,
                    memory_feature.shape[1],
                )
            )
            selected_pseudo, pseudo_info = build_pseudo_anomaly_patches(
                memory_feature,
                text_aligned_feature,
                object_vector,
                config,
            )
            anomaly_features.append(selected_pseudo)

    normal_bank = torch.cat(normal_features, dim=0)
    anomaly_bank = torch.cat(anomaly_features, dim=0)
    print(
        f"   [Bank] normal_patches={normal_bank.shape[0]} | "
        f"pseudo_patches={anomaly_bank.shape[0]} | {pseudo_info}"
    )

    memory_bank = DualMemoryBankModel(
        config["DEVICE"],
        max_size=config["MAX_BANK_SIZE"],
    )
    memory_bank.fit(normal_bank, anomaly_bank)

    test_dataset = NormalDataset(
        config["DATASET_ROOT"],
        config["DATASET_NAME"],
        class_name,
        k_shot=config["K_SHOT"],
        train=False,
        tfm=image_transform,
        mask_tfm=mask_transform,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["BATCH_SIZE"],
        shuffle=False,
    )
    metrics = evaluate(
        model,
        memory_bank,
        test_loader,
        config["DEVICE"],
        class_dir,
        normal_vector,
        anomaly_vector,
        config,
    )
    return metrics, normal_bank.shape[0], anomaly_bank.shape[0], pseudo_info


def main():
    config = create_config()
    args = parse_args(config)
    update_config_from_args(config, args)
    apply_dataset_hparams(config)

    print(f"\n[SAGE-AD Ours: SGFG + Gaussian] Dataset: {config['DATASET_NAME']}")
    print(
        f"Device: {config['DEVICE']} | {config['K_SHOT']}-Shot | "
        f"Runs: {config['NUM_RUNS']}"
    )
    print("Method: CLIP + CNN + OMFF + SGFG Gaussian + text guidance + image MaxPool")

    image_transform, mask_transform = build_transforms(config)
    root_dir = os.path.join(config["DATASET_ROOT"], config["DATASET_NAME"])
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {root_dir}. "
            "Please check --data_root and --dataset."
        )

    output_dir = os.path.join(
        config["BASE_RESULT_DIR"],
        config["OUTPUT_ROOT"],
        config["DATASET_NAME"],
        f"{config['K_SHOT']}shot",
    )
    os.makedirs(output_dir, exist_ok=True)
    class_names = get_class_names(root_dir, config["CATEGORY"])
    print(f"Classes ({len(class_names)}): {class_names}")

    run_records = []
    class_records = []
    for run_index in range(config["NUM_RUNS"]):
        run_seed = config["BASE_SEED"] + run_index * 100000
        setup_seed(run_seed)
        run_dir = os.path.join(
            output_dir,
            f"Run_{run_index}_Seed_{run_seed}",
            METHOD_ID,
        )
        os.makedirs(run_dir, exist_ok=True)
        log_path = os.path.join(run_dir, "results.txt")
        _initialize_log(log_path, config)

        print(
            f"\n{'=' * 18} Run {run_index + 1}/{config['NUM_RUNS']} | "
            f"seed={run_seed} {'=' * 18}"
        )
        run_metrics = []
        for class_index, class_name in enumerate(class_names):
            class_seed = run_seed + class_index * 1009
            class_dir = os.path.join(run_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            print(f"\n--> Processing {class_name} | class_seed={class_seed}")

            try:
                metrics, normal_count, anomaly_count, pseudo_info = run_class(
                    config,
                    class_name,
                    class_seed,
                    class_dir,
                    image_transform,
                    mask_transform,
                )
                run_metrics.append(metrics)
                _log_result(log_path, class_name, metrics)
                print(
                    f"   [Result] {METHOD_NAME} | I-AUC: {metrics[0]:.4f} | "
                    f"I-AUPR: {metrics[1]:.4f} | P-AUC: {metrics[2]:.4f} | "
                    f"P-PRO: {metrics[3]:.4f}"
                )
                class_records.append(
                    _class_record(
                        config,
                        run_index,
                        run_seed,
                        class_seed,
                        class_name,
                        metrics,
                        normal_count,
                        anomaly_count,
                        pseudo_info,
                    )
                )
            except Exception as error:
                print(f"   [Error] {class_name} failed: {error}")
                class_records.append(
                    _class_record(
                        config,
                        run_index,
                        run_seed,
                        class_seed,
                        class_name,
                        [np.nan] * 4,
                        np.nan,
                        np.nan,
                        f"ERROR: {error}",
                    )
                )
            torch.cuda.empty_cache()

        if run_metrics:
            average = np.nanmean(np.asarray(run_metrics, dtype=np.float32), axis=0)
            run_records.append(_run_record(config, run_index, run_seed, average))
            _log_result(log_path, "AVERAGE", average, separator=True)
            print(
                f"\n[Run Average] {METHOD_NAME} | I-AUC: {average[0]:.4f} | "
                f"I-AUPR: {average[1]:.4f} | P-AUC: {average[2]:.4f} | "
                f"P-PRO: {average[3]:.4f}"
            )

    export_results(config, output_dir, run_records, class_records)


def _initialize_log(log_path, config):
    with open(log_path, "w") as file:
        file.write(f"SAGE-AD | method={METHOD_NAME}\n")
        file.write(
            f"pseudo_anomaly=SGFG + Gaussian, "
            f"noise_strength={config['FN_STRENGTH']}\n"
        )
        file.write(
            f"{'Class':<20} {'I-AUROC':<10} {'I-AUPR':<10} "
            f"{'P-AUROC':<10} {'P-PRO':<10}\n"
        )
        file.write("-" * 75 + "\n")


def _log_result(log_path, class_name, metrics, separator=False):
    with open(log_path, "a") as file:
        if separator:
            file.write("-" * 75 + "\n")
        file.write(
            f"{class_name:<20} {metrics[0]:.4f}     {metrics[1]:.4f}     "
            f"{metrics[2]:.4f}     {metrics[3]:.4f}\n"
        )


def _class_record(
    config,
    run_index,
    run_seed,
    class_seed,
    class_name,
    metrics,
    normal_count,
    anomaly_count,
    pseudo_info,
):
    return {
        "dataset": config["DATASET_NAME"],
        "shot": config["K_SHOT"],
        "run_id": run_index,
        "seed": run_seed,
        "class_seed": class_seed,
        "method": METHOD_ID,
        "method_name": METHOD_NAME,
        "class": class_name,
        "I-AUROC": metrics[0],
        "I-AUPR": metrics[1],
        "P-AUROC": metrics[2],
        "P-PRO": metrics[3],
        "FN_STRENGTH": config["FN_STRENGTH"],
        "normal_patches": normal_count,
        "pseudo_patches": anomaly_count,
        "pseudo_info": pseudo_info,
    }


def _run_record(config, run_index, run_seed, metrics):
    return {
        "dataset": config["DATASET_NAME"],
        "shot": config["K_SHOT"],
        "run_id": run_index,
        "seed": run_seed,
        "method": METHOD_ID,
        "method_name": METHOD_NAME,
        "I-AUROC": metrics[0],
        "I-AUPR": metrics[1],
        "P-AUROC": metrics[2],
        "P-PRO": metrics[3],
    }


def export_results(config, output_dir, run_records, class_records):
    if not run_records:
        print("[Summary] No successful runs to export.")
        return

    run_df = pd.DataFrame(run_records)
    class_df = pd.DataFrame(class_records)
    metrics = ["I-AUROC", "I-AUPR", "P-AUROC", "P-PRO"]
    groups = ["dataset", "shot", "method", "method_name"]

    mean_df = run_df.groupby(groups, as_index=False)[metrics].mean()
    std_df = run_df.groupby(groups, as_index=False)[metrics].std().fillna(0.0)
    std_df = std_df.rename(columns={column: f"{column}_std" for column in metrics})
    summary_df = pd.merge(mean_df, std_df, on=groups, how="left")

    mean_rows = mean_df.copy()
    mean_rows["run_id"] = "MEAN"
    mean_rows["seed"] = "-"
    for column in run_df.columns:
        if column not in mean_rows.columns:
            mean_rows[column] = np.nan
    run_export_df = pd.concat(
        [run_df, mean_rows[run_df.columns]],
        ignore_index=True,
    )
    config_df = pd.DataFrame(
        [{"key": str(key), "value": str(value)} for key, value in config.items()]
    )

    prefix = (
        f"sagead_ours_sgfg_gaussian_{config['DATASET_NAME']}_"
        f"{config['K_SHOT']}shot_runs{config['NUM_RUNS']}"
    )
    excel_path = os.path.join(output_dir, f"{prefix}.xlsx")
    summary_path = os.path.join(output_dir, f"{prefix}_summary.csv")
    run_path = os.path.join(output_dir, f"{prefix}_run_summary.csv")
    class_path = os.path.join(output_dir, f"{prefix}_class_results.csv")

    with pd.ExcelWriter(excel_path) as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        run_export_df.to_excel(writer, sheet_name="run_summary", index=False)
        class_df.to_excel(writer, sheet_name="class_results", index=False)
        config_df.to_excel(writer, sheet_name="config", index=False)

    summary_df.to_csv(summary_path, index=False)
    run_export_df.to_csv(run_path, index=False)
    class_df.to_csv(class_path, index=False)

    print("\n" + "=" * 25 + " Final Summary " + "=" * 25)
    print(summary_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\n[Summary] Excel saved to: {excel_path}")
    print(f"[Summary] CSV saved to: {summary_path}")
    print(f"[Summary] Run CSV saved to: {run_path}")
    print(f"[Summary] Class CSV saved to: {class_path}")
