from copy import deepcopy

import torch


DEFAULT_CONFIG = {
    "DATASET_ROOT": "./data",
    "DATASET_NAME": "visa",
    "CLIP_PATH": "./checkpoints/ViT-L-14-336px.pt",
    "WRN_PATH": "./checkpoints/wide_resnet50_2-95faca4d.pth",
    "BASE_RESULT_DIR": "./results",
    "OUTPUT_ROOT": "SAGE_AD_ours_sgfg_gaussian",
    "K_SHOT": 2,
    "NUM_RUNS": 5,
    "IMG_SIZE": 518,
    "BATCH_SIZE": 16,
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "MAX_BANK_SIZE": 100000,
    "CATEGORY": "all",
    "BASE_SEED": 3407,
    "TEXT_WEIGHT": 0.5,
    "TEXT_TEMP": 10.0,
    "SGFG_MASK_THR": 0.5,
    "SGFG_ABNORMAL_ONLY_MASK": True,
    "ABN_BANK_MODE": "affinity_boost",
    "ABN_BANK_WEIGHT": 0.35,
    "ABN_BANK_LOG_BRANCHES": True,
    "FN_STRENGTH": 0.08,
    "ATTN_ALPHA": 0.5,
    "IMG_POOL_KERNEL": 7,
    "IMG_POOL_TOPK_RATIO": 0.005,
    "TEXT_TOPK_RATIO": 0.005,
    "IMG_SCORE_POOL_WEIGHT": 0.7,
    "IMG_SCORE_TEXT_WEIGHT": 0.3,
    "IMG_SCORE_NORM": False,
    "SAVE_HEATMAPS": False,
}


DATASET_PROFILE = {
    "mvtec": dict(normal="good", mask_suffix="_mask.png", single_class=False),
    "visa": dict(normal="ok", mask_suffix=".png", single_class=False),
    "mpdd": dict(normal="good", mask_suffix="_mask.png", single_class=False),
    "btad": dict(normal="ok", mask_suffix=None, single_class=False),
}


DATASET_HPARAMS = {
    "mvtec": dict(SGFG_MASK_THR=0.5, TEXT_WEIGHT=0.3, TEXT_TEMP=9.0),
    "visa": dict(SGFG_MASK_THR=0.45, TEXT_WEIGHT=0.6, TEXT_TEMP=10.0),
    "mpdd": dict(SGFG_MASK_THR=0.40, TEXT_WEIGHT=0.3, TEXT_TEMP=12.0),
    "btad": dict(SGFG_MASK_THR=0.6, TEXT_WEIGHT=0.15, TEXT_TEMP=8.0),
}


def create_config():
    return deepcopy(DEFAULT_CONFIG)


def apply_dataset_hparams(config):
    dataset_name = config["DATASET_NAME"]
    hparams = DATASET_HPARAMS[dataset_name]
    print(f"[HP] Applying hyperparameters for {dataset_name}:")
    for key, value in hparams.items():
        config[key] = value
        print(f"    {key} = {value}")
