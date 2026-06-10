import clip
import torch
import torch.nn.functional as F


MVTEC_DEFECTS = {
    "bottle": ["broken large", "broken small", "contamination", "glass crack", "shard"],
    "cable": [
        "bent wire", "cable swap", "combined", "cut inner insulation",
        "cut outer insulation", "missing cable", "missing wire", "poke insulation",
    ],
    "capsule": ["crack", "faulty imprint", "poke", "scratch", "squeeze"],
    "carpet": ["color", "cut", "hole", "metal contamination", "thread"],
    "grid": ["bent", "broken", "glue", "metal contamination", "thread"],
    "hazelnut": ["crack", "cut", "hole", "print"],
    "leather": ["color", "cut", "fold", "glue", "poke"],
    "metal_nut": ["bent", "color", "flip", "scratch"],
    "pill": ["color", "combined", "contamination", "crack", "faulty imprint", "pill type", "scratch"],
    "screw": ["manipulated front", "scratch head", "scratch neck", "thread side", "thread top"],
    "tile": ["crack", "glue strip", "gray stroke", "oil", "rough"],
    "toothbrush": ["defective bristles", "defective structure"],
    "transistor": ["bent lead", "cut lead", "damaged case", "misplaced"],
    "wood": ["color", "hole", "liquid", "scratch", "combined"],
    "zipper": ["broken teeth", "fabric border", "fabric interior", "split teeth", "rough", "squeezed"],
}


VISA_DEFECTS = {
    "candle": ["surface scratch", "deformed wax", "missing wick", "color spot"],
    "capsules": ["dent", "scratch", "crack", "wrong color", "deformed"],
    "cashew": ["broken", "color spot", "hole", "mold"],
    "chewinggum": ["scratch", "stain", "broken coating"],
    "chewing_gum": ["scratch", "stain", "broken coating"],
    "fryum": ["broken", "burnt", "hole", "cracked"],
    "macaroni1": ["broken", "color spot", "rough surface"],
    "macaroni2": ["broken", "color spot", "rough surface"],
    "pcb1": ["missing component", "solder short", "misaligned part", "cut trace", "soldering defect"],
    "pcb2": ["missing component", "solder short", "misaligned part", "cut trace", "soldering defect"],
    "pcb3": ["missing component", "solder short", "misaligned part", "cut trace", "soldering defect"],
    "pcb4": ["missing component", "solder short", "misaligned part", "cut trace", "soldering defect"],
    "pipe_fryum": ["broken", "crack", "deformed", "hole"],
}


MPDD_DEFECTS = {
    "bracket_black": [
        "surface scratch", "paint peeling", "dent", "deformation", "crack",
        "hole", "missing mounting point", "bent edge", "color spot", "corrosion",
    ],
    "bracket_brown": [
        "surface scratch", "paint damage", "dent", "deformation", "crack",
        "hole", "missing mounting point", "bent edge", "color variation", "rust spot",
    ],
    "bracket_white": [
        "surface scratch", "paint chipping", "dent", "deformation", "crack",
        "hole", "missing mounting point", "bent edge", "discoloration", "stain",
    ],
    "connector": [
        "broken part", "bent part", "missing part", "cracked surface",
        "misaligned structure", "deformed shape", "contamination", "corrosion",
        "burn mark", "damaged edge",
    ],
    "tubes": [
        "surface scratch", "dent", "deformation", "crack", "hole", "bent tube",
        "compressed region", "contamination", "color change", "damaged edge",
    ],
    "metal_plate": [
        "surface scratch", "dent", "deformation", "crack", "hole damage",
        "bent edge", "paint damage", "color spot", "contamination",
        "damaged circular hole",
    ],
}


GENERIC_DEFECTS = [
    "surface scratch", "crack", "dent", "deformation", "stain", "contamination",
    "broken region", "missing part", "color spot", "rough surface",
]


CLASS_NAME_MAP = {
    "candle": "candle",
    "capsules": "capsule",
    "cashew": "cashew nut",
    "chewinggum": "chewing gum",
    "chewing_gum": "chewing gum",
    "fryum": "fryum",
    "macaroni1": "macaroni",
    "macaroni2": "macaroni",
    "pcb1": "printed circuit board",
    "pcb2": "printed circuit board",
    "pcb3": "printed circuit board",
    "pcb4": "printed circuit board",
    "pipe_fryum": "pipe fryum",
    "bracket_black": "black metal bracket",
    "bracket_brown": "brown metal bracket",
    "bracket_white": "white metal bracket",
    "connector": "small metal connector",
    "tubes": "silver cylindrical metal tube",
    "metal_plate": "blue metal plate with a circular hole",
    "metal_nut": "metal nut",
    "toothbrush": "toothbrush",
    "transistor": "transistor",
    "bottle": "bottle",
    "cable": "cable",
    "capsule": "capsule",
    "carpet": "carpet",
    "grid": "grid",
    "hazelnut": "hazelnut",
    "leather": "leather",
    "pill": "pill",
    "screw": "screw",
    "tile": "tile",
    "wood": "wood",
    "zipper": "zipper",
}


def normalize_class_key(class_name):
    return str(class_name).lower().strip()


def class_to_prompt_name(class_name):
    class_key = normalize_class_key(class_name)
    return CLASS_NAME_MAP.get(class_key, class_key.replace("_", " "))


def get_defect_list(dataset_name, class_name):
    dataset_name = str(dataset_name).lower().strip()
    class_key = normalize_class_key(class_name)
    if dataset_name == "mvtec":
        return MVTEC_DEFECTS.get(class_key, GENERIC_DEFECTS)
    if dataset_name == "visa":
        return VISA_DEFECTS.get(class_key, GENERIC_DEFECTS)
    if dataset_name == "mpdd":
        return MPDD_DEFECTS.get(class_key, GENERIC_DEFECTS)
    if dataset_name == "btad":
        return [
            "surface defect", "structural defect", "deformation", "scratch",
            "contamination", "missing part", "broken region",
        ]
    return GENERIC_DEFECTS


def generate_three_prompts(class_name, dataset_name="mvtec"):
    """Generate object, normal-state, and abnormal-state CLIP prompt groups."""
    object_name = class_to_prompt_name(class_name)
    defects = get_defect_list(dataset_name, class_name)

    object_descriptions = [
        f"a close-up photo of a {object_name}",
        f"a cropped photo of a {object_name}",
        f"a photo of the {object_name}",
        f"the foreground object is a {object_name}",
        f"the main object is a {object_name}",
        f"a centered {object_name} object",
        f"an industrial inspection photo of a {object_name}",
        f"a manufacturing inspection image of a {object_name}",
    ]
    normal_descriptions = [
        f"a close-up photo of a normal {object_name}",
        f"a close-up photo of an intact {object_name}",
        f"a photo of a clean {object_name} without defects",
        f"a photo of an undamaged {object_name}",
        f"a photo of a flawless {object_name}",
        f"a properly manufactured {object_name}",
        f"a defect-free {object_name}",
        f"a normal {object_name} in good condition",
        f"an intact {object_name} with normal appearance",
        f"a high-quality {object_name} without abnormal regions",
    ]

    anomaly_descriptions = []
    for defect in defects:
        anomaly_descriptions.extend([
            f"a close-up photo of a defective {object_name} with {defect}",
            f"a close-up photo of a {object_name} showing {defect}",
            f"a photo of an abnormal {object_name} containing {defect}",
            f"a photo of a damaged {object_name} with visible {defect}",
            f"a faulty {object_name} with {defect}",
        ])
    anomaly_descriptions.extend([
        f"a close-up photo of a defective {object_name}",
        f"a close-up photo of a damaged {object_name}",
        f"a photo of an abnormal {object_name}",
        f"a faulty {object_name}",
        f"a damaged {object_name} with visible defects",
        f"a defective {object_name} with abnormal regions",
        f"an imperfect {object_name} with surface or structural defects",
        f"an industrial defect on a {object_name}",
    ])
    return object_descriptions, normal_descriptions, anomaly_descriptions


def encode_prompt_ensemble(texts, clip_model, device):
    tokens = clip.tokenize(texts).to(device)
    with torch.no_grad():
        features = F.normalize(clip_model.encode_text(tokens).float(), dim=-1)
        prototype = F.normalize(features.mean(dim=0, keepdim=True), dim=-1)
    return prototype


def get_text_embeddings(dataset_name, class_name, clip_model, device):
    print(f"   [Prompts] Generating Tobj / Tnor / Tabn prompts for {class_name}...")
    object_texts, normal_texts, anomaly_texts = generate_three_prompts(
        class_name=class_name,
        dataset_name=dataset_name,
    )
    return (
        encode_prompt_ensemble(object_texts, clip_model, device),
        encode_prompt_ensemble(normal_texts, clip_model, device),
        encode_prompt_ensemble(anomaly_texts, clip_model, device),
    )
