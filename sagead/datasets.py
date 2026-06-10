import os
import random
from glob import glob

from PIL import Image
from torch.utils.data import Dataset

from .config import DATASET_PROFILE


class NormalDataset(Dataset):
    def __init__(self, root, name, cls, k_shot, train, tfm, mask_tfm=None):
        self.profile = DATASET_PROFILE[name]
        self.train = train
        self.tfm = tfm
        self.mask_tfm = mask_tfm
        self.normal = self.profile["normal"]
        self.single = self.profile["single_class"]
        self.mask_suffix = self.profile["mask_suffix"]
        self.root = root
        self.name = name
        self.cls = cls

        if train:
            if self.single:
                base = os.path.join(root, name, "train", self.normal)
            else:
                base = os.path.join(root, name, cls, "train", self.normal)
            images = sorted(glob(os.path.join(base, "*")))
            self.imgs = random.sample(images, k_shot)
        elif self.single:
            self.imgs = glob(os.path.join(root, name, "test", "*", "*"))
        else:
            self.imgs = glob(os.path.join(root, name, cls, "test", "*", "*"))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, index):
        path = self.imgs[index]
        image = Image.open(path).convert("RGB")
        image_tensor = self.tfm(image)

        if self.train:
            return image_tensor, path

        defect = os.path.basename(os.path.dirname(path))
        label = 0 if defect == self.normal else 1
        mask = self._load_mask(path, image, defect, label)
        return image_tensor, self.mask_tfm(mask), label, path

    def _load_mask(self, path, image, defect, label):
        if label == 0:
            return Image.new("L", image.size, 0)

        base = os.path.splitext(os.path.basename(path))[0]
        gt_dir = os.path.join(self.root, self.name, self.cls, "ground_truth", defect)

        if self.mask_suffix is not None:
            mask_path = os.path.join(gt_dir, base + self.mask_suffix)
            if os.path.exists(mask_path):
                return Image.open(mask_path).convert("L")
        else:
            for extension in [".bmp", ".png", ".jpg"]:
                mask_path = os.path.join(gt_dir, base + extension)
                if os.path.exists(mask_path):
                    return Image.open(mask_path).convert("L")

        print(f"[Warning] GT not found for {path}")
        return Image.new("L", image.size, 0)


def get_class_names(root_dir, category):
    if category and str(category).lower() != "all":
        return [category]
    return sorted(
        name
        for name in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, name))
    )
