import csv
import os
from glob import glob
from PIL import Image
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from configs.config import (
    DS1_ORIGINAL_BENIGN, DS1_ORIGINAL_MALIGNANT,
    DS2_TRAINING, DS2_VALIDATION, DS2_TESTING, DS2_MANIFEST,
    DS2_CLASSES, MALIGNANT_SUBTYPES, MALIGNANT_SUBTYPES_CLINICAL,
)


class OralPathologyDataset(Dataset):
    """Union Dataset for Dual-Head Multi-Task Learning."""
    def __init__(self, image_paths, labels_binary, labels_subtype, transform=None):
        self.image_paths = image_paths
        self.labels_binary = labels_binary
        self.labels_subtype = labels_subtype
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        with Image.open(img_path) as im:
            image = im.convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, self.labels_binary[idx], self.labels_subtype[idx]


def get_image_files(folder):
    if not os.path.exists(folder):
        return []
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif', '*.tiff']
    files = []
    for ext in extensions:
        files.extend(glob(os.path.join(folder, ext)))
        files.extend(glob(os.path.join(folder, ext.upper())))
    return sorted(set(files))


def load_dataset1_split(split='train', test_size=0.10, val_size=0.10, random_state=42):
    """Fixed stratified 80/10/10 split of DS1 (257 train, 33 val, 33 test)."""
    benign_paths = get_image_files(DS1_ORIGINAL_BENIGN)
    malignant_paths = get_image_files(DS1_ORIGINAL_MALIGNANT)
    all_paths = benign_paths + malignant_paths
    all_binary = [0] * len(benign_paths) + [1] * len(malignant_paths)
    all_subtype = [-1] * len(all_paths)

    temp_paths, test_paths, temp_bin, test_bin, temp_sub, test_sub = train_test_split(
        all_paths, all_binary, all_subtype,
        test_size=test_size, random_state=random_state, stratify=all_binary,
    )
    val_size_adj = val_size / (1 - test_size)
    train_paths, val_paths, train_bin, val_bin, train_sub, val_sub = train_test_split(
        temp_paths, temp_bin, temp_sub,
        test_size=val_size_adj, random_state=random_state, stratify=temp_bin,
    )

    if split == 'train':
        return train_paths, train_bin, train_sub
    elif split == 'val':
        return val_paths, val_bin, val_sub
    else:
        return test_paths, test_bin, test_sub


def load_dataset2_split(split='train', clinical_mapping=False):
    """
    Load the NEW leak-free Dataset 2 Augmented 60-20-20 directly from its
    pre-made cluster-isolated Training / Validation / Testing folders.
    NO merging and NO re-splitting is performed.
    """
    split_map = {
        'train': DS2_TRAINING,
        'val': DS2_VALIDATION,
        'test': DS2_TESTING,
    }
    if split not in split_map:
        raise ValueError(f"Unknown split: {split!r}")

    base_path = split_map[split]
    pos_classes = MALIGNANT_SUBTYPES_CLINICAL if clinical_mapping else MALIGNANT_SUBTYPES

    image_paths, labels_binary, labels_subtype = [], [], []
    for idx, subtype in enumerate(DS2_CLASSES):
        subtype_path = os.path.join(base_path, subtype)
        imgs = get_image_files(subtype_path)
        image_paths.extend(imgs)
        labels_subtype.extend([idx] * len(imgs))
        labels_binary.extend([1 if subtype in pos_classes else 0] * len(imgs))

    return image_paths, labels_binary, labels_subtype


def verify_leak_free_ds2():
    """Verify zero cluster/source/hash overlap across Training, Validation, Testing."""
    clusters = {'Training': set(), 'Validation': set(), 'Testing': set()}
    sources = {'Training': set(), 'Validation': set(), 'Testing': set()}
    hashes = {'Training': set(), 'Validation': set(), 'Testing': set()}
    counts = {'Training': 0, 'Validation': 0, 'Testing': 0}
    orig_counts = {'Training': 0, 'Validation': 0, 'Testing': 0}

    with open(DS2_MANIFEST, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            s = r['split']
            counts[s] += 1
            if r['kind'] == 'original':
                orig_counts[s] += 1
            clusters[s].add(r['cluster_id'])
            sources[s].add(r['source_sha256'])
            hashes[s].add(r['output_sha256'])

    for a, b in [('Training', 'Validation'), ('Training', 'Testing'), ('Validation', 'Testing')]:
        assert not (clusters[a] & clusters[b]), f"Cluster leak between {a} and {b}"
        assert not (sources[a] & sources[b]), f"Source SHA256 leak between {a} and {b}"
        assert not (hashes[a] & hashes[b]), f"Output SHA256 leak between {a} and {b}"

    return {
        'counts': counts,
        'orig_counts': orig_counts,
        'clusters': {k: len(v) for k, v in clusters.items()},
        'leak_free_verified': True,
    }
