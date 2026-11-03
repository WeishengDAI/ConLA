"""Infer one discrete delta-token sequence per Something-Something video."""

import argparse
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

from laq_model.latent_action_quantization_dual_headV2 import LatentActionQuantization


# Pin this script to a single visible GPU by default.
os.environ["CUDA_VISIBLE_DEVICES"] = "3"


# CLI arguments mirror the model hyperparameters plus basic file paths.
parser = argparse.ArgumentParser(description="Infer dual-head LAQ delta tokens for Something-Something V2.")
parser.add_argument("--input_file", type=str, default="data/labels/processed.jsonl")
parser.add_argument("--codebook_size", type=int, default=8)
parser.add_argument("--laq_checkpoint", type=str, default="")
parser.add_argument("--divider", type=int, default=1)
parser.add_argument("--window_size", type=int, default=30)
parser.add_argument("--code_seq_len", type=int, default=4)
parser.add_argument("--layer", type=int, default=8)
parser.add_argument("--batch_size", type=int, default=64)
args = parser.parse_args()


def load_image(file_paths):
    """Load the two frames that make up one temporal transition."""
    img1 = Image.open(file_paths[0])
    img2 = Image.open(file_paths[1])
    return img1, img2


class AsyncImageDataset(Dataset):
    """Load frame pairs asynchronously so GPU inference stays fed."""
    def __init__(self, file_paths, transform, executor, lock):
        self.file_paths = file_paths
        self.transform = transform
        self.executor = executor
        self.lock = lock

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, index):
        # Offload disk I/O to the thread pool, then tensorize inside a lock.
        future = self.executor.submit(load_image, self.file_paths[index])
        img1, img2 = future.result()
        with self.lock:
            if self.transform:
                img1 = self.transform(img1)
                img2 = self.transform(img2)
        return torch.cat([img1.unsqueeze(1), img2.unsqueeze(1)], dim=1)


def process_data(processed_jsonl_data, laq, transform, image_paths, batch_size, executor, lock):
    """Run batched inference and yield JSON-serializable result chunks."""
    dataset = AsyncImageDataset(image_paths, transform, executor, lock)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True, prefetch_factor=2)

    batch_index = 0
    for img_batch in tqdm(dataloader):
        final_list = []
        with torch.no_grad():
            index_batch = laq.inference2label(img_batch.cuda(), return_only_codebook_ids=True)
        print("Batch indices:", index_batch.shape)

        # Merge the inferred token ids back with the original metadata row.
        local_index = 0
        for idx in range(batch_size * batch_index, min(batch_size * (batch_index + 1), len(image_paths))):
            elem_dict = {}
            elem_dict["image"] = str(image_paths[idx][0])
            elem_dict["vision"] = processed_jsonl_data[idx]["vision"]
            elem_dict["instruction"] = processed_jsonl_data[idx]["instruction"]
            elem_dict["delta"] = [str(i) for i in index_batch[local_index].tolist()]
            elem_dict["fields"] = "[instruction],[vision],delta"
            final_list.append(elem_dict)
            local_index += 1
        batch_index += 1
        yield final_list


processed_jsonl_data = []
print("input_file", args.input_file)
with open(args.input_file, "r") as file:
    for line in file:
        processed_jsonl_data.append(json.loads(line))

print(f"processed_jsonl_data: {len(processed_jsonl_data)}")

# Sample one frame pair from every video entry listed in processed.jsonl.
image_paths = []
for elem in processed_jsonl_data:
    sample_id = elem["id"]
    folder = f'data/something_somethingV2/frames/all_data/{sample_id}/'

    img_list = os.listdir(folder)
    img_list = sorted(img_list, key=lambda x: int(x.split('.')[0][5:]))
    first_frame_idx = random.randint(0, len(img_list) - 1)
    first_frame_idx = min(first_frame_idx, len(img_list) - 1)
    second_frame_idx = min(first_frame_idx + args.window_size, len(img_list) - 1)

    first_path = os.path.join(folder, img_list[first_frame_idx])
    second_path = os.path.join(folder, img_list[second_frame_idx])
    image_paths.append([first_path, second_path])

print(f"image_paths: {len(image_paths)}")

# Recreate the trained LAQ model and load its checkpoint.
laq = LatentActionQuantization(
    dim=1024,
    quant_dim=32,
    codebook_size=args.codebook_size,
    image_size=256,
    patch_size=32,
    spatial_depth=args.layer,
    temporal_depth=args.layer,
    dim_head=64,
    heads=16,
    code_seq_len=args.code_seq_len,
).cuda()
laq.load(args.laq_checkpoint)

# Keep preprocessing aligned with the LAQ training setup.
transform = T.Compose(
    [
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((256, 256)),
        T.ToTensor(),
    ]
)

executor = ThreadPoolExecutor(max_workers=16)
lock = threading.Lock()

# Emit a streaming JSONL file for later ConLA latent-pretraining.
with open("data/labels/pretrain_sth.jsonl", "w") as file:
    for entry in process_data(processed_jsonl_data, laq, transform, image_paths, args.batch_size, executor, lock):
        for elem in entry:
            file.write(json.dumps(elem) + "\n")
