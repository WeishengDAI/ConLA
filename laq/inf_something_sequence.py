"""Generate multiple delta-token pairs per video over the hand-interaction clip."""

import torch
import sys
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from PIL import Image
import numpy as np
import json
import random
from tqdm import tqdm
import os
from concurrent.futures import ThreadPoolExecutor
import threading
import argparse
from pathlib import Path
from laq_model.latent_action_quantization_dual_headV2 import LatentActionQuantization



# Parse data paths and LAQ hyperparameters.
repo_root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description='Process some integers.')
parser.add_argument('--input_file', type=str, default=str(repo_root / 'data/labels/processed.jsonl'), help='Path to the original data file.')
parser.add_argument('--clip_file', type=str, default=str(repo_root / 'data/labels/clip_video_hand.json'), help='Path to the hand-interaction clip metadata.')
parser.add_argument('--frames_dir', type=str, default=str(repo_root / 'data/something_somethingV2/frames/all_data'), help='Frame root containing video-ID folders. Output image paths are repository-relative when inside the repository; otherwise they are relative to this frame root and must be resolved against it.')
parser.add_argument('--output_file', type=str, default=str(repo_root / 'data/something/inf_something_sequence.jsonl'), help='Path to the generated JSONL file.')
parser.add_argument('--codebook_size', type=int, default=8, help='Codebook size')
parser.add_argument('--laq_checkpoint', type=str, default=str(repo_root / 'dual_split_inverse/vae/vae.100000.pt'), help='Path to the laq checkpoint')
parser.add_argument('--divider', type=int, required=False, default=1, help='Divider')
parser.add_argument('--window_size', type=int, default=30, help='Window size')
parser.add_argument('--code_seq_len', type=int, default=4, help='Window size')
parser.add_argument('--layer', type=int, default=8, help='Layer')
args = parser.parse_args()
frames_dir = Path(os.path.abspath(Path(args.frames_dir).expanduser()))


def portable_image_path(image_path):
    """Keep machine-specific frame roots out of generated metadata."""
    # Preserve repository-relative paths even when its data directory is a symlink.
    image_path = Path(os.path.abspath(image_path))
    try:
        return image_path.relative_to(repo_root).as_posix()
    except ValueError:
        return image_path.relative_to(frames_dir).as_posix()

# Sequence inference uses a large fixed batch size because it only runs in
# evaluation mode.
batch_size = 512

# Load the metadata rows that already contain instruction and vision tokens.
processed_jsonl_data = []
print("input_file", args.input_file)
with open(args.input_file, 'r') as file:
    for line in file:
        processed_jsonl_data.append(json.loads(line))
print(f"processed_jsonl_data: {len(processed_jsonl_data)}")

window_size = args.window_size
image_paths = []
id_map = []  


# clip_video_hand.json stores the hand-centric subsequence for each video.
with open(args.clip_file, 'r') as f:
    clip_info = json.load(f)


for i, elem in enumerate(processed_jsonl_data):
    vid = elem['id']
    folder = frames_dir / str(vid)
    img_list = sorted(os.listdir(folder), key=lambda x: int(x.split('.')[0][5:]))

    # Restrict the sliding window to the annotated interaction interval when
    # clip metadata is available.
    clip = clip_info.get(str(vid), None)
    if clip is None:
        first_idx, last_idx = 0, len(img_list) - 1
    else:
        first_idx = clip.get("first_hand_frame_index", 0)
        last_idx = clip.get("last_hand_frame_index", len(img_list) - 1)

    # Clamp indices so imperfect clip metadata does not crash the script.
    first_idx = max(0, min(first_idx, len(img_list) - 1))
    last_idx = max(0, min(last_idx, len(img_list) - 1))

    # If the clip is too short, emit exactly one pair from its boundaries.
    if (last_idx - first_idx) < window_size:
        first_path = os.path.join(folder, img_list[first_idx])
        second_path = os.path.join(folder, img_list[last_idx])
        image_paths.append([first_path, second_path])
        id_map.append(i)
    else:
        for t in range(first_idx, last_idx - window_size):
            first_path = os.path.join(folder, img_list[t])
            second_path = os.path.join(folder, img_list[t + window_size])
            image_paths.append([first_path, second_path])
            id_map.append(i)

print(f"Total frame pairs generated: {len(image_paths)}")

# Rebuild the LAQ model with the same hyperparameters used during training.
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

def load_image(file_paths):
    """Load the two frames associated with one sampled temporal pair."""
    img1 = Image.open(file_paths[0])
    img2 = Image.open(file_paths[1])
    return img1, img2

# Keep a shared thread pool alive so frame I/O overlaps with GPU work.
executor = ThreadPoolExecutor(max_workers=16)
lock = threading.Lock()

class AsyncImageDataset(Dataset):
    """Lazy dataset wrapper around the generated list of frame pairs."""
    def __init__(self, file_paths, transform):
        self.file_paths = file_paths
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, index):
        # Submit blocking image reads to the background pool.
        future = executor.submit(load_image, self.file_paths[index])
        img1, img2 = future.result()
        with lock:
            if self.transform:
                img1 = self.transform(img1)
                img2 = self.transform(img2)
        return torch.cat([img1.unsqueeze(1), img2.unsqueeze(1)], dim=1)

# Apply the same image preprocessing used by the training loader.
transform = T.Compose([
    T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
    T.Resize((256, 256)),
    T.ToTensor()
])

def process_data(processed_jsonl_data, laq, transform, image_paths, id_map, batch_size):
    """Run LAQ inference and yield JSONL-ready batches."""
    cnt2 = 0
    dataset = AsyncImageDataset(image_paths, transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True, prefetch_factor=2)

    for img_batch in tqdm(dataloader):
        final_list = []
        with torch.no_grad():
            index_batch = laq.inference2label(img_batch.cuda(), return_only_codebook_ids=True)

        for j, idx_global in enumerate(range(batch_size * cnt2, min(batch_size * (cnt2 + 1), len(image_paths)))):
            # id_map links the sampled frame pair back to the source metadata row.
            json_id = id_map[idx_global]
            elem_dict = {}
            elem_dict['image'] = portable_image_path(image_paths[idx_global][0])
            elem_dict['vision'] = processed_jsonl_data[json_id]['vision']
            elem_dict['instruction'] = processed_jsonl_data[json_id]['instruction']
            elem_dict['delta'] = [str(i) for i in index_batch[j].tolist()]
            elem_dict['fields'] = "[instruction],[vision],delta"
            final_list.append(elem_dict)

        cnt2 += 1
        yield final_list



output_path = Path(args.output_file).expanduser()
output_path.parent.mkdir(parents=True, exist_ok=True)

# Stream the output to disk so the full dataset never has to stay in RAM.
with open(output_path, 'w') as file:
    cnt = 0
    for entry in process_data(processed_jsonl_data, laq, transform, image_paths, id_map, batch_size):
        for elem in entry:
            file.write(json.dumps(elem) + '\n')
        cnt += 1
