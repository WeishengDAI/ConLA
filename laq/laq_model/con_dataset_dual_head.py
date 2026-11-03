"""Dataset utilities for ConLA dual-head LAQ training.

The dataset loader expects Something-Something V2 frames laid out as one
directory per video id. Each sample returns a forward frame pair, a reversed
frame pair, and the action class label for contrastive / reconstruction losses.
"""

from PIL import Image
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader as PytorchDataLoader
from torchvision import transforms as T
import os
import random
import json



def exists(val):
    """Small helper kept for API compatibility with the original codebase."""
    return val is not None


def identity(t, *args, **kwargs):
    """Return the input unchanged."""
    return t


def pair(val):
    """Normalize scalar or tuple image sizes into a 2-tuple."""
    return val if isinstance(val, tuple) else (val, val)


'''
This is the dataset class for Sthv2 dataset.
The dataset is a list of folders, each folder contains a sequence of frames.
You have to change the dataset class to fit your dataset for custom training.
'''

class ImageVideoDataset(Dataset):
    """Load frame pairs and labels for dual-head LAQ training."""
    def __init__(
        self,
        folder,
        image_size,
        offset=5,
    ):
        super().__init__()
        
        # folder contains one subdirectory per video id.
        self.folder = folder
        self.folder_list = os.listdir(folder)
        self.image_size = image_size
      
        # offset controls the temporal gap between the two selected frames.
        self.offset = offset

        # id2label.json is generated from Something-Something label templates.
        repo_root = Path(__file__).resolve().parents[2]
        id2label_path = repo_root / 'data' / 'labels' / 'id2label.json'
        with open(id2label_path, 'r') as f:
            self.id2label = json.load(f)

        # Keep image preprocessing simple: RGB conversion, resize, tensorize.
        self.transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize(image_size),
            T.ToTensor(),
        ])


    def __len__(self):
        # Each entry in folder_list corresponds to one trajectory / video id.
        return len(self.folder_list)
    
    def __getitem__(self, index):
        try :
            # When offset is a range, sample a random temporal gap.
            if isinstance(self.offset, (tuple, list)) and len(self.offset) == 2:
                offset = random.randint(self.offset[0], self.offset[1])
            else:
                offset = self.offset
            
            folder = self.folder_list[index]

            # Look up the discrete action class associated with this video id.
            label = int(self.id2label.get(folder))
            
            img_list = os.listdir(os.path.join(self.folder, folder))
            img_list = sorted(img_list, key=lambda x: int(x.split('.')[0][5:]))

            # Pick the source frame, then advance by offset for the target.
            first_frame_idx = random.randint(0, len(img_list)-2)
            first_frame_idx = min(first_frame_idx, len(img_list)-1)
            second_frame_idx = min(first_frame_idx + offset, len(img_list)-1)

            first_path = os.path.join(self.folder, folder, img_list[first_frame_idx])
            second_path = os.path.join(self.folder, folder, img_list[second_frame_idx])

            img = Image.open(first_path)
            next_img = Image.open(second_path)

            transform_img = self.transform(img).unsqueeze(1)
            next_transform_img = self.transform(next_img).unsqueeze(1)

            # Return both forward and reversed temporal orders so the model can
            # separate motion-sensitive and appearance-sensitive signals.
            cat_img = torch.cat([transform_img, next_transform_img], dim=1)
            cat_img2 = torch.cat([next_transform_img,transform_img], dim=1)
            return cat_img,cat_img2,label
        
        except :
            # Corrupted samples are skipped recursively to keep long training
            # runs alive.
            print("error", index)
            if index < self.__len__() - 1:
                return self.__getitem__(index + 1)
            else:
                return self.__getitem__(random.randint(0, self.__len__() - 1))
