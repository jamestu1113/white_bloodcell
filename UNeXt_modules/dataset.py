import os
import cv2
import numpy as np
import torch
import torch.utils.data

class Dataset(torch.utils.data.Dataset):
    def __init__(self, img_ids, img_dir, mask_dir, img_ext, mask_ext, transform=None):
        """
        Args:
            img_ids (list): Image ids.
            img_dir: Image file directory.
            mask_dir: Mask file directory.
            img_ext (str): Image file extension.
            mask_ext (str): Mask file extension.
            transform (Compose, optional): Compose transforms of albumentations. Defaults to None.
        
        Note:
            Make sure to put the files as the following structure:
            <dataset name>
            ├── images
            |   ├── 0a7e06.jpg
            │   ├── 0aab0a.jpg
            │   ├── 0b1761.jpg
            │   ├── ...
            |
            └── masks
                ├── 0a7e06.png
                ├── 0aab0a.png
                ├── 0b1761.png
                └── ...
        """
        self.img_ids = img_ids
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.transform = transform

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        
        img = cv2.imread(os.path.join(self.img_dir, img_id + self.img_ext))

        mask = []
        mask.append(cv2.imread(os.path.join(self.mask_dir,
                    img_id + self.mask_ext), cv2.IMREAD_GRAYSCALE)[..., None])
        mask = np.dstack(mask)

        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']
        
        img = img.astype('float32') / 255
        img = img.transpose(2, 0, 1)
        mask = mask.astype('float32') / 255
        mask = mask.transpose(2, 0, 1)
        
        return img, mask, {'img_id': img_id}

class Predict_dataset(torch.utils.data.Dataset):
    def __init__(self, frame, transform=None):
        """
        Args:
            frame: 视频帧
            transform (Compose, optional): Compose transforms of albumentations. Defaults to None.
        """
        self.frame = frame
        self.transform = transform

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        img = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            augmented = self.transform(image=img)
            img = augmented['image']
        
        img = img.astype('float32') / 255
        img = img.transpose(2, 0, 1) #H, W, C to C, H, W
        
        return img, {}
    


class Predict_dataset_be(torch.utils.data.Dataset):
    def __init__(self, img_path, transform=None):
        """
        Args:
            img_path (list): Image path.
            transform (Compose, optional): Compose transforms of albumentations. Defaults to None.
        
        Note:
            Make sure to put the files as the following structure:
            <dataset name>
            └── images
                ├── 0a7e06.jpg
                ├── 0aab0a.jpg
                ├── 0b1761.jpg
                └── ...
        """
        self.img_path = img_path
        self.transform = transform

    def __len__(self):
        # return len(self.img_path)
        return 1

    def __getitem__(self, idx):
        img_id = self.img_path.split("\\")[-1].split(".")[0]
        
        img = cv2.imread(self.img_path)

        if self.transform is not None:
            augmented = self.transform(image=img)
            img = augmented['image']
        
        img = img.astype('float32') / 255
        img = img.transpose(2, 0, 1) #H, W, C to C, H, W
        
        return img, {'img_id': img_id}



class Predict_dataset_test(torch.utils.data.Dataset):
    def __init__(self, frame, transform=None):
        self.frame = frame
        self.transform = transform

    def __len__(self):
        # return len(self.img_path)
        return 1

    def __getitem__(self, idx):
        #img = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
        img = self.frame
        if self.transform is not None:
            augmented = self.transform(image=img)
            img = augmented['image']
        
        img = img.astype('float32') / 255
        img = img.transpose(2, 0, 1) #H, W, C to C, H, W
        
        return img, {}
