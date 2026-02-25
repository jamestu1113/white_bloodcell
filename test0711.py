from PIL import Image
from cell_detect import make_vit_model, recognize_vit
import os

import torch
import cell_UNeXt
import torchvision.transforms as transforms
import cv2
import numpy as np
import torch.nn.functional as F
import time

from tkinter import filedialog
from detect import detect, load_weight
from torch.autograd import Variable
import pickle
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from models.experimental import attempt_load

import timm

cellList = ['NRBC', 'atypic lymphocyte', 'band neutrophil', 'basophil', 'eosinophil', 'lymphoblast', 'lymphocyte', 'metamyelocyte', 'monocyte', 'myeloblast', 'myelocyte', 'neutrophil', 'promyelocyte']
# 1. 指定驗證集圖片路徑
img_path = r"E:\Blood_file\20241203\nkust_WBC_PBC_remove_82_ori\val\NRBC\20210120_391_1_0.png"
pil_img = Image.open(img_path).convert("RGB")

def make_vit_model():
    model_name = 'vit_large_patch32_224'
    model = timm.create_model(model_name, pretrained=False, num_classes=len(cellList))
    # 載入你自己訓練好的權重
    model.load_state_dict(torch.load(r'E:\VIT\best_model.pth'))
    model = model.cuda()
    model.eval()
    return model

# 2. 載入模型
model = make_vit_model()

# 3. 預測
out, pred_str = recognize_vit(pil_img, model)
print("預測結果:", out)
print("前三名:", pred_str)