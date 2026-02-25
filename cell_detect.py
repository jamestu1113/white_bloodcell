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

transformation1 = transforms.Compose([
                transforms.Resize(224),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # range [0, 255] -> [0.0,1.0]
                ])


def unext(image):
    return cell_UNeXt.unext(image, u_model, u_config)


def read_image(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    p = np.percentile(img, 90)
    return np.clip(img * 255.0 / p, 0, 255).astype(np.uint8)




def getCamera():
    # 選項 0: 攝影鏡頭
    # 選項 1: 影片
    # 選項 2: 選擇指定影片
    # 選項 3: 圖片
    num = 1
    if(num == 0):
        cap = cv2.VideoCapture(0)

    elif(num == 1):
        
        cap = cv2.VideoCapture(r"E:\white_bloodcell\yolov7_ReadAndSay\yolov7_realGan\20240329\video\20230625-test.avi")
        # cap = cv2.VideoCapture(r"WIN_20230213_17_15_11_Pro.mp4")
        # cap = cv2.VideoCapture(r"\\203.64.95.166\cvlabNAS2\111-Student\F111151101\Dataset\Leukocyte\Video\20240920\202409201538_2.avi")
        # cap = cv2.VideoCapture(r"D:\game\NKUST\LAB\DataSet\Leukocyte\Video\20240329\Original\10.avi")

    elif(num == 2):
        video_path = filedialog.askopenfilename(title=u"選擇文件", initialdir=("/"))
        if video_path == '':
            cap = ''
        else:
            cap = cv2.VideoCapture(video_path)

    elif(num == 3):     
        cap = r"E:\white_bloodcell\yolov7_ReadAndSay\yolov7_realGan\20240329\data\cell\picture9_lyblast.jpg"
        # cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture10_neutr.jpg"
        #cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture20_band.jpg"
        # cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture24_eos.jpg"
        ##cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture67_myblast.jpg"
        ##cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture69_atypic.jpg"        
        ##cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture70_ly.jpg"
        ##cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture78_bas.jpg"
        # cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture81_pro.jpg"
        ##cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture94_mono.jpg"
        # cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture130_meta.jpg"
        # cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture210_my.jpg"
        # cap = r"E:\yolov7_realGan\yolov7_realGan\20240329\data\cell\picture538_NRBC.jpg"    

    return cap, num

        
def transform(original, target, value):
    return int((target/original)*value)


#根據細胞在畫面中的位置，回傳相對方位
def get_relative_position(cell_x, cell_y, img_width, img_height):
    horizontal_pos = "左側" if cell_x < img_width / 3 else "右側" if cell_x > 2 * img_width / 3 else "中央"
    vertical_pos = "上方" if cell_y < img_height / 3 else "下方" if cell_y > 2 * img_height / 3 else "中央"
    if f"{vertical_pos}{horizontal_pos}" == "中央中央":
        return "中央"
    return f"{vertical_pos}{horizontal_pos}"



def yolo_detect(image):
    # v7
    original_height, original_width, _ = image.shape
    image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
    detect_box = detect(image, yolo_model)

    deleted_small_cell = []
    for cell in detect_box:
        if ((cell[2]-cell[0])*(cell[3]-cell[1])) > delete_cell_threshold:
            deleted_small_cell.append(cell)

    image_height, image_width, channel = image.shape
    image_center_x = image_width / 2
    image_center_y = image_height / 2

    # 每個框彼此算IOU，為了濾掉yolo框到裡面重疊的細胞核
    new_detect_box = []
    for i, cell1 in enumerate(deleted_small_cell[:-1]):
        for cell2 in deleted_small_cell[i+1:]:
            iou = get_iou(cell1, cell2)
            if iou < 0.15:
                cell1_w = cell1[2] - cell1[0]
                cell1_h = cell1[3] - cell1[1]
                cell2_w = cell2[2] - cell2[0]
                cell2_h = cell2[3] - cell2[1]
                cell1_area = cell1_w * cell1_h
                cell2_area = cell2_w * cell2_h
                if cell1_area > cell2_area:
                    new_detect_box.append(cell1)
                else:
                    new_detect_box.append(cell2)    
    yolo_cuts = []
    center = []
    white_bloodcell = []  # 用來儲存所有血球的資訊
    closest_distance = 99999
    if len(deleted_small_cell) != 0:
        for cell in deleted_small_cell:
            left = transform(640, original_width, int(cell[0]))
            right = transform(640, original_width, int(cell[2]))
            top = transform(480, original_height, int(cell[1]))
            bottom = transform(480, original_height, int(cell[3]))
            cell_x = int((cell[0]+cell[2])/2)
            cell_y = int((cell[1]+cell[3])/2)

            # 找出最靠近中心的血球，可能為空
            cell_center_distance = ((cell_x - image_center_x)**2 + (cell_y - image_center_y)**2)**0.5
            relative_position = get_relative_position(cell_x, cell_y, 640, 480)

            if ((cell[2] - cell[0]) * (cell[3] - cell[1])) > delete_cell_threshold: #排除過小的細胞
                # 把每個細胞的資訊加進列表
                white_bloodcell.append({
                    "type": " ",  # 預留欄位來標註細胞類型
                    "box": (left, top, right, bottom),
                    "position": relative_position
                })

            # white_bloodcell.append({
            #         "type": " ",  # 預留欄位來標註細胞類型
            #         "box": (left, top, right, bottom),
            #         "position": relative_position
            #     })

            # 是否在threshold裡，是的話再確認center內是否已有血球，否則為其他血球(不在辨識範圍內)
            # 若center內已有血球，則再進行比較誰距離中心較近
            if cell_center_distance < threshold_distance:
                if len(center) == 0:
                    closest_distance = cell_center_distance
                    center.append([left, right, top, bottom])
                else:
                    if cell_center_distance < closest_distance:
                        closest_distance = cell_center_distance
                        yolo_cuts.append(center[0])
                        center = []
                        center.append([left, right, top, bottom])
                    else:
                        yolo_cuts.append([left, right, top, bottom])

            else:
                yolo_cuts.append([left, right, top, bottom])
                
    return np.array(center), np.array(yolo_cuts), white_bloodcell


def get_iou(yolo_box, ground_truth):
    iou_x = max(yolo_box[0], ground_truth[0]) # x
    iou_y = max(yolo_box[1], ground_truth[1]) # y
    iou_w = min(yolo_box[2], ground_truth[2]) - iou_x # w
    iou_w = max(iou_w, 0)
    iou_h = min(yolo_box[3], ground_truth[3]) - iou_y # h
    iou_h = max(iou_h, 0)

    iou_area = iou_w * iou_h
    yolo_area = (yolo_box[2]-yolo_box[0]) * (yolo_box[3]-yolo_box[1])
    truth_area = (ground_truth[2]-ground_truth[0]) * (ground_truth[3]-ground_truth[1])
    all_area = yolo_area + truth_area - iou_area

    return max(iou_area/all_area, 0)


def rectangle_cell(image, yolo_cuts, center):
    height = image.shape[0]
    width = image.shape[1]
    threshold_left = int(width / 2 - threshold_distance)
    threshold_top = int(height / 2 - threshold_distance)
    threshold_right = int(width / 2 + threshold_distance)
    threshold_bottom = int(height / 2 + threshold_distance)

    image = cv2.rectangle(image, (threshold_left,threshold_top), (threshold_right,threshold_bottom), (255,211,6), 4)

    # 用白線框出血球
    for i in yolo_cuts:
        left,right,top,bottom = i
        image = cv2.rectangle(image, (left,top), (right,bottom), (255,255,255), 2)
    
    # 用紅線框出要辨識的血球
    for i in center:
        left,right,top,bottom = i
        image = cv2.rectangle(image, (left,top), (right,bottom), (255,0,0), 2)

    return image


def make_model():
    # model_name = r'model_data\resnet50_0811_cell_best.pkl'
    # model_name = r'model_data\3Channel\nkust_WBC_PBC_remove_82_CN_ori_RealESRGAN_animvideo_3Channel_final\resnet.pkl'
    # model_name = r'ResNet_TripletLoss\ResNet_model.pkl' #學長
    model_name = r'E:\white_bloodcell\yolov7_ReadAndSay\yolov7_realGan\20240329\ResNet_TripletLoss\ResNet_model.pkll'

    model = torch.load(model_name)
    model = model.cuda()
    model = model.eval()    # 测试时使用.eval()将参数固定住，训练时使用.train()参数能得到更新
    
    return model



def recognize(pil_img, model):
    tensor = transformation1(pil_img)                 # 将图片转化成tensor
    tensor = torch.unsqueeze(tensor, dim=0).float()  # 张量维度扩充到4，也就是模拟batch输入，shape是[1, 3, 224, 224]
    tensor = Variable(tensor, requires_grad=False)
    tensor = tensor.cuda()
    prediction = model(tensor)
    values, indices = torch.max(prediction, dim=1)
    out = indices.item()

    prediction = prediction.squeeze(0).softmax(0)
    sorted, inx = torch.sort(prediction, descending=True) #排名排序
    pred_str = []
    for i in range(3):
        score = (prediction[inx[i].item()].item()) * 100
        name = str(cellList[inx[i].item()])
        pred_str.append(f"{inx[i]} {score:.1f}% {name}")

    #回傳最高和高至低排序字
    # print(out, pred_str) #
    return out, pred_str      



def count_sec():
    global already_recognize
    already_recognize = True
    # print("already_recognize:", already_recognize)
    time.sleep(10)
    already_recognize = False
    # print("already_recognize:", already_recognize)
    return


#---------------------------Start---------------------------

# 是否支援 GPU，否則使用 CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 統一圖片大小
image_size = 64

# 血球閥值
delete_cell_threshold = 7 * 7

# 是否在threshold裡，是的話再確認center內是否已有血球，否則為其他血球(不在辨識範圍內)
threshold_distance = 100

#---------------------------標籤名稱
# 分類 13 種
# cellList = ['atypic lymphocyte', 'band neutrophil', 'basophil', 'eosinophil',
#             'lymphoblast', 'lymphocyte', 'metamyelocyte', 'monocyte', 'myeloblast',
#             'myelocyte', 'neutrophil', 'NRBC', 'promyelocyte']

cellList =['NRBC', 'atypic lymphocyte', 'band neutrophil', 'basophil', 
 'eosinophil', 'lymphoblast', 'lymphocyte',
  'metamyelocyte', 'monocyte', 'myeloblast', 'myelocyte', 'neutrophil', 'promyelocyte']

# 標籤名稱，潔美學姐要求的順序，分類 13 種
cellList_new = ['band neutrophil', 'neutrophil', 'lymphocyte', 'monocyte', 'eosinophil', 
                'basophil', 'metamyelocyte', 'myelocyte', 'promyelocyte', 'atypic lymphocyte', 
                'NRBC', 'myeloblast', 'lymphoblast']



#---------------------------預處理
transformation = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(image_size),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # range [0, 255] -> [0.0,1.0]
])



#---------------------------載入模型
# yolo 模型
# yolo_model = load_weight(r"model_data\best.pt")
yolo_model = attempt_load(r"model_data\best.pt", map_location=device)
yolo_model.to(device)
# print("device", next(yolo_model.model.parameters()).device)
# 去背模型
u_model, u_config = cell_UNeXt.unext_init()





#-------------------------------TripletLoss------------------------------------

def load_KnnModel():
    with open(r'ResNet_TripletLoss\KNN_model.pkl', 'rb') as f:
        clf_loaded = pickle.load(f)
    return clf_loaded

def recognize_vit(pil_img, model):
    transformation_vit = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    tensor = transformation_vit(pil_img)
    tensor = torch.unsqueeze(tensor, dim=0).float()
    tensor = tensor.cuda()
    with torch.no_grad():
        prediction = model(tensor)
        prediction = prediction.squeeze(0)
        prediction = prediction.softmax(0)  # 只做一次 softmax
        # print("Softmax output:", prediction.cpu().numpy())
        values, indices = torch.max(prediction, dim=0)
        out = indices.item()
        sorted_probs, inx = torch.sort(prediction, descending=True)
        pred_str = []
        for i in range(3):
            idx = inx[i].item()
            score = prediction[idx].item() * 100
            name = cellList[idx]
            pred_str.append(f"{score:.1f}% {name}")
    return out, pred_str

def make_vit_model():
    model_name = 'vit_large_patch32_224'
    model = timm.create_model(model_name, pretrained=False, num_classes=len(cellList))
    # 載入你自己訓練好的權重
    model.load_state_dict(torch.load(r'E:\white_bloodcell\yolov7_ReadAndSay\yolov7_realGan\20240329\vit\new_data_best_model_1029.pth'))
    model = model.cuda()
    model.eval()
    return model

def recognize_knn(pil_img, model, clf):
    data_transform = {
        "val": transforms.Compose([
            transforms.Resize(64),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    tensor = data_transform['val'](pil_img)                 # 将图片转化成tensor
    tensor = tensor.unsqueeze(0)
    tensor = tensor.cuda()

    output, _ = model(tensor)
    # print("output",output)
    # print("p",p)

    predicted_probs = clf.predict_proba(output.data.cpu().numpy()).flatten()

  

    sorted_probs = np.argsort(predicted_probs)[::-1]
    
    # 特徵向量
    feature_vector = output.data.cpu().numpy()
    # print("Feature Vector:", feature_vector) # 查看特徵向量

    out = sorted_probs[0]
    pred_str = []
    for i in range(3):
        if(predicted_probs[sorted_probs[i]] == 0):
            pred_str.append("")
        else:
            # print("predicted_probs", predicted_probs[sorted_probs[i]]) #
            score = (predicted_probs[sorted_probs[i]]) * 100
            name = str(cellList[sorted_probs[i].item()]) 
            # name = str(cellList_new[sorted_probs[i].item()])
            pred_str.append(f"{sorted_probs[i]} {score:.1f}% {name}")

           
            
    #回傳最高和高至低排序字
    # print(out, pred_str) #
    return out, pred_str     
            
            

def recognize_Triplet(pil_img, model, clf):
    data_transform = {
        "val": transforms.Compose([
            transforms.Resize(64),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    tensor = data_transform['val'](pil_img)                 # 将图片转化成tensor
    tensor = tensor.unsqueeze(0)
    tensor = tensor.cuda()

    _, prediction = model(tensor)
    values, indices = torch.max(prediction, dim=1)
    out = indices.item()

    prediction = prediction.squeeze(0).softmax(0)
    sorted, inx = torch.sort(prediction, descending=True) #排名排序
    pred_str = []
    for i in range(3):
        score = (prediction[inx[i].item()].item()) * 100
        name = str(cellList[inx[i].item()])
        pred_str.append(f"{inx[i]} {score:.1f}% {name}")

    #回傳最高和高至低排序字
    # print(out, pred_str) #
    return out, pred_str      

  

