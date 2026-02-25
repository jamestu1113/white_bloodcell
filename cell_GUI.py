import os
import re
import cv2
import time
import tkinter as tk
import tkinter.ttk as ttk
import threading
import cell_detect
import numpy as np

from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from pathlib import Path

from gtts import gTTS
import playsound

from ResNet_TripletLoss.TripletLoss import ResNet18Triplet
import datetime

import pyttsx3

from concurrent.futures import ThreadPoolExecutor
import re

import torch
import ollama
import random

import warnings
import time
from threading import Lock
import gc
import subprocess
import shlex

import tracemalloc

# tracemalloc.start()


warnings.filterwarnings('ignore')

os.environ["LLAMA_CUDA"] = "1"

lock = threading.Lock()



def speak_text(text):
    with lock:
        engine = pyttsx3.init()
        engine.setProperty('rate', 230)  # 調整語速
        engine.say(text)
        engine.runAndWait()

berfore_pred_id = int
cap = ""
answer = ""
answer_number = 1
ai_recog_number = 0
cell_total = 0
cell_percent =[0]*13
save_name = ""
student_out_temp_0 = ""
student_out_temp_1 = ""
save_answer_path = ""
type = ""
temp_path_0 = ""
microscope_slide_number = ""
ai_out =""
time_total = ""
start_time=time.time()
is_stopwatch = False
ai_speak = False
is_rec = False
is_back = False
videoWriter = None
answer_entered = False
combobox_clicked = False
save_img_state = False
already_recognize = False

yolov8_count_sec = 0

frame_counter = 0
frame_interval = 120


executor = ThreadPoolExecutor(max_workers=2)
last_generated_time=0
llm_thread = None
model_name = "llama3.2:3b"

#---------------------------voice---------------------------
# 語音助理
def play_cellname():
    global out_ans
    spe = gTTS(text=str("{}".format(out_ans)), lang='en')
    spe.save('ai_speak.mp3')
    playsound.playsound('ai_speak.mp3')
    os.remove('ai_speak.mp3')

def show_image(image_path, model):
    global ai_out, berfore_pred_id    
    crop_img = cv2.imread(image_path)
    # print(crop_img.shape)

    # 去背
    ret_img = cell_detect.unext(crop_img)
    # print(ret_img.shape)

    # # 轉色
    # CN_img = cell_detect.color_normalization(ret_img)
    # print(CN_img.shape)

    # 合併圖片
    # imgs = np.hstack([crop_img, CN_img, ret_img])
    
    # 若前一次預測標籤與目前的預測標籤不一樣，則顯示合併圖片
    # if ai_out != berfore_pred_id:
    #     berfore_pred_id = ai_out
    #     show_mutil_picture(imgs)
    
    # RGB 通道轉換
    change_img = cv2.cvtColor(ret_img, cv2.COLOR_BGR2RGB)
    # print(change_img.shape)
    
    pil_crop_img = Image.fromarray(change_img)
    ai_out, pred = cell_detect.recognize_vit(pil_crop_img, model) 

    # 輸出第一排名跟所有預測
    # ai_out_name, ai_out, pred = cell_detect.recognize(change_img, model, clf)

    # print('預測類別:', ai_out_name, ai_out)
    # print('前 3 名:', pred)
    # print()

    # print('預測類別:', ai_out) ###
    # print('前 3 名:', pred)
    # print()

def show_mutil_picture(imgs):
    # 建構圖片視窗，設定圖片視窗位置，展示圖片
    cv2.namedWindow('mutil_pic', cv2.WINDOW_NORMAL)
    cv2.moveWindow('mutil_pic', 0, 0)
    cv2.imshow("mutil_pic", imgs)


# LLM生成回應
def generate_llm_response(white_bloodcell, num_cells, ai_speak):
    cleaned_output = ""

    if len(white_bloodcell) > 0:
        input_text = "顯微鏡下觀察到以下白血球：\n"
        input_text += f"總顆數:{num_cells}\n"
        for cell in white_bloodcell:
            input_text += f"1顆-位置：{cell['position']}，種類：{cell['type']}\n"

        input_text += (
            "請僅使用繁體中文回應，並**保留提供的'種類'，不得更改、翻譯或轉換，除'種類'之外不得使用英文回應**。\n"
            "根據上述白血球資訊，撰寫**不超過 25 字**的敘述，描述畫面中的白血球顆數、位置與種類。\n"
            "請務必**逐字照抄**每一顆白血球的「種類」欄位，不得合併、簡化、翻譯或省略，否則視為錯誤。"
            "請**具體描述每顆白血球的種類與位置**，例如：'1 顆 白血球位於 X 位置'。\n"
            "例如：'band neutrophil' 和 'neutrophil' 必須分開列出，不能合併。\n"
            "請用流暢自然的語句表達，避免額外補充未提供的資訊，且僅允許'種類'部分使用原始提供的英文名稱。"
        )

        try:
            # 呼叫 llm_runner.py，使用 subprocess 執行
            command = f'python llm_runner.py "{input_text}"'
            result = subprocess.run(shlex.split(command), capture_output=True, text=True, encoding="utf-8",timeout=30)

            if result.returncode == 0:
                cleaned_output = result.stdout.strip()
                print("LLM 回覆 (subprocess):", cleaned_output)
                # output_string.set(cleaned_output)
                main_window.update_idletasks()

                if ai_speak:
                    t2 = threading.Thread(target=lambda: speak_text(cleaned_output))
                    t2.setDaemon(True)
                    t2.start()
            else:
                print("子程序錯誤:", result.stderr)
        except subprocess.TimeoutExpired:
            print("子程序超時")
        except Exception as e:
            print("子程序異常:", e)
        finally:
            gc.collect()

    return cleaned_output

# 輸入完ID後進入AI自動辨識
def show_frame(cap, model):
    global answer_entered, combobox_clicked, save_img_state, already_recognize, ai_recog_number, is_rec, save_name, videoWriter, ai_speak, student_out_temp_0, student_out_temp_1,out_ans, save_answer_path, start_time, microscope_slide_number, ai_out, berfore_pred_id, yolov8_count_sec
    global frame_counter, frame_interval, last_generated_time, llm_thread
    current_time = time.time()
    ret, frame = cap.read()
    frame = cv2.flip(frame, -1) #畫面翻轉至與顯微鏡畫面相同

    
    
    # 計時器    
    if is_stopwatch: 
        minutes = int((time.time()-start_time)/60)
        seconds = int((time.time()-start_time)-minutes*60.0)
        hseconds = int(((time.time()-start_time) - minutes*60.0 - seconds) *100)
        stopwatch_time = "{:02d}:{:02d}.{:02d}".format(minutes, seconds, hseconds)
        stopwatch_label.config(text=stopwatch_time)
    else:
        start_time = 0.0
    
    if ret:
        center, yolo_cuts, white_bloodcell = cell_detect.yolo_detect(frame)
        # white_bloodcell = cell_detect.yolo_detect(frame)
        
        # 錄影功能
        if is_rec:
            if videoWriter:
                videoWriter.write(frame)
            elif not save_name == "":
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = int(cap.get(cv2.CAP_PROP_FPS))
                videoWriter = cv2.VideoWriter(save_name, cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

        if len(white_bloodcell) > 0:
            frame_counter += 1
            # start_time = time.time()
            # print("start_time", start_time)
            for cell in white_bloodcell:
                
            # if already_recognize == False:
                # 每辨識一次，隔2秒後才進行下一次辨識
                # print("t.start")
                t1 = threading.Thread(target=cell_detect.count_sec)
                t1.start()

                # crop yolo框到的血球
                x1, y1, x2, y2 = cell["box"]  # 讀取 bounding box
                crop_img = frame[y1:y2, x1:x2]
                # cv2.imshow("test" ,crop_img)              
                
                # 去背
                ret_img = cell_detect.unext(crop_img)
                
                                
                rgb_crop_img = cv2.cvtColor(ret_img, cv2.COLOR_BGR2RGB) #opencv為BGR，PIL為RGB
             
                
                pil_crop_img = Image.fromarray(rgb_crop_img)
                # pil_crop_img.show()

                ai_out, pred = cell_detect.recognize_vit(pil_crop_img, model)       #輸出第一排名跟所有預測
                # print("pred", pred) #
                class_name = pred[0].split()[-1]
                cell["type"]= class_name
                # print("white_bloodcell", white_bloodcell)
                # print("len(white_bloodcell)", len(white_bloodcell))

                first_label.configure(text = pred[0])       #更改前三預測文字
                second_lebel.configure(text = pred[1])
                third_label.configure(text = pred[2])


                # 語音助理(原本的)
                # if ai_speak and student_out_temp_0!= student_out_temp_1:
                #     if frame_counter % frame_interval == 0:
                #     # t2 = threading.Thread(target=play_cellname)
                #     # t2 = threading.Thread(target=speak_text(generate_llm_response(white_bloodcell, len(white_bloodcell))))
                #     # t2.setDaemon(True)
                #     # t2.start()
                #     # t2 = threading.Thread(target=lambda: speak_text(cleaned_output))
                #         t2 = threading.Thread(target=lambda: speak_text(generate_llm_response(white_bloodcell, len(white_bloodcell))))
                #         t2.setDaemon(True)
                #         t2.start()
                #     student_out_temp_0 = out_ans

                # 按下拉式選單或正確按鈕時存檔
                if save_img_state==True:
                    student_id = student_id_entry.get()
                    current_time = time.time()
                    formated_time = time.localtime(current_time)
                    today = "{}{:02d}{:02d}".format(int(formated_time.tm_year), int(formated_time.tm_mon), int(formated_time.tm_mday))
                    hms_time = "{:02d}{:02d}{:02d}".format(int(formated_time.tm_hour), int(formated_time.tm_min), int(formated_time.tm_sec))
                    stopwatch_time_0 = "{:02d}{:02d}{:02d}".format(minutes, seconds, hseconds)
                    
                    if save_img_state == True:
                        temp_path = "{}/{}".format(save_answer_path, comboboxText.get())                        
                    ai_recog_number += 1                     
                    
                    if not os.path.exists(temp_path):
                        os.makedirs(temp_path)

                    cv2.imwrite(os.path.join(temp_path, "{}_{}_{}_AI{}_{}_{}_{}_{}_{}_{}.png".format(
                                student_id, today, microscope_slide_number, ai_recog_number, int(ai_out)+1, cell_detect.cellList[ai_out], feedback_combobox.current()+1, comboboxText.get(), hms_time, stopwatch_time_0)), crop_img) #cellList
                    
                    if save_img_state == True:
                        messagebox.showinfo("Info", "已儲存{}".format(comboboxText.get()))
                    
                    save_img_state = False
                    main_window.focus()
        
        else:
            save_img_state = False
            output_string.set("")
            first_label.configure(text = "")
            second_lebel.configure(text = "")
            third_label.configure(text = "")
            student_out_temp_0 = ""
            berfore_pred_id = int
            cv2.destroyAllWindows()

        # 顯示預測結果在視窗上
        # student_out = "目前畫面上有:" + ", ".join([f"{r['position']} {r['type']}" for r in white_bloodcell])  #LLM輸出
        # print("student_out", student_out)
        student_out = "AI辨識結果：{}".format(cell_detect.cellList[ai_out])  #AI辨識結果
        output_string.set(student_out)


        #LLM播報語音
        if current_time - last_generated_time > 3 and (llm_thread is None or not llm_thread.is_alive()):
            llm_thread = threading.Thread(target=generate_llm_response, args=(white_bloodcell, len(white_bloodcell), ai_speak))
            llm_thread.start()
            last_generated_time = current_time
        


        student_out_temp_1 = cell_detect.cellList[ai_out] #cellList
        out_ans = ai_out
        
        

        # 框出所有血球
        resize_frame = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        rgb_frame = cv2.cvtColor(resize_frame, cv2.COLOR_BGR2RGB)
        rectangle_image = cell_detect.rectangle_cell(rgb_frame, (yolo_cuts / 2).astype(int), (center / 2).astype(int))

        # 顯示在label上
        pil_img = Image.fromarray(rectangle_image)
        img_tk = ImageTk.PhotoImage(image=pil_img)
        image_label.image = img_tk
        image_label.configure(image=img_tk)
        image_label.after(1, show_frame, cap, model)


# 輸入完 ID 後進入學生測驗
def exam(cap, model):
    global answer_entered, answer_number, answer, save_answer_path, start_time, microscope_slide_number, is_stopwatch, is_back, cell_total, time_total, change_answer, ai_out
    ret, frame = cap.read()
    
    frame = cv2.flip(frame, -1)
    if is_stopwatch:
        minutes = int((time.time()-start_time)/60)
        seconds = int((time.time()-start_time)-minutes*60.0)
        hseconds = int(((time.time()-start_time) - minutes*60.0 - seconds) *100)
        stopwatch_time = "{:02d}:{:02d}.{:02d}".format(minutes, seconds, hseconds)
        stopwatch_label.config(text=stopwatch_time)
        time_total = str(stopwatch_time)
    else:
        start_time = 0.0
    
    if ret:
        center, yolo_cuts, white_bloodcell = cell_detect.yolo_detect(frame)
        
        if answer_entered:
            if len(center) > 0:
                # crop yolo框到的血球並傳入resnet model做辨識
                crop_img = frame[center[0][2]:center[0][3], center[0][0]:center[0][1]]
                
                # 去背
                ret_img = cell_detect.unext(crop_img)
                
                
                
                rgb_crop_img = cv2.cvtColor(ret_img, cv2.COLOR_BGR2RGB)
                pil_crop_img = Image.fromarray(rgb_crop_img)
                ai_out, pred = cell_detect.recognize_vit(pil_crop_img, model)
                

                # 學員輸入新血球排序
                student_out = "學員作答第{}題：{}".format(answer_number, cell_detect.cellList_new[int(answer)-1])
                output_string.set(student_out)                

                student_id = student_id_entry.get()
                current_time = time.time()
                formated_time = time.localtime(current_time)
                today = "{}{:02d}{:02d}".format(int(formated_time.tm_year), int(formated_time.tm_mon), int(formated_time.tm_mday))
                hms_time = "{:02d}{:02d}{:02d}".format(int(formated_time.tm_hour), int(formated_time.tm_min), int(formated_time.tm_sec))
                #hms_time = str(formated_time.tm_hour) + str(formated_time.tm_min) + str(formated_time.tm_sec)
                stopwatch_time_0 = "{:02d}{:02d}{:02d}".format(minutes, seconds, hseconds)
                                
                #save_answer_path = "answer/student exam/{}/{}/{}".format(student_id, today, )
                temp_path = "{}/{}".format(save_answer_path, cell_detect.cellList_new[int(answer)-1]) 

                if not os.path.exists(temp_path):
                    os.makedirs(temp_path)
                 

                cv2.imwrite(os.path.join(temp_path, "{}_{}_{}_answer{}_{}_{}_{}_{}_{}_{}.png".format(
                            student_id, today, microscope_slide_number, answer_number, int(ai_out)+1, cell_detect.cellList[ai_out], int(answer), cell_detect.cellList_new[int(answer)-1], hms_time, stopwatch_time_0)),
                            crop_img) #cellList[int(answer)-1], student_id, today, answer_number, (int(answer)-1), cellList[int(answer)-1], hms_time
                
                answer_number += 1                
                cell_total += 1
                cell_total_label.config(text="數量:{}".format(cell_total))                
                cell_percent[int(answer)-1] +=1        
                answer_entered = False
            
            else:
                messagebox.showinfo("Warning", "請讓血球進入辨識範圍(黃框內)")
                main_window.focus()

        if len(center) == 0:
            answer_entered = False
            output_string.set("")

        # 框出所有血球
        resize_frame = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        rgb_frame = cv2.cvtColor(resize_frame, cv2.COLOR_BGR2RGB)
        rectangle_image = cell_detect.rectangle_cell(rgb_frame, (yolo_cuts / 2).astype(int), (center / 2).astype(int))

        # 顯示在label上
        pil_img = Image.fromarray(rectangle_image)
        img_tk = ImageTk.PhotoImage(image=pil_img)
        image_label.image = img_tk
        image_label.configure(image=img_tk)
        image_label.after(1, exam, cap, model)

def start_AI():
    global type, is_back, cap
    student_id = student_id_entry.get()
    if student_id == "":
        messagebox.showinfo("Warning", "請輸入學生ID")
        print("no sudent id!")
        
    else:      
        pattern = re.compile(r'AI-\d+')
        result = pattern.match(student_id)
        if not result:
            messagebox.showinfo("Warning", "請輸入正確ID格式, 例如AI-99")
            
        else:
            
            # 取得相機 or 影片
            cap, num = cell_detect.getCamera()
            
            if cap != '':
                if num != 3:
                    # 進入 AI 辨識版面
                    type = "AI recognition"
                    logo_label.place(x=600, y=660)
                    startAI_button.place_forget()
                    startSTU_button.place_forget()
                    student_id_label.place_forget()
                    student_id_entry.place_forget()  
                    logo_label.place_forget()

                    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_WIDTH)
                    # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_HEIGHT)
                    # cap.set(cv2.CAP_PROP_FPS, cv2.CAP_PROP_FPS)
                    
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 5760)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 3240)
                    cap.set(cv2.CAP_PROP_FPS , 60)

                    logo_label.place(x=600, y=660)
                    image_label.place(x=18, y=90)    
                    rec_button.place(x=18, y=20)
                    ai_stopwatch_button.place(x=508,y=20)
                    goback_button.place(x=18, y=650)
                    img_sample_button.place(x=18, y=700)

                    # 開始辨識
                    model = cell_detect.make_vit_model()
                    clf = cell_detect.load_KnnModel()
        
                    show_frame(cap, model)  
                else:
                    model = cell_detect.make_vit_model()
                    clf = cell_detect.load_KnnModel()
                    show_image(cap, model)
            else:
                messagebox.showinfo("Warning", "請選擇要辨識的影片")
                print("no cap!")
        
def start_student():
    global type, is_back, cap
    student_id = student_id_entry.get()    
    if student_id == "":
        messagebox.showinfo("Warning", "請輸入學生ID")
        print("no sudent id!")
        
    else:      
        pattern = re.compile(r'AI-\d+')
        result = pattern.match(student_id)
        if not result:
            messagebox.showinfo("Warning", "請輸入正確ID格式, 例如AI-99")
            
        else:
            # 取得相機 or 影片
            cap, num = cell_detect.getCamera()
            
            if cap != '':
                if num != 3:
                    # 進入 AI 辨識版面
                    type = "student exam"
                    startAI_button.place_forget()
                    startSTU_button.place_forget()
                    student_id_label.place_forget()
                    student_id_entry.place_forget()  
                    logo_label.place_forget()
                    stu_stopwatch_button.place_forget()

                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 5760)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 3240)
                    cap.set(cv2.CAP_PROP_FPS , 60)

                    logo_label.place(x=600, y=660)
                    image_label.place(x=18, y=90)
                    list_label_1.place(x=35, y=20)
                    list_label_2.place(x=250, y=20)
                    list_label_3.place(x=450, y=20)
                    list_label_4.place(x=630, y=20)
                    list_label_5.place(x=815, y=20)
                    stu_stopwatch_button.place(x=150, y=648)
                    goback_button.place(x=18, y=650)
                    img_sample_button.place(x=18,y=700)


                    # 開始辨識
                    model = cell_detect.make_vit_model()
                    clf = cell_detect.load_KnnModel()


                    exam(cap, model)
                
            else:
                messagebox.showinfo("Warning", "請選擇要辨識的影片")
                print("no cap!")


def save_answer(event):
    global answer, answer_entered
    # 按下enter且答案欄內非空，才更改信號(存圖片)
    if answer_number !=0 and type != "" and is_stopwatch == True:
        # keycode:13 是 Enter鍵
        if event.keycode == 13:
            answer = input_entry.get()
            if  answer != "":
                int_answer = int(answer)
                is_int = answer.isdigit()
                if int_answer <= 0 or int_answer > 13 or (not is_int):
                    messagebox.showinfo("Warning", "錯誤! 請輸入範圍內(1 ~ 13)的值", parent=warning_window)
                    main_window.focus()
                else:
                    answer_entered = True
            else:
                messagebox.showinfo("Warning", "請輸入答案(1 ~ 13)", parent=warning_window)
                main_window.focus()
            input_entry.delete(0, "end")


def combobox_selected(event):
    global combobox_clicked
    combobox_clicked = True

# 錄影功能
def rec():
    global save_name, is_rec, videoWriter
    if is_rec:
        is_rec = False
        videoWriter=None
        save_name = ""
        rec_button.config(text="開始錄影")
    else:
        save_name = filedialog.asksaveasfilename(title=u"另存新檔", initialdir=("."), filetypes=(('AVI', "*.avi"), ("All Files", "*.*")), defaultextension=".avi")
        if save_name == "":
            save_name = "defalut.avi"
        is_rec = True
        rec_button.config(text="結束錄影")

# # 改錄影功能自動存檔
# def rec():
#     global save_name, is_rec, videoWriter, rec_button
    
    
#     save_dir = "E:/recorded_videos"  # 改路徑
#     if not os.path.exists(save_dir):
#         os.makedirs(save_dir)

#     if is_rec:
#         is_rec = False
#         videoWriter = None 
#         save_name = ""
#         rec_button.config(text="開始錄影")
#     else:
#         # 自動生成時間戳檔案名
#         timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
#         save_name = os.path.join(save_dir, f"record_{timestamp}.avi")
        
#         # 開始錄影邏輯（初始化 videoWriter）
#         is_rec = True
#         rec_button.config(text="結束錄影")
#         print(f"錄影已開始，儲存為 {save_name}")


# 語音助理
def speak():
    global ai_speak
    if ai_speak:        
        ai_speak = False
    else:
        ai_speak = True 

# 白血球百分比資料統計
def cell_percent_data():
    global cell_total, microscope_slide_number, time_total, save_answer_path
    total = int(cell_total)
    cell_percent_list = ""
    for i in range(13):
        if cell_percent[i] != 0 and cell_total != 0:    
            cell_percent[i] = (cell_percent[i] / total)*100
        else:
            cell_percent[i] = 0.0  
        cell_percent_list += "{}. {} : {:.1f}%\n".format(i+1, cell_detect.cellList_new[i],cell_percent[i])
    cell_percent_list += "\n總數={}\n".format(cell_total)
    cell_percent_list += "執行時間={}\n".format(time_total)
    with open('{}\血片編號：{}統計資料.txt'.format(save_answer_path, microscope_slide_number), 'w') as f:
        f.write(cell_percent_list)
    messagebox.showinfo("血片編號:{}統計資料".format(microscope_slide_number),cell_percent_list)
    # messagebox.showinfo('{}:{}\n\n白血球總數:{}\n系統操作時間:'.format(cell_detect.cellList_new[i],cell_percent,cell_total))

# 亮度圖片參考
def img_sample():
    im = Image.open(r'reference_img\img_sample_0.jpg')
    im.show()

# AI自動辨識計時器
def ai_watch():
    global is_stopwatch, save_answer_path, start_time, type, ai_speak, microscope_slide_number, temp_path_0, cell_total
    
    if is_stopwatch:
        output_label.place_forget()
        first_label.place_forget()
        second_lebel.place_forget()
        third_label.place_forget()
        save_img_button.place_forget()
        combobox_label.place_forget()
        feedback_combobox.place_forget() 
        stopwatch_total_label.place(x=380,y=710)    
        speaker_button.deselect()
        speaker_button.place_forget()
        goback_button.place(x=15, y=650)
        ai_speak = False
        is_stopwatch = False        
        ai_stopwatch_button.config(text="開始測驗") 
    else:                           
        current_time = time.time()
        formated_time = time.localtime(current_time)
        student_id = student_id_entry.get()
        today = "{}{:02d}{:02d}".format(int(formated_time.tm_year), int(formated_time.tm_mon), int(formated_time.tm_mday))
        temp_path = "./answer/{}/{}/{}".format(type, student_id, today)
        if not os.path.exists(temp_path):            
            os.makedirs(temp_path)    
        temp_path = os.path.abspath(temp_path)
        save_answer_path = filedialog.askdirectory(title="建立新資料夾", initialdir=temp_path)
        save_answer_path_0 = str(Path(save_answer_path))
        if save_answer_path_0 != temp_path: # and save_answer_path != save_answer_path_0:  
            microscope_slide_number = str(save_answer_path)
            split_num =microscope_slide_number.count('/')
            microscope_slide_number = microscope_slide_number.split("/")[split_num]
            stopwatch_total_label.place_forget()
            goback_button.place_forget()            
            output_label.place(x=130, y=660)
            first_label.place(x=455,y=650)
            second_lebel.place(x=455,y=670)
            third_label.place(x=455,y=690)
            combobox_label.place(x=130, y=705)
            feedback_combobox.place(x=210, y=707)
            save_img_button.place(x=350, y=703)
            stopwatch_label.place(x=455,y=710)
            speaker_button.place(x=15, y=660)
            start_time = time.time()
            is_stopwatch = True
            ai_stopwatch_button.config(text="結束測驗")  
        else:
            messagebox.showinfo("Warning", "請依照血片編號建立新資料夾")        


# 學生測驗計時器
def stu_watch():
    global is_stopwatch, save_answer_path, start_time, type, microscope_slide_number, temp_path_0, cell_total, cell_percent
    if is_stopwatch:   
        cell_total_label.place_forget()
        stopwatch_label.place_forget()
        stu_stopwatch_button.place_forget()     
        output_label.place_forget()
        answer_label.place_forget()
        input_entry.place_forget()             
        goback_button.place(x=18, y=650)    
        stu_stopwatch_button.config(width=30, height=2, text="開始測驗", font=("Yu Gothic UI Semibold",18))
        stu_stopwatch_button.place(x=150, y=648)
        temp = threading.Thread(target=cell_percent_data)
        temp.setDaemon(True)
        temp.start()   
        is_stopwatch = False        
        cell_total = 0
    else:                   
        current_time = time.time()
        formated_time = time.localtime(current_time)
        student_id = student_id_entry.get()
        today = "{}{:02d}{:02d}".format(int(formated_time.tm_year), int(formated_time.tm_mon), int(formated_time.tm_mday))
        temp_path = "./answer/{}/{}/{}".format(type, student_id, today)
        if not os.path.exists(temp_path):            
            os.makedirs(temp_path)    
        temp_path = os.path.abspath(temp_path)
        save_answer_path = filedialog.askdirectory(title="建立新資料夾", initialdir=temp_path)
        save_answer_path_0 = str(Path(save_answer_path))   
        if save_answer_path_0 != temp_path:
            microscope_slide_number = str(save_answer_path)  
            split_num =microscope_slide_number.count('/')
            microscope_slide_number = microscope_slide_number.split("/")[split_num]
            stu_stopwatch_button.place_forget()
            goback_button.place_forget()            
            output_label.place(x=200, y=640)
            answer_label.place(x=200, y=700)
            input_entry.place(x=250, y=700, width=100)
            input_entry.bind('<KeyRelease>', save_answer)
            input_entry.focus_set()    
            cell_total_label.place(x=400,y=690)
            cell_total_label.config(text="數量:{}".format(cell_total))              
            stopwatch_label.place(x=400,y=710)
            start_time = time.time()            
            cell_percent =[0]*13
            is_stopwatch = True
            stu_stopwatch_button.config(width=10, height=0, text="結束測驗", font=("Yu Gothic UI Semibold",12))
            stu_stopwatch_button.place(x=18, y=650)
        else:       
            messagebox.showinfo("Warning", "請依照血片編號建立新資料夾", parent=warning_window)  
            

# 返回功能
def backing():
    global answer, answer_number, ai_recog_number, save_name, student_out_temp_0, student_out_temp_1, type, microscope_slide_number, ai_speak, videoWriter, combobox_clicked, save_img_state, already_recognize, is_back, is_stopwatch, is_rec, answer_entered, save_answer_path, temp_path_0, start_time, cap, change_answer, ai_out
    cap.release()
    cv2.destroyAllWindows()
    list_label_1.place_forget()
    list_label_2.place_forget()
    list_label_3.place_forget()
    list_label_4.place_forget()
    list_label_5.place_forget()
    cell_total_label.place_forget()
    goback_button.place_forget()
    img_sample_button.place_forget()
    ai_stopwatch_button.place_forget()
    stopwatch_label.place_forget()
    stu_stopwatch_button.place_forget()
    rec_button.place_forget()    
    speaker_button.place_forget()
    image_label.place_forget()
    output_string.set("")
    output_label.place_forget()
    answer_label.place_forget()
    input_entry.place_forget()
    feedback_combobox.place_forget()
    stopwatch_total_label.place_forget()
    is_stopwatch = False
    is_back = True
    answer = ""
    answer_number = 1
    ai_recog_number = 0
    ai_out = ""
    change_answer = ""
    save_name = ""
    student_out_temp_0 = ""
    student_out_temp_1 = ""
    save_answer_path = ""
    type = ""
    temp_path_0 = ""
    microscope_slide_number = ""
    start_time=time.time()
    ai_speak = False
    is_rec = False
    videoWriter = None
    answer_entered = False
    combobox_clicked = False
    save_img_state = False
    already_recognize = False
    student_id_label.place(x=325, y=180)
    student_id_entry.place(x=375, y=180, width=300)
    startAI_button.place(x=325, y=280)    
    startSTU_button.place(x=325, y=380)
    logo_label.place(x=325, y=660)
    
def save_img():
    global save_img_state
    save_img_state = True

# def on_closing():
#     if messagebox.askokcancel("離開程式", "確定要離開嗎?"):
#         main_window.destroy()

# def threading_start_AI():
#     thread_start_AI = threading.Thread(target=start_AI)
#     thread_start_AI.setDaemon(True)
#     thread_start_AI.start()

if __name__ == "__main__":
    main_window = tk.Tk()

    screen_width = main_window.winfo_screenwidth()
    screen_height = main_window.winfo_screenheight()

    width = 1000
    height = 750

    x = (screen_width - width) // 2
    y = (screen_height - height) // 2

    main_window.title("數位輔助系統於血片辨識")
    main_window.geometry(f"{width}x{height}+{x}+{y}")
    main_window.resizable(width=0, height=0)
    

    warning_window = tk.Toplevel()
    warning_window.withdraw()
    
    startAI_button = tk.Button(main_window, text="AI自動辨識", width=18, font=("Yu Gothic UI Semibold",25), command=start_AI)
    startAI_button.place(x=325, y=280)

    startSTU_button = tk.Button(main_window, text="學生測驗", width=18, font=("Yu Gothic UI Semibold",25), command=start_student)
    startSTU_button.place(x=325, y=380)
    
    rec_button = tk.Button(main_window, text="開始錄影", width=33, font=("Yu Gothic UI Semibold",18), command=rec)
    ai_stopwatch_button = tk.Button(main_window, text='開始測驗', width=33, font=("Yu Gothic UI Semibold",18),command = ai_watch)    
    stu_stopwatch_button = tk.Button(main_window, text='開始測驗', width=30, height=2, font=("Yu Gothic UI Semibold",18),command = stu_watch)
    cell_total_label = tk.Label(main_window)
    stopwatch_total_label = tk.Label(main_window, text='測驗時間: ', font=("Yu Gothic UI Semibold",10))    
    stopwatch_label = tk.Label(main_window)
    goback_button = tk.Button(main_window, text='⇦返回', width=10, font=("Yu Gothic UI Semibold",12),command = backing)
    img_sample_button = tk.Button(main_window, text='亮度參考', width=10, font=("Yu Gothic UI Semibold",12),command = img_sample)
    save_img_button = tk.Button(main_window, text='儲存影像', width=10, font=("Yu Gothic UI Semibold",12),command = save_img)
    
    # 語音助理
    speaker_button = tk.Checkbutton(main_window, text="語音助理", font=("Yu Gothic UI Semibold",12), command = speak)
    
    image_label = tk.Label(main_window, width=960, height=540)
            
    output_string = tk.StringVar()
    output_string.set("")
    output_label = tk.Label(main_window, textvariable=output_string, fg="blue", font=("Yu Gothic UI Semibold", 16))

    # 辨識排名
    first_label = tk.Label(main_window, text='first_label', font=("Yu Gothic UI Semibold",10))   
    second_lebel = tk.Label(main_window, text='second_lebel', font=("Yu Gothic UI Semibold",10))   
    third_label = tk.Label(main_window, text='third_label', font=("Yu Gothic UI Semibold",10))   

    student_id_label = tk.Label(main_window, text="ID:", fg="black", font=("Yu Gothic UI Semibold", 25))
    student_id_label.place(x=325, y=180)
    answer_label = tk.Label(main_window, text="作答:", fg="black", font=("Yu Gothic UI Semibold", 12))

    input_entry = tk.Entry(main_window, font=('Yu Gothic UI Semibold', 14)) # , justify=tk.CENTER)

    student_id_entry = tk.Entry(main_window, font=('Yu Gothic UI Semibold', 28)) # , justify=tk.CENTER)
    student_id_entry.place(x=375, y=180, width=300)
    #student_id_entry.insert(0, "")
    student_id_entry.bind('<KeyRelease>', save_answer)
    student_id_entry.focus_set()

    list_label_1 = tk.Label(main_window,
                            text="1:band neutrophil\n6:basophil\n11:NRBC", 
                            fg="black", justify = 'left', font=("Yu Gothic UI Semibold", 11))
    list_label_2 = tk.Label(main_window,
                            text="2:neutrophil\n7:metamyelocyte\n12:myeloblast", 
                            fg="black", justify = 'left', font=("Yu Gothic UI Semibold", 11))
    list_label_3 = tk.Label(main_window,
                            text="3:lymphocyte\n8:myelocyte\n13:lymphoblast", 
                            fg="black", justify = 'left', font=("Yu Gothic UI Semibold", 11))
    list_label_4 = tk.Label(main_window,
                            text="4:monocyte\n9:promyelocyte", 
                            fg="black", justify = 'left', font=("Yu Gothic UI Semibold", 11))
    list_label_5 = tk.Label(main_window,
                            text="5:eosinophil\n10:atypic lymphocyte", 
                            fg="black", justify = 'left', font=("Yu Gothic UI Semibold", 11))

    combobox_label = tk.Label(main_window, text="修正結果", fg="black", font=("Yu Gothic UI Semibold", 14))
    comboboxText = tk.StringVar()
    feedback_combobox = ttk.Combobox(main_window, textvariable=comboboxText, width=12, font=("Yu Gothic UI Semibold", 12), state="readonly")
    feedback_combobox["values"] = cell_detect.cellList_new
    feedback_combobox.current(0)
    feedback_combobox.bind('<<ComboboxSelected>>', combobox_selected)

    logo = ImageTk.PhotoImage(Image.open("logo.png"))
    logo_label = tk.Label(main_window, image=logo)
    logo_label.place(x=325, y=660)

    # main_window.protocol("WM_DELETE_WINDOW", on_closing)
    main_window.mainloop()