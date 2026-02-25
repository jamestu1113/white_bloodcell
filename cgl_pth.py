import torch
import pickle
import os
import warnings

# 抑制PyTorch警告
warnings.filterwarnings("ignore", category=FutureWarning)

def convert_cgl_weights():
    """
    專門針對您的CGL權重檔進行轉換
    """
    # 您的檔案路徑
    checkpoint_path = r"E:\yolov7_ReadAndSay\yolov7_realGan\20240329\best_94.089.pth"
    
    # 輸出路徑（建議放在本地）
    output_path = r"E:\yolov7_ReadAndSay\yolov7_realGan\20240329\cgl_weights_best_94.089.pkl"
    
    print("=== CGL權重檔轉換器 ===")
    print(f"來源檔案: {os.path.basename(checkpoint_path)}")
    print(f"輸出檔案: {os.path.basename(output_path)}")
    
    try:
        # 步驟1: 檢查網路連接
        print("\n步驟1: 檢查檔案存取...")
        if not os.path.exists(checkpoint_path):
            print("✗ 無法訪問檔案，可能原因:")
            print("  - 網路磁碟機未連接")
            print("  - 檔案路徑錯誤")
            print("  - 權限不足")
            
            # 提供替代方案
            print("\n建議解決方案:")
            print("1. 手動將檔案複製到本地，然後修改路徑:")
            local_path = r"E:\yolov7_ReadAndSay\yolov7_realGan\20240329\best_94.089.pth"
            print(f"   本地路徑範例: {local_path}")
            print("2. 確認網路磁碟機連接狀態")
            return False
            
        print("✓ 檔案可訪問")
        
        # 步驟2: 載入權重
        print("\n步驟2: 載入權重檔...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        print("✓ 權重檔載入成功")
        
        # 步驟3: 分析權重結構
        print("\n步驟3: 分析權重檔結構...")
        print("權重檔包含的主要key:")
        for key in checkpoint.keys():
            if isinstance(checkpoint[key], dict):
                print(f"  - {key}: {len(checkpoint[key])} 個參數")
            else:
                print(f"  - {key}: {type(checkpoint[key])}")
        
        # 步驟4: 提取模型權重
        print("\n步驟4: 提取模型權重...")
        if 'state_dict' in checkpoint:
            model_weights = checkpoint['state_dict']
            print("✓ 使用 'state_dict'")
        elif 'model' in checkpoint:
            model_weights = checkpoint['model']
            print("✓ 使用 'model'")
        else:
            model_weights = checkpoint
            print("✓ 使用整個checkpoint")
        
        # 步驟5: 儲存為pkl
        print("\n步驟5: 儲存為pkl檔...")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(model_weights, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        # 步驟6: 驗證結果
        print("\n步驟6: 驗證轉換結果...")
        original_size = os.path.getsize(checkpoint_path) / (1024*1024)
        pkl_size = os.path.getsize(output_path) / (1024*1024)
        
        print(f"✓ 轉換完成!")
        print(f"  原始檔案: {original_size:.2f} MB")
        print(f"  PKL檔案: {pkl_size:.2f} MB")
        print(f"  儲存位置: {output_path}")
        
        # 快速驗證pkl檔
        with open(output_path, 'rb') as f:
            test_load = pickle.load(f)
        print(f"  PKL檔案包含 {len(test_load)} 個參數")
        
        return True
        
    except Exception as e:
        print(f"\n✗ 轉換失敗: {str(e)}")
        print("\n錯誤處理建議:")
        print("1. 檢查磁碟空間是否足夠")
        print("2. 確認有寫入權限")
        print("3. 嘗試將檔案先複製到本地")
        return False

def convert_local_file(local_pth_path):
    """
    轉換本地的pth檔案
    """
    if not os.path.exists(local_pth_path):
        print(f"檔案不存在: {local_pth_path}")
        return False
    
    output_path = local_pth_path.replace('.pth', '.pkl').replace('.pt', '.pkl')
    
    try:
        print(f"轉換檔案: {os.path.basename(local_pth_path)}")
        checkpoint = torch.load(local_pth_path, map_location='cpu', weights_only=False)
        
        # 提取權重
        if 'state_dict' in checkpoint:
            weights = checkpoint['state_dict']
        elif 'model' in checkpoint:
            weights = checkpoint['model']
        else:
            weights = checkpoint
        
        # 儲存
        with open(output_path, 'wb') as f:
            pickle.dump(weights, f)
        
        print(f"✓ 成功儲存: {output_path}")
        return True
        
    except Exception as e:
        print(f"✗ 轉換失敗: {e}")
        return False

if __name__ == "__main__":
    # 嘗試轉換網路檔案
    success = convert_cgl_weights()
    
    if not success:
        print("\n" + "="*50)
        print("如果網路檔案無法訪問，請:")
        print("1. 手動複製檔案到本地")
        print("2. 使用 convert_local_file() 函數")
        print("例如:")
        print("convert_local_file(r'E:\\path\\to\\your\\best_94.089.pth')")