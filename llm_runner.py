import sys
import json
import re
import ollama
import io

def main():
    # 從命令列讀取 JSON 格式的輸入
    if len(sys.argv) < 2:
        print("錯誤：請傳入 input_text 字串參數", file=sys.stderr)
        sys.exit(1)

    input_text = sys.argv[1]

    # 進行 LLM 推論
    response = ollama.generate(model="llama3.2:3b", prompt=input_text)
    message = response.get("response", "")
    cleaned_output = re.sub(r"<think>.*?</think>", "", message, flags=re.DOTALL).strip()

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    # 回傳乾淨的輸出
    print(cleaned_output)

if __name__ == "__main__":
    main()
