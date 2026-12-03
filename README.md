# 鐵達尼號生存預測

這是一個使用 Streamlit 製作的中文互動網頁。程式會從 GitHub 讀取 Titanic CSV，清理資料並輸出 `titanic_clean.csv`，再讀取 CSV 訓練隨機森林分類模型。使用者可輸入乘客資料並查看預測結果。

## 安裝與啟動

```bash
python -m venv .venv
```

Windows PowerShell 啟用虛擬環境：

```powershell
.venv\Scripts\Activate.ps1
```

安裝套件並啟動網頁：

```bash
pip install -r requirements.txt
streamlit run app.py
```

首次執行時，程式會從 `https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv` 讀取 Titanic 資料，因此需要網路連線；清理後的 CSV 會存放在專案目錄。模型以 80% 資料訓練、20% 資料評估，準確率只供教學示範參考。
