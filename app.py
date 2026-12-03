"""鐵達尼號生存預測 Streamlit 示範。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "titanic_clean.csv"
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
TARGET = "survived"
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"


def prepare_dataset() -> pd.DataFrame:
    """從 GitHub 讀取 Titanic CSV，清理資料並輸出模型使用的 CSV。"""
    try:
        raw = pd.read_csv(DATA_URL)
    except Exception as error:
        # 若網路暫時不可用，沿用已存在的清理資料，讓網頁仍可啟動。
        if CSV_PATH.exists():
            st.warning(f"無法連線下載最新資料，改用現有的 {CSV_PATH.name}。錯誤：{error}")
            return pd.read_csv(CSV_PATH)
        raise RuntimeError("無法下載 Titanic 資料，且找不到既有的 titanic_clean.csv。請確認網路連線。") from error
    data = raw[FEATURES + [TARGET]].copy()

    # 以中位數補上數值欄位缺值，以最常見的港口補上登船港口缺值。
    data["age"] = data["age"].fillna(data["age"].median())
    data["fare"] = data["fare"].fillna(data["fare"].median())
    data["embarked"] = data["embarked"].fillna(data["embarked"].mode().iloc[0])

    # 將類別文字轉成數字，讓隨機森林可以直接讀取。
    data["sex"] = data["sex"].map({"female": 0, "male": 1}).astype("int64")
    data["embarked"] = data["embarked"].map({"C": 0, "Q": 1, "S": 2}).astype("int64")
    data["pclass"] = data["pclass"].astype("int64")
    data[TARGET] = data[TARGET].astype("int64")
    data.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    return data


@st.cache_resource
def train_model(csv_mtime: float) -> tuple[RandomForestClassifier, float, int]:
    """讀取清理後 CSV，切分訓練與測試資料並訓練隨機森林。"""
    del csv_mtime  # 檔案更新時改變快取參數，觸發重新訓練。
    data = pd.read_csv(CSV_PATH)
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES],
        data[TARGET],
        test_size=0.2,
        random_state=42,
        stratify=data[TARGET],
    )
    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    model.fit(x_train, y_train)
    return model, model.score(x_test, y_test), len(data)


st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢", layout="centered")
st.title("🚢 鐵達尼號生存預測")
st.write(
    "輸入乘客資料，使用隨機森林模型預測生存可能性。這是依歷史資料訓練的示範模型，"
    "預測結果僅供學習參考。"
)

with st.spinner("正在準備資料並訓練模型…"):
    # 第一步：首次執行時由 GitHub 下載並清理；第二步：從 CSV 訓練模型。
    if not CSV_PATH.exists():
        prepare_dataset()
    model, accuracy, row_count = train_model(CSV_PATH.stat().st_mtime)

with st.expander("資料與模型說明"):
    st.markdown(
        f"""
        - 資料來源：GitHub 上的 seaborn Titanic CSV，共 **{row_count}** 筆乘客資料。
        - 清理方式：年齡與票價缺值以中位數補齊，登船港口缺值以眾數補齊；性別與港口轉為數字。
        - 清理後資料輸出至專案目錄的 `titanic_clean.csv`，模型再從 CSV 讀取資料。
        - 模型：隨機森林分類器，使用 80% 資料訓練、20% 資料測試。
        - 測試資料準確率：**{accuracy:.1%}**。此數值是示範指標，不代表實際事故中的預測保證。
        """
    )

st.subheader("輸入乘客資料")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        pclass_label = st.selectbox("船艙等級", ["一等艙", "二等艙", "三等艙"], index=2)
        sex_label = st.selectbox("性別", ["女性", "男性"])
        age = st.slider("年齡", min_value=0, max_value=80, value=29)
        fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.2, step=1.0)
    with col2:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        embarked_label = st.selectbox("登船港口", ["瑟堡（C）", "皇后鎮（Q）", "南安普敦（S）"])
    submitted = st.form_submit_button("預測生存可能性", type="primary", use_container_width=True)

if submitted:
    # 將表單選項轉成與訓練資料相同的數字編碼。
    pclass = {"一等艙": 1, "二等艙": 2, "三等艙": 3}[pclass_label]
    sex = {"女性": 0, "男性": 1}[sex_label]
    embarked = {"瑟堡（C）": 0, "皇后鎮（Q）": 1, "南安普敦（S）": 2}[embarked_label]
    passenger = pd.DataFrame(
        [[pclass, sex, age, sibsp, parch, fare, embarked]], columns=FEATURES
    )
    probability = float(model.predict_proba(passenger)[0][1])
    prediction = int(model.predict(passenger)[0])

    st.divider()
    if prediction == 1:
        st.success(f"模型預測：較可能生還。估計生還機率為 **{probability:.1%}**。")
    else:
        st.warning(f"模型預測：較可能未生還。估計生還機率為 **{probability:.1%}**。")
    st.caption("此預測依據歷史資料與模型估算，不能作為真實情境的判斷依據。")
