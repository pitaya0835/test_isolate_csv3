import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import io

def extract_spectrum_data(image, x_range=(4000, 400), y_range=(0, 100)):
    # 1. 画像をグレースケールに変換
    img = np.array(image.convert('RGB'))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # 2. グラフの「枠」を自動検出して内側だけを切り出す (ROI)
    # SDBSのチャートは明確な四角い枠があるため、輪郭検出で座標を特定
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # 最大の四角形（グラフの枠）を取得
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        # 枠の線自体を含まないように数ピクセル内側をターゲットにする
        margin = 2
        crop_img = gray[y+margin : y+h-margin, x+margin : x+w-margin]
    else:
        # 検出失敗時は全体を使用
        crop_img = gray
        h, w = gray.shape

    # 3. チャート線（黒）を強調し、背景の薄いグリッドを飛ばす
    # 適応的二値化、または単純な強い二値化
    _, binary = cv2.threshold(crop_img, 100, 255, cv2.THRESH_BINARY_INV)

    height, width = binary.shape
    results = []

    # 4. X軸1ピクセルごとにY軸のピーク（最も低い透過率＝ピクセル値が上の点）を探索
    for i in range(width):
        column = binary[:, i]
        points = np.where(column == 255)[0]
        if len(points) > 0:
            # チャートは通常「線」なので、その列の平均または最下部を取得
            y_pixel = np.mean(points) 
            
            # 物理量へのスケーリング
            # X軸: Wavenumber (通常 左が大きい値、右が小さい値)
            wavenumber = x_range[0] - (i / width) * (x_range[0] - x_range[1])
            # Y軸: Transmittance (上が100, 下が0)
            transmittance = y_range[1] - (y_pixel / height) * (y_range[1] - y_range[0])
            
            results.append([wavenumber, transmittance])

    return pd.DataFrame(results, columns=['Wavenumber', 'Transmittance'])

# --- Streamlit UI ---
st.set_page_config(page_title="SDBS IR Digitizer", layout="wide")
st.title("🧪 IRチャート画像 → CSV変換ツール")

st.sidebar.header("1. 画像アップロード")
uploaded_file = st.sidebar.file_uploader("SDBSから取得した画像を選択してください", type=['png', 'jpg', 'jpeg'])

if uploaded_file:
    raw_image = Image.open(uploaded_file)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("アップロード画像")
        st.image(raw_image, use_container_width=True)
        
    with col2:
        st.subheader("設定")
        x_max = st.number_input("X軸 最大値 (左端)", value=4000)
        x_min = st.number_input("X軸 最小値 (右端)", value=400)
        y_max = st.number_input("Y軸 最大値 (上端 %)", value=100)
        y_min = st.number_input("Y軸 最小値 (下端 %)", value=0)
        
        if st.button("解析実行 🚀"):
            with st.spinner('画像を解析中...'):
                df = extract_spectrum_data(raw_image, (x_max, x_min), (y_max, y_min))
                
                st.session_state['df'] = df
                st.success("解析完了！")

    if 'df' in st.session_state:
        df = st.session_state['df']
        
        # プレビュー表示
        st.subheader("抽出データのプレビュー（散布図）")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.scatter(df['Wavenumber'], df['Transmittance'], s=1, color='coral', alpha=0.5)
        ax.set_xlabel("Wavenumber [cm⁻¹]")
        ax.set_ylabel("Transmittance [%]")
        ax.set_xlim(x_max, x_min) # IR特有の逆順軸
        ax.grid(True, linestyle='--')
        st.pyplot(fig)
        
        # CSVダウンロード
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="CSVファイルをダウンロード",
            data=csv_buffer.getvalue(),
            file_name="extracted_ir_data.csv",
            mime="text/csv"
        )
        
        st.dataframe(df.head(10))