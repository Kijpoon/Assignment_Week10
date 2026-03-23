import streamlit as st
import pickle
import numpy as np

# 1. ตั้งค่าหน้าเว็บ
st.set_page_config(page_title="Pen Digits Predictor", page_icon="✍️", layout="centered")

st.title("✍️ Pen Digits Classification App")
st.markdown("แอปพลิเคชันทำนายตัวเลขจากการเขียนด้วยโมเดล **Logistic Regression (SMOTE)**")
st.markdown("---")

# 2. โหลดโมเดลที่บันทึกไว้
@st.cache_resource
def load_model():
    with open('best_model_smote.pkl', 'rb') as f:
        return pickle.load(f)

try:
    model = load_model()
    st.success("✅ โหลดโมเดลสำเร็จพร้อมใช้งาน!")
except FileNotFoundError:
    st.error("❌ ไม่พบไฟล์ 'best_model_smote.pkl' กรุณาตรวจสอบว่าได้รันโค้ด Save โมเดลแล้ว")
    st.stop()

# 3. สร้าง UI รับค่า Features ทั้ง 16 ค่าจากผู้ใช้
st.subheader("กรอกพิกัดการลากเส้น (16 Features)")
st.caption("ข้อมูลชุดนี้คือจุดพิกัดการลากเมาส์/ปากกา (ค่าปกติ 0 - 100)")

# ใช้ st.columns แบ่งเป็น 4 คอลัมน์ให้ดูสวยงาม
cols = st.columns(4)
input_features = []

for i in range(16):
    with cols[i % 4]:
        val = st.number_input(f"Feature {i+1}", min_value=0.0, max_value=100.0, value=50.0, step=1.0)
        input_features.append(val)

st.markdown("---")

# 4. ปุ่มสำหรับกดทำนายผล
if st.button("🔍 ทำนายผล (Predict)", use_container_width=True):
    # แปลงข้อมูล 16 ตัวให้เป็น Numpy Array 2 มิติ (1 row, 16 columns)
    features_array = np.array(input_features).reshape(1, -1)

    # สั่งให้โมเดลทำนาย
    prediction = model.predict(features_array)
    probabilities = model.predict_proba(features_array)[0]
    confidence = max(probabilities) * 100

    # แสดงผลลัพธ์
    st.success(f"🎉 **ผลการทำนายคือตัวเลข:** `{prediction[0]}`")
    st.info(f"💡 ความมั่นใจของโมเดล: {confidence:.2f}%")


