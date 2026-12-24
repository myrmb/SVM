import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path

# --- 配置部分 ---
# 假设 svm_model.pkl 在当前脚本同级目录下
MODEL_PATH = Path(__file__).resolve().with_name("svm_model.pkl")

# 定义特征名称，必须与训练模型时的列名完全一致
FEATURE_NAMES = [
    "BMI",
    "Number.of.staplers",
    "Ondansetron",
    "Sex",
    "Chest.drains"
]

# --- 加载模型 ---
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

if model is None:
    st.stop()

# --- 页面设置 ---
st.set_page_config(page_title="Postoperative CRP Risk Predictor", page_icon="🩺")
st.title("Postoperative CRP Risk Predictor")

st.markdown("""
Please enter the patient's clinical data below to predict the risk of elevated postoperative CRP.
""")

# --- 输入界面 ---
st.subheader("Patient Data Input")

# 1. BMI (连续变量)
bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=60.0, value=24.0, step=0.1)

# 2. Number of staplers (连续变量/计数)
num_staplers = st.number_input("Number of staplers", min_value=0.0, max_value=50.0, value=0.0, step=1.0)

# 3. Ondansetron (连续变量/剂量)
ondansetron = st.number_input("Ondansetron dose (mg)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)

# 4. Sex (分类变量: 0=Female, 1=Male)
sex = st.selectbox(
    "Sex", 
    options=[0, 1], 
    format_func=lambda x: "Female (0)" if x == 0 else "Male (1)"
)

# 5. Chest drains (连续变量/计数)
chest_drains = st.number_input("Chest drains", min_value=0.0, max_value=10.0, value=0.0, step=1.0)

# --- 数据预处理 ---
# 构建 DataFrame，列名顺序必须与 FEATURE_NAMES 一致
input_data = {
    "BMI": bmi,
    "Sex": sex,
    "Number.of.staplers": num_staplers,
    "Ondansetron": ondansetron,
    "Chest.drains": chest_drains
}
features_df = pd.DataFrame([input_data], columns=FEATURE_NAMES)

# --- 预测按钮 ---
if st.button("Predict Risk"):
    try:
        # 1. 进行预测
        predicted_class = model.predict(features_df)[0]
        predicted_proba = model.predict_proba(features_df)[0]
        
        # 获取预测类别的概率
        # model.classes_ 通常是 [0, 1]
        class_index = int(np.flatnonzero(model.classes_ == predicted_class)[0])
        probability = float(predicted_proba[class_index])

        # 2. 显示结果
        st.markdown("---")
        st.subheader("Prediction Results")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Predicted Class", value=int(predicted_class))
        with col2:
            st.metric(label=f"Probability (Class {int(predicted_class)})", value=f"{probability:.2%}")

        # 3. 给出建议
        if predicted_class == 1:
            st.warning(
                f"**High Risk Alert**: The model predicts a high risk of elevated CRP (Probability: {probability:.1%}). "
                "Please consult your healthcare provider for further evaluation and monitoring."
            )
        else:
            st.success(
                f"**Low Risk**: The model predicts a low risk of elevated CRP (Probability: {probability:.1%}). "
                "Continue routine postoperative care."
            )

        # 4. SHAP 解释性分析
        st.markdown("---")
        st.subheader("Model Interpretation (SHAP)")
        st.write("The following plot shows how each feature contributed to the prediction.")

        # 使用 KernelExplainer 适用于 SVM
        # 背景数据使用模型的支持向量，如果没有则使用当前输入作为简单背景
        background = getattr(model, "support_vectors_", features_df.values)
        
        # 初始化解释器
        explainer = shap.KernelExplainer(model.predict_proba, background)
        
        # 计算 SHAP 值
        # nsamples='auto' 让 SHAP 自动决定采样次数以平衡速度和精度
        shap_values = explainer.shap_values(features_df, nsamples="auto")

        # 处理 SHAP 输出格式
        # 对于二分类，shap_values 可能是一个列表 [class_0_shap, class_1_shap] 或者一个数组
        if isinstance(shap_values, list):
            # 取出预测类别对应的 SHAP 值
            shap_vals_for_class = np.asarray(shap_values[class_index])[0]
        else:
            shap_values_arr = np.asarray(shap_values)
            if shap_values_arr.ndim == 3:
                # Shape: (1, n_features, n_classes)
                shap_vals_for_class = shap_values_arr[0, :, class_index]
            else:
                # Shape: (1, n_features) or similar
                shap_vals_for_class = shap_values_arr[0]

        # 获取基准值 (Expected Value)
        expected_value = np.asarray(explainer.expected_value)
        if expected_value.ndim > 0:
            base_value = float(expected_value[class_index])
        else:
            base_value = float(expected_value)

        # 绘制 Force Plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        shap.force_plot(
            base_value=base_value,
            shap_values=shap_vals_for_class,
            features=features_df.iloc[0],
            feature_names=FEATURE_NAMES,
            matplotlib=True,
            show=False,
            ax=ax
        )
        
        # 调整布局并显示
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.exception(e)
