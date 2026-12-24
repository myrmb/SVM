import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path

# --- 配置部分 ---
MODEL_PATH = Path(__file__).resolve().with_name("svm_model.pkl")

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

# --- 自动获取模型期望的特征名称 ---
try:
    # Sklearn 1.0+ 通常在 feature_names_in_ 属性中存储训练时的列名
    MODEL_FEATURE_NAMES = list(model.feature_names_in_)
except AttributeError:
    # 备选方案：如果模型没有该属性，使用手动定义的顺序
    MODEL_FEATURE_NAMES = [
        "BMI",
        "Sex",
        "Number.of.staplers",
        "Ondansetron",
        "Chest.drains"
    ]

# --- 页面设置 ---
st.set_page_config(page_title="Postoperative CRP Risk Predictor", page_icon="🩺")
st.title("Postoperative CRP Risk Predictor")

st.markdown("""
Please enter the patient's clinical data below. 
""")

# --- 输入界面 ---
st.subheader("Patient Data Input")

# 定义输入字段与模型列名的映射关系
input_mapping = {
    "BMI": {"label": "BMI (kg/m²)", "type": "number", "min": 10, "max": 80, "val": 24.0},
    "Number.of.staplers": {"label": "Number of staplers", "type": "number", "min": 0, "max": 50, "val": 0.0},
    "Ondansetron": {"label": "Ondansetron dose (mg)", "type": "number", "min": 0, "max": 100, "val": 0.0},
    "Sex": {"label": "Gender (0=Female, 1=Male)", "type": "select", "options": [0, 1]},
    "Chest.drains": {"label": "Chest drains", "type": "number", "min": 0, "max": 10, "val": 0.0}
}

user_inputs = {}

# 按照模型期望的顺序生成输入框，确保用户输入的逻辑顺序正确
for col_name in MODEL_FEATURE_NAMES:
    if col_name in input_mapping:
        config = input_mapping[col_name]
        if config["type"] == "number":
            # 根据变量类型决定步长
            step = 1.0 if col_name in ["Number.of.staplers", "Chest.drains"] else 0.1
            val = st.number_input(
                config["label"], 
                min_value=float(config["min"]), 
                max_value=float(config["max"]), 
                value=float(config["val"]), 
                step=step
            )
        elif config["type"] == "select":
            val = st.selectbox(
                config["label"], 
                options=config["options"], 
                format_func=lambda x: "Female (0)" if x == 0 else "Male (1)"
            )
        user_inputs[col_name] = val
    else:
        # 处理未知特征
        st.warning(f"Unknown feature '{col_name}' found in model. Setting to 0.")
        user_inputs[col_name] = 0.0

# --- 数据预处理 ---
# 严格按照 MODEL_FEATURE_NAMES 的顺序构建 DataFrame
features_df = pd.DataFrame([user_inputs], columns=MODEL_FEATURE_NAMES)

# --- 预测按钮 ---
if st.button("Predict Risk"):
    try:
        # 1. 进行预测
        predicted_class = model.predict(features_df)[0]
        predicted_proba = model.predict_proba(features_df)[0]
        
        # 获取预测类别的概率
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
                "Please consult your healthcare provider for further evaluation."
            )
        else:
            st.success(
                f"**Low Risk**: The model predicts a low risk of elevated CRP (Probability: {probability:.1%}). "
                "Continue routine postoperative care."
            )

        # 4. SHAP 解释性分析
        st.markdown("---")
        st.subheader("Model Interpretation (SHAP)")
        
        # 使用 KernelExplainer 适用于 SVM
        background = getattr(model, "support_vectors_", features_df.values)
        explainer = shap.KernelExplainer(model.predict_proba, background)
        
        # 计算 SHAP 值
        shap_values = explainer.shap_values(features_df, nsamples="auto")

        # 处理 SHAP 输出格式
        if isinstance(shap_values, list):
            shap_vals_for_class = np.asarray(shap_values[class_index])[0]
        else:
            shap_values_arr = np.asarray(shap_values)
            if shap_values_arr.ndim == 3:
                shap_vals_for_class = shap_values_arr[0, :, class_index]
            else:
                shap_vals_for_class = shap_values_arr[0]

        # 获取基准值
        expected_value = np.asarray(explainer.expected_value)
        base_value = float(expected_value[class_index]) if expected_value.ndim > 0 else float(expected_value)

# 为了显示友好名称，我们创建一个映射
        display_names = {
            "BMI": "BMI",
            "Sex": "Sex",
            "Number.of.staplers": "Stapler Number",
            "Ondansetron": "Ondansetron",
            "Chest.drains": "Chest Drains"
        }
        
        # 准备用于绘图的数据和名称
        plot_features = features_df.iloc[0].rename(index=display_names)
        plot_feature_names = [display_names.get(c, c) for c in features_df.columns]

        # 调用 force_plot，注意：不要传 ax 参数
        shap.force_plot(
            base_value=base_value,
            shap_values=shap_vals_for_class,
            features=plot_features,
            feature_names=plot_feature_names,
            matplotlib=True,
            show=False
        )
        
        # 获取当前活跃的 figure 并显示在 Streamlit 中
        fig = plt.gcf()
        ax = fig.gca()

        target_labels = {"BMI", "Sex", "Stapler Number", "Ondansetron", "Chest Drains"}
        for txt in ax.texts:
            s = txt.get_text().strip()
            if s in target_labels:
                txt.set_rotation(45)
                txt.set_ha("right")

        fig.set_size_inches(14, 5)
        st.pyplot(fig)
        plt.close(fig)



    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.exception(e)
