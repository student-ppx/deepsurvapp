import deepsurvk   # 必须在加载模型之前导入
import os
import pickle
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from sklearn.preprocessing import StandardScaler

# 设置 TensorFlow 日志级别（可选）
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)

# ------------------- 加载模型和 Scaler -------------------
# 注意：请将 model.h5 和 scaler.pkl 放在与 app.py 相同的目录下
MODEL_PATH = 'model.h5'
SCALER_PATH = 'scaler.pkl'

# 加载 Keras 模型
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# 加载 StandardScaler
with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

# 定义特征名称（与训练时一致，顺序必须相同）
FEATURE_NAMES = [
    'Renalinsufficiency',  # 肾功能不全 (0/1)
    'AMItype',             # 心梗类型 (1/2)
    'Hb',                  # 血红蛋白 (g/L)
    'AST',                 # 天冬氨酸转氨酶 (U/L)
    'TG',                  # 甘油三酯 (mmol/L)
    'LVEF',                # 左心室射血分数 (1/2/3)
    'CLBBB'                # 完全性左束支传导阻滞 (0/1)
]

# ------------------- 路由 -------------------
@app.route('/')
def index():
    """显示前端页面"""
    return render_template('index.html', feature_names=FEATURE_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    """
    接收前端 POST 的 JSON 数据，返回风险比
    请求格式：{"features": [val1, val2, ..., val7]}
    """
    try:
        data = request.get_json()
        if not data or 'features' not in data:
            return jsonify({'error': 'Missing features'}), 400

        features = data['features']
        if len(features) != 7:
            return jsonify({'error': f'Expected 7 features, got {len(features)}'}), 400

        # 转换为 numpy 数组并 reshape 为 (1,7)
        X = np.array(features, dtype=np.float32).reshape(1, -1)

        # ---- 标准化 ----
        X_scaled = scaler.transform(X)

        # ---- 预测 ----
        # DeepSurvK 的 predict 返回 log-hazard (shape: (1,1))
        log_hazard = model.predict(X_scaled, verbose=0)
        hazard_ratio = float(np.exp(log_hazard[0][0]))  # 风险比

        return jsonify({
            'log_hazard': float(log_hazard[0][0]),
            'hazard_ratio': hazard_ratio,
            'interpretation': f'风险是平均水平的 {hazard_ratio:.3f} 倍'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # 生产环境中请使用 Gunicorn 或 Waitress，不要使用 debug=True
    app.run(host='0.0.0.0', port=5000, debug=False)