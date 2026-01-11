新能源风电领域数据集在机器学习的风电、风机预测或故障诊断等的应用
@[toc]

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7ea739f7e77849dbba46e3ca16c37e4f.png)

### **新能源风电领域数据集汇总表**

| **序号** | **数据集名称** | **数据内容描述** | **数据格式** | **主要用途** | **备注** |
|----------|----------------|------------------|--------------|--------------|----------|
| 1 | 风机叶片结冰预测数据集 | 包含温度、湿度、风速、功率曲线、叶片表面状态等用于预测叶片结冰的时序数据 | Excel 格式（.xlsx） | 叶片结冰预警、运行安全监控 | 适用于机器学习模型（如LSTM、XGBoost）进行趋势预测 |
| 2 | 风机叶片开裂预警数据集 | 振动信号、应变数据、运行工况、裂纹发展阶段等特征数据 | Excel 格式（.xlsx） | 叶片结构健康监测、裂纹早期预警 | 基于传感器数据的趋势分析与异常检测 |
| 3 | 风机叶片缺陷检测数据集 | 风机叶片表面缺陷（如裂缝、腐蚀、分层等）的图像及标注信息 | 图片（JPEG/PNG）+ XML 格式（PASCAL VOC） | 图像目标检测、缺陷识别 | 可用于 YOLO、Faster R-CNN 等模型训练 |
| 4 | 风机运行故障诊断数据集 | 风机SCADA系统运行数据，包括齿轮箱温度、发电机转速、振动、故障代码等 | Excel 格式（.xlsx） | 故障分类、运行状态诊断 | 常用于多分类模型或规则引擎诊断系统 |
| 5 | 风力电机异音AI诊断数据集 | 电机运行声音信号的特征提取数据或音频标签数据（如频谱特征） | Excel 格式（.xlsx） | 异常声音识别、声学AI诊断 | 可结合音频预处理用于声纹分类模型 |
| 6 | 龙源风力发电数据集 | 龙源电力旗下风电场的实际运行数据，可能包含发电量、设备状态、环境参数等 | Excel 格式（.xlsx） | 发电量预测、运维优化、能效分析 | 实际工业场景数据，适合大数据分析与建模 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/63809796c5044aa2be4b37b94e7319ab.png)

### **数据集特点总结**

- ✅ **覆盖全面**：涵盖**物理损伤**（结冰、开裂、缺陷）、**运行故障**、**声音异常**和**实际运行数据**等多个维度。
- ✅ **多模态数据**：包含**结构化数据**（Excel）、**图像数据**、**声音特征数据**，适合多种AI任务。
- ✅ **工业级应用**：数据来源于真实风电场景，可用于智慧运维、预测性维护、智能诊断等系统开发。

---

### **推荐使用方向**

| **任务类型** | **推荐数据集** |
|--------------|----------------|
| 图像缺陷检测 | 数据集3（图片+XML） |
| 时序预测/预警 | 数据集1、2、4 |
| 声音异常检测 | 数据集5 |
| 发电量预测/能效分析 | 数据集6 |
| 故障诊断系统 | 数据集4、6 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f1bfd6b505854976a70a8b91e11178c5.png)

1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/54b6b2d2c3f64b5d8c5f22954b811488.png)
1
使用 Python + 常用机器学习/深度学习库编写，可直接用于项目开发或二次开发。

---

### ✅ **数据集1：风机叶片结冰预测数据集（Excel格式）**

> **任务类型**：时序分类 / 回归预测（是否结冰）
> **推荐模型**：LSTM 或 XGBoost
> **特征**：温度、湿度、风速、功率等

```python
# ice_prediction_lstm.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# 1. 读取数据
df = pd.read_excel('ice_dataset.xlsx')  # 列：temp, humidity, wind_speed, power, ice_label
scaler = MinMaxScaler()
features = ['temp', 'humidity', 'wind_speed', 'power']
X = scaler.fit_transform(df[features])
y = df['ice_label'].values  # 0: 无结冰，1: 结冰

# 2. 构造时间序列（滑动窗口）
def create_sequences(X, y, seq_length=10):
    xs, ys = [], []
    for i in range(len(X) - seq_length):
        xs.append(X[i:i+seq_length])
        ys.append(y[i+seq_length])
    return np.array(xs), np.array(ys)

seq_length = 10
X_seq, y_seq = create_sequences(X, y, seq_length)

# 3. 构建 LSTM 模型
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(seq_length, X.shape[1])),
    LSTM(50),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 4. 训练
model.fit(X_seq, y_seq, epochs=50, batch_size=32, validation_split=0.2)
model.save('lstm_ice_prediction.h5')
```

---

### ✅ **数据集2：风机叶片开裂预警数据集（Excel格式）**

> **任务类型**：异常检测 / 早期预警
> **推荐模型**：Isolation Forest 或 Autoencoder

```python
# crack_warning_autoencoder.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

# 1. 读取数据
df = pd.read_excel('crack_warning.xlsx')  # 列：vibration, strain, rpm, temp, timestamp
X = df[['vibration', 'strain', 'rpm', 'temp']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 方法一：Isolation Forest（简单高效）
iso_forest = IsolationForest(contamination=0.1, random_state=42)
df['anomaly'] = iso_forest.fit_predict(X_scaled)
df['anomaly_score'] = iso_forest.decision_function(X_scaled)

# 方法二：Autoencoder（更精确）
autoencoder = Sequential([
    Dense(32, activation='relu', input_shape=(X_scaled.shape[1],)),
    Dense(16, activation='relu'),
    Dense(8, activation='relu'),
    Dense(16, activation='relu'),
    Dense(32, activation='relu'),
    Dense(X_scaled.shape[1])
])
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.fit(X_scaled, X_scaled, epochs=100, batch_size=32)

# 重构误差判断异常
reconstructions = autoencoder.predict(X_scaled)
mse = np.mean(np.power(X_scaled - reconstructions, 2), axis=1)
df['recon_error'] = mse
df['alert'] = mse > np.percentile(mse, 95)  # 阈值设定
```

---

### ✅ **数据集3：风机叶片缺陷检测数据集（图片 + XML）**

> **任务类型**：目标检测（裂缝、腐蚀等）
> **推荐模型**：YOLOv8

```python
# blade_defect_yolo.py
from ultralytics import YOLO
import os

# 1. 确保数据已转为 YOLO 格式，并有 data.yaml
# data.yaml 示例：
# train: ./images/train
# val: ./images/val
# nc: 3
# names: ['crack', 'corrosion', 'delamination']

# 2. 加载预训练模型
model = YOLO('yolov8s.pt')

# 3. 训练
results = model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='blade_defect_yolov8',
    device=0  # 使用 GPU
)

# 4. 推理示例
results = model.predict('test_image.jpg', save=True, conf=0.4)
```

---

### ✅ **数据集4：风机运行故障诊断数据集（Excel格式）**

> **任务类型**：多分类故障诊断
> **推荐模型**：XGBoost 或 Random Forest

```python
# fault_diagnosis_xgboost.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import xgboost as xgb

# 1. 读取数据
df = pd.read_excel('fault_diagnosis.xlsx')  # 包含 gear_temp, gen_rpm, vibration, fault_code 等
X = df.drop('fault_code', axis=1)
y = df['fault_code']

# 2. 划分数据
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. 训练 XGBoost
model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1)
model.fit(X_train, y_train)

# 4. 评估
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# 5. 保存模型
import joblib
joblib.dump(model, 'xgboost_fault_model.pkl')
```

---

### ✅ **数据集5：风力电机异音AI诊断数据集（Excel格式）**

> **任务类型**：声音异常分类
> **推荐模型**：MLP 或 1D-CNN（若为频谱特征）

```python
# abnormal_sound_mlp.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# 1. 假设 Excel 包含 MFCC 特征（mfcc_1 ~ mfcc_13）、频谱质心、带宽等
df = pd.read_excel('abnormal_sound.xlsx')
X = df.drop('label', axis=1).values
y = LabelEncoder().fit_transform(df['label'])

# 2. 构建 MLP 模型
model = Sequential([
    Dense(128, activation='relu', input_shape=(X.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(len(np.unique(y)), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(X, y, epochs=100, batch_size=32, validation_split=0.2)

model.save('mlp_sound_diagnosis.h5')
```

---

### ✅ **数据集6：龙源风力发电数据集（Excel格式）**

> **任务类型**：发电量预测（回归）
> **推荐模型**：LightGBM 或 LSTM

```python
# longyuan_power_prediction.py
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. 读取数据
df = pd.read_excel('longyuan_wind_data.xlsx')  # 包含 wind_speed, direction, temp, humidity, power_output
X = df[['wind_speed', 'direction', 'temp', 'humidity']]
y = df['power_output']

# 2. 划分训练集/测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. LightGBM 回归模型
train_data = lgb.Dataset(X_train, label=y_train)
params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9
}

model = lgb.train(params, train_data, num_boost_round=100)
y_pred = model.predict(X_test)

# 4. 评估
print(f"RMSE: {mean_squared_error(y_test, y_pred, squared=False):.2f}")
print(f"R²: {r2_score(y_test, y_pred):.4f}")

# 5. 保存模型
model.save_model('lgb_power_prediction.txt')
```

---

## ✅ 总结：六大数据集模型推荐一览表

| 数据集 | 任务类型 | 推荐模型 | 代码文件 |
|--------|----------|----------|----------|
| 1. 叶片结冰预测 | 时序分类 | LSTM | `ice_prediction_lstm.py` |
| 2. 叶片开裂预警 | 异常检测 | Autoencoder / Isolation Forest | `crack_warning_autoencoder.py` |
| 3. 叶片缺陷检测 | 目标检测 | YOLOv8 | `blade_defect_yolo.py` |
| 4. 运行故障诊断 | 多分类 | XGBoost | `fault_diagnosis_xgboost.py` |
| 5. 电机异音诊断 | 声音分类 | MLP / 1D-CNN | `abnormal_sound_mlp.py` |
| 6. 龙源发电数据 | 回归预测 | LightGBM / LSTM | `longyuan_power_prediction.py` |

---

> 📌 **使用建议**：
> - 所有代码均需先安装对应库（如 `pip install pandas scikit-learn xgboost lightgbm tensorflow ultralytics`）
> - 实际使用时请根据数据列名、路径、类别数量进行调整

以上文字及代码仅供参考

