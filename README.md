# Household Power Forecasting

基于过去 **90 天** 多变量日用电序列，分别预测未来 **90 天（短期）** 与 **365 天（长期）** 的家庭全局有功功率。  
短 / 长任务**独立训练**；统一采用无泄漏季节基线残差预测：`pred = y_base + Δ`。

## 数据

- `data/daily_power.csv`：由 UCI 分钟级用电聚合/填补得到  
- `data/weather.csv`：Météo-France 月天气经站际填补后展开到日  

## 三个模型（简述）

### 1. LSTM（`model.py`）
双向 LSTM 编码历史 + 单向 LSTM 解码未来，结合注意力与未来日历/天气协变量，在 `y_base` 上预测残差。  
结构简单，适合作序列基线；长期季节外推能力相对较弱。

### 2. Transformer（`model_transformer.py`）
Encoder–Decoder **并行多步解码**（非自回归）：日历/天气分路编码，经交叉注意力与局部卷积细化后输出残差；长期使用振幅软约束。  
长期季节形态稳定，短期曲线仍偏平滑。

### 3. MSTFN（`model_mstfn.py`）
多尺度时序融合网络：电力 Transformer、天气 CNN、日历 MLP **分路编码 + 门控融合**，再拆 **Trend / Residual** 两支修正基线。  
短期、长期综合指标与稳定性最好（五轮 mean±std）。

## 快速运行

```bash
# 单任务
python train.py --model lstm|transformer|mstfn --task short|long
python evaluate.py --model lstm|transformer|mstfn --task both

# 五轮短+长实验
bash submit_to_gpu.sh gpu02 lstm          # -> outputs/experiments/
bash submit_to_gpu.sh gpu02 transformer   # -> outputs/experiments_2/
bash submit_to_gpu.sh gpu02 mstfn         # -> outputs/experiments_3/
