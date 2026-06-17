# 旅游大数据预测系统

基于高德地图旅游数据（8 城市、4 品类、62,200 条用户行为记录）的预测模型开发。

## 三大任务

| 任务 | 推荐模型 | 核心指标 |
|------|---------|---------|
| 景点客流预测 | XGBoost | RMSE = 99.5, R² = 0.750 |
| 消费预测 | 两阶段 XGBoost（分类 + 回归）| F1 = 0.891, R² = 0.725 |
| 客源地预测 | XGBoost + Markov 稳态分布 | RMSE = 2.96 |

## 模型列表

训练了 14 个模型：XGBoost × 6 / LightGBM × 1 / LSTM × 1 / ARIMA × 1 / Markov × 1 / 编码器 × 3 / 其他 × 1

## 关键发现

1. **用户画像特征最关键** — 消融实验移除后 R² 从 0.75 跌至 0.16
2. **节假日效应显著** — 特征重要性排第二（19.2%）
3. **零膨胀必须显式处理** — 两阶段模型优于直接回归

## 运行

```bash
pip install jupyter xgboost lightgbm scikit-learn pandas numpy matplotlib seaborn
jupyter notebook
```


## 项目结构

```
ZY/
├── zy.ipynb                      # [Phase 1] 数据采集与EDA
├── prediction_models.ipynb       # [Phase 2] 预测模型开发
├── model_evaluation.ipynb        # [Phase 3] 模型测试与评估
├── amap_travel_raw.csv           # 原始数据 (62,200条)
├── models/                       # 训练好的模型 (14个)
│   ├── xgb_tourist_flow.pkl          # ★ 客流预测: XGBoost (R²=0.75)
│   ├── xgb_consume_classifier.pkl    # ★ 消费分类: XGBoost (F1=0.89)
│   ├── xgb_consume_regressor.pkl     # ★ 消费回归: XGBoost (R²=0.72)
│   ├── lgb_consume_regressor.pkl     # 消费预测: LightGBM Tweedie
│   ├── xgb_city_flow.pkl             # 客源地预测: XGBoost
│   ├── lstm_flow.pth                 # LSTM客流模型 (PyTorch)
│   ├── transition_matrix.pkl         # 城市转移矩阵
│   ├── city_trends.pkl               # 城市趋势分析
│   └── le_*.pkl                      # 编码器文件
└── output/                       # 输出图表与评估报告 (46个文件)
    ├── final_evaluation_report.txt    # ★ 最终评估报告
    ├── model_decision_matrix.csv/png  # ★ 模型选型矩阵
    ├── model_radar_comparison.png     # ★ 模型综合雷达图
    ├── consume_ablation_study.png     # ★ 消融实验: 用户特征最关键
    ├── eda/                           # EDA阶段图表 (6张)
    └── *.csv / *.png                  # 各模型评估数据与可视化
```

## 快速运行

```bash
pip install pandas numpy matplotlib seaborn xgboost lightgbm statsmodels scikit-learn torch nbformat
cd ZY
# 按顺序运行: zy.ipynb → prediction_models.ipynb → model_evaluation.ipynb
```

## 三任务总结

| 任务 | 推荐模型 | 核心指标 |
|------|---------|---------|
| 景点客流预测 | XGBoost | RMSE=99.5, R²=0.750 |
| 消费预测 | 两阶段XGBoost | F1=0.891(分类), R²=0.725(回归) |
| 客源地预测 | XGBoost + Markov | RMSE=2.96, 稳态分布 |

## 关键发现

1. **用户画像特征最关键**: 消融实验移除后R²从0.75跌至0.16
2. **零膨胀必须显式处理**: 两阶段模型优于直接回归
3. **节假日效应显著**: 特征重要性排第二(19.2%)
4. **XGBoost综合最优**: 精度、速度、可解释性全面领先
