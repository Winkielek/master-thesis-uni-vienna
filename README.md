# master-thesis-uni-vienna

This project forms part of a master’s thesis "Forecasting Retailer Discount Strategies: A Comparative
Analysis of Econometric and Machine Learning Models" which aims on exploring how econometric and ML models can predict product-level discount events based on historical promotional data from major Austrian retailers.


| Step | Script | Description |
|------|---------|-------------|
| **Data Preparation** | `1_get_data.py` | Extracts and cleans raw offer data, filters valid retailers/products, builds weekly discount time series from marktguru data. |
| **Modeling** | `2_modelling.py` | Feature engineering (lags, rolling stats, decay, seasonality) and training of multiple models (Markov, AR-Logit, LPM, GEE, Logistic, Random Forest, LightGBM). |
| **Evaluation** | `3a_evaluation.py` | Evaluates models via AUC/PR/lift curves, retailer/category heatmaps, and seasonality & structural analyses. |
| **Interpretability** | `3b_interpretability.py` | Generates standardized coefficients and SHAP-based importance metrics; compares model feature relevance. |
