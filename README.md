# Hazardous Asteroid Prediction (ANN)

Binary classification on NASA Near-Earth Object data (`neo.csv`, 90,836 rows). The target is `hazardous`.

## Workflow
EDA, preprocessing (StandardScaler, OneHotEncoder), 80/20 stratified split, Keras ANN with EarlyStopping,
ModelCheckpoint and Dropout experiments, evaluation with precision, recall, F1 and PR-AUC.

## Run
1. Run `ANN_completed.ipynb` to create `ann_model.keras`, `preprocessor.pkl`, `config.json` and `requirements.txt`.
2. Put those files next to `app.py`.
3. `pip install -r requirements.txt`
4. `streamlit run app.py`
