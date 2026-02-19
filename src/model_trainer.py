# src/model_trainer.py
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier
from src.data_loader import load_data, get_feature_lists

def train_and_save_model(data_path='data/attrition.csv', model_path='models/model_pro.pkl'):
    # 1. Load Data
    df = load_data(data_path)
    
    # 2. Prepare X and y
    X = df.drop(['Attrition', 'EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1)
    y = df['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)
    
    # 3. Get Feature Lists
    numeric_features, categorical_features = get_feature_lists()
    
    # 4. Build Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(use_label_encoder=False, eval_metric='logloss'))
    ])
    
    # 5. Train
    print("Training XGBoost Model...")
    pipeline.fit(X, y)
    
    # 6. Save
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    
    print(f"Model saved to {model_path}")
    return pipeline

if __name__ == "__main__":
    train_and_save_model()