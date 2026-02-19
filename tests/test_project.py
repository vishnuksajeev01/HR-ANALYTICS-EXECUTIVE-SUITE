# tests/test_project.py
import pytest
import pandas as pd
import os
from src.data_loader import load_data, get_feature_lists
from src.model_trainer import train_and_save_model

# 1. Test Data Loading
def test_data_loader():
    """Test if data loads correctly and isn't empty."""
    # Ensure dummy data exists or point to real data
    assert os.path.exists('data/attrition.csv'), "Data file missing!"
    df = load_data('data/attrition.csv')
    assert not df.empty, "Dataset is empty"
    assert 'Attrition' in df.columns, "Target column 'Attrition' missing"

# 2. Test Feature Definitions
def test_features():
    """Test if we defined our columns correctly."""
    num, cat = get_feature_lists()
    assert 'Age' in num
    assert 'Department' in cat
    assert len(num) > 0
    assert len(cat) > 0

# 3. Test Model Training (Integration Test)
def test_model_training():
    """Test if the model trains without crashing and saves the file."""
    model = train_and_save_model(model_path='models/test_model.pkl')
    
    # Check if file was created
    assert os.path.exists('models/test_model.pkl')
    
    # Check if model can predict
    # Create a dummy row of data (using the first row of real data for simplicity)
    df = load_data('data/attrition.csv')
    X_sample = df.drop(['Attrition', 'EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1).iloc[[0]]
    
    prediction = model.predict(X_sample)
    assert prediction[0] in [0, 1], "Prediction should be 0 or 1"