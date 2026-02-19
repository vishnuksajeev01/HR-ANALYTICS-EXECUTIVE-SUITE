# src/data_loader.py
import pandas as pd

def load_data(filepath='data/attrition.csv'):
    """Loads the dataset from the specified path."""
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found at {filepath}. Did you move 'attrition.csv' to the 'data' folder?")

def get_feature_lists():
    """Returns lists of numeric and categorical features."""
    numeric_features = [
        'Age', 'DailyRate', 'DistanceFromHome', 'HourlyRate', 'MonthlyIncome', 
        'MonthlyRate', 'NumCompaniesWorked', 'PercentSalaryHike', 'TotalWorkingYears', 
        'TrainingTimesLastYear', 'YearsAtCompany', 'YearsInCurrentRole', 
        'YearsSinceLastPromotion', 'YearsWithCurrManager'
    ]
    categorical_features = [
        'BusinessTravel', 'Department', 'EducationField', 'Gender', 
        'JobRole', 'MaritalStatus', 'OverTime'
    ]
    return numeric_features, categorical_features