import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import io  # Required for Excel download
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="HR Analytics Executive Suite",
    page_icon="📊",
    layout="wide"
)

# --- LOAD DATA & MODEL ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/attrition.csv')
    except FileNotFoundError:
        try:
            df = pd.read_csv('attrition.csv')
        except:
            st.error("❌ Data file not found. Please put 'attrition.csv' in the 'data' folder.")
            return None
    return df

@st.cache_resource
def load_model():
    try:
        with open('models/model_pro.pkl', 'rb') as file:
            return pickle.load(file)
    except FileNotFoundError:
        try:
            with open('model_pro.pkl', 'rb') as file:
                return pickle.load(file)
        except:
            st.error("❌ Model file not found. Please run 'python -m src.model_trainer' first.")
            return None

data = load_data()
model = load_model()

if data is None or model is None:
    st.stop()

# --- TITLE ---
st.title("📊 HR Analytics Executive Dashboard")
st.markdown("Use the tabs below to navigate between Prediction, Data Analysis, Model Insights, and Bulk Operations.")

# --- TABS ---
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prediction Lab", "📈 Data Intelligence", "🤖 Model Logic", "📂 Batch Upload"])

# ==========================================
# TAB 1: PREDICTION LAB (Session State + Simulator)
# ==========================================
with tab1:
    st.header("Employee Retention Predictor")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Employee Profile")
        dept = st.selectbox("Department", ['Sales', 'Research & Development', 'Human Resources'])
        role = st.selectbox("Job Role", ['Sales Executive', 'Research Scientist', 'Laboratory Technician', 'Manufacturing Director', 'Healthcare Representative', 'Manager', 'Sales Representative', 'Research Director', 'Human Resources'])
        age = st.slider("Age", 18, 60, 30)
        income = st.slider("Monthly Income ($)", 1000, 20000, 5000, key="income_input")
        ot = st.radio("OverTime?", ['Yes', 'No'], horizontal=True, key="ot_input")
        years = st.slider("Years at Company", 0, 40, 5)
        
    with col2:
        st.subheader("Risk Analysis")
        input_data = pd.DataFrame({
            'Age': [age], 'DailyRate': [802], 'DistanceFromHome': [10], 'HourlyRate': [65], 
            'MonthlyIncome': [income], 'MonthlyRate': [14313], 'NumCompaniesWorked': [2], 
            'PercentSalaryHike': [15], 'TotalWorkingYears': [years + 2], 
            'TrainingTimesLastYear': [3], 'YearsAtCompany': [years], 
            'YearsInCurrentRole': [years - 1 if years > 1 else 0], 
            'YearsSinceLastPromotion': [1], 'YearsWithCurrManager': [years - 1 if years > 1 else 0], 
            'BusinessTravel': ['Travel_Rarely'], 'Department': [dept], 
            'EducationField': ['Life Sciences'], 'Gender': ['Male'], 
            'JobRole': [role], 'MaritalStatus': ['Married'], 'OverTime': [ot]
        })

        if 'prediction_run' not in st.session_state:
            st.session_state['prediction_run'] = False
            st.session_state['prediction_result'] = None
            st.session_state['probability_score'] = 0

        if st.button("🚀 Analyze Employee Risk", type="primary"):
            st.session_state['prediction_run'] = True
            st.session_state['prediction_result'] = model.predict(input_data)[0]
            st.session_state['probability_score'] = model.predict_proba(input_data)[0][1]

        if st.session_state['prediction_run']:
            prediction = st.session_state['prediction_result']
            probability = st.session_state['probability_score']
            
            st.write("### Attrition Probability")
            st.progress(int(probability * 100))
            
            if prediction == 1:
                st.error(f"⚠️ **HIGH RISK ALERT** \n\n This employee has a **{probability*100:.1f}%** chance of leaving.")
                
                st.divider()
                st.subheader("🛠️ Retention Strategy Planner (What-If Analysis)")
                st.info("Adjust the values below to simulate a retention package.")

                sim_col1, sim_col2 = st.columns(2)
                with sim_col1:
                    new_income = st.slider("Simulated New Salary", 1000, 25000, income, key="sim_income")
                with sim_col2:
                    new_ot = st.radio("Simulated OverTime", ['Yes', 'No'], index=0 if ot=='Yes' else 1, horizontal=True, key="sim_ot")
                
                sim_data = input_data.copy()
                sim_data['MonthlyIncome'] = new_income
                sim_data['OverTime'] = new_ot
                
                new_prob = model.predict_proba(sim_data)[0][1]
                diff = probability - new_prob
                
                st.write(f"**New Chance of Leaving:** {new_prob*100:.1f}% (Lower is Better)")
                
                if new_prob < 0.5:
                    st.success(f"✅ **Success!** Risk drops by {diff*100:.1f}%. This plan works!")
                elif diff > 0:
                    st.warning(f"📉 Risk reduced by {diff*100:.1f}%, but still high ({new_prob*100:.1f}%).")
                else:
                    st.write("Change the values above to see the impact.")
                    
            else:
                st.success(f"✅ **SAFE** \n\n This employee is likely to stay (Risk: {probability*100:.1f}%).")

# ==========================================
# TAB 2: DATA INTELLIGENCE
# ==========================================
with tab2:
    st.header("Company-Wide Data Analysis")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Employees", len(data))
    m2.metric("Attrition Rate", f"{data['Attrition'].value_counts(normalize=True)['Yes']*100:.1f}%")
    m3.metric("Avg Monthly Income", f"${data['MonthlyIncome'].mean():.0f}")
    st.divider()
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Attrition by Department")
        fig_dept = plt.figure(figsize=(6, 4))
        sns.countplot(x='Department', hue='Attrition', data=data, palette='viridis')
        st.pyplot(fig_dept)
    with c2:
        st.subheader("Income Distribution")
        fig_inc = plt.figure(figsize=(6, 4))
        sns.histplot(data=data, x='MonthlyIncome', hue='Attrition', kde=True, palette='magma')
        st.pyplot(fig_inc)

# ==========================================
# TAB 3: MODEL LOGIC
# ==========================================
with tab3:
    st.header("🤖 Model Logic & Performance")
    st.write("This section looks inside the 'Brain' of the AI to see how it thinks.")

    X = data.drop(['Attrition', 'EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1)
    y = data['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)

    col1, col2, col3 = st.columns(3)
    col1.metric("Model Accuracy", f"{acc*100:.2f}%", "Overall Correctness")
    col2.metric("Precision", f"{prec*100:.2f}%", "False Alarm Rate")
    col3.metric("Training Samples", len(data))
    st.divider()

    st.subheader("🔍 Key Drivers of Attrition")
    try:
        classifier = model.named_steps['classifier']
        preprocessor = model.named_steps['preprocessor']
        feature_names = preprocessor.get_feature_names_out()
        clean_names = [name.split('__')[-1] for name in feature_names]
        
        importances = classifier.feature_importances_
        feat_df = pd.DataFrame({'Feature': clean_names, 'Importance': importances})
        feat_df = feat_df.sort_values(by='Importance', ascending=False).head(10)

        st.bar_chart(feat_df.set_index('Feature'))
    except Exception as e:
        st.warning("Could not extract detailed feature importance.")

# ==========================================
# TAB 4: BATCH UPLOAD (With Whole Row Highlight)
# ==========================================
with tab4:
    st.header("📂 Bulk Employee Prediction")
    st.write("Upload a CSV file. The app will predict attrition and provide a **Color-Coded Excel Report**.")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"✅ File uploaded successfully! ({len(batch_df)} employees)")
            
            # Simple validation (check for a few key columns)
            required_cols = ['Age', 'Department', 'MonthlyIncome', 'OverTime']
            missing_cols = [col for col in required_cols if col not in batch_df.columns]
            
            if missing_cols:
                st.error(f"❌ Missing columns: {missing_cols}")
            else:
                if st.button("Run Batch Prediction"):
                    predictions = model.predict(batch_df)
                    probabilities = model.predict_proba(batch_df)[:, 1]
                    
                    batch_df['Attrition_Prediction'] = ['Yes' if p == 1 else 'No' for p in predictions]
                    batch_df['Risk_Score (%)'] = [round(prob * 100, 2) for prob in probabilities]
                    
                    # --- HIGHLIGHT LOGIC (Whole Row) ---
                    def highlight_row(row):
                        # If Attrition is Yes, color the whole row red
                        if row['Attrition_Prediction'] == 'Yes':
                            return ['background-color: #FFC7CE; color: #9C0006'] * len(row)
                        else:
                            return ['background-color: #C6EFCE; color: #006100'] * len(row)

                    st.success("✅ Prediction Complete! Previewing results below:")
                    # Apply style to every row (axis=1)
                    st.dataframe(batch_df.style.apply(highlight_row, axis=1))
                    
                    # --- EXCEL DOWNLOAD LOGIC ---
                    buffer = io.BytesIO()
                    # Use openpyxl engine to write colors to Excel
                    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                        (batch_df.style
                            .apply(highlight_row, axis=1)
                            .to_excel(writer, sheet_name='Predictions', index=False))
                        
                    st.download_button(
                        label="📥 Download Highlighted Excel Report",
                        data=buffer.getvalue(),
                        file_name='attrition_report_highlighted.xlsx',
                        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    )
        except Exception as e:
            st.error(f"An error occurred: {e}")