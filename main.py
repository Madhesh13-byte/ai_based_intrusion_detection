import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

class IntrusionDetectionSystem:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def load_data(self, file_path):
        """Load network traffic data"""
        try:
            data = pd.read_csv(file_path)
            return data
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return None
    
    def preprocess_data(self, data):
        """Preprocess the network traffic data"""
        # Remove non-numeric columns and handle missing values
        numeric_data = data.select_dtypes(include=[np.number])
        numeric_data = numeric_data.fillna(0)
        
        # Separate features and target
        if 'Label' in data.columns:
            X = numeric_data.drop('Label', axis=1, errors='ignore')
            y = data['Label']
        else:
            X = numeric_data
            y = None
            
        return X, y
    
    def train_model(self, X, y):
        """Train the Random Forest model"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        
        self.is_trained = True
        return classification_report(y_test, y_pred), confusion_matrix(y_test, y_pred)
    
    def predict(self, X):
        """Make predictions on new data"""
        if not self.is_trained:
            return None
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        return predictions, probabilities
    
    def save_model(self, model_path="intrusion_model.pkl"):
        """Save the trained model"""
        if self.is_trained:
            joblib.dump({'model': self.model, 'scaler': self.scaler}, model_path)
            return True
        return False
    
    def load_model(self, model_path="intrusion_model.pkl"):
        """Load a pre-trained model"""
        try:
            loaded = joblib.load(model_path)
            self.model = loaded['model']
            self.scaler = loaded['scaler']
            self.is_trained = True
            return True
        except:
            return False

def main():
    st.title("AI-Based Network Intrusion Detection System")
    st.sidebar.title("Navigation")
    
    # Initialize system
    if 'ids' not in st.session_state:
        st.session_state.ids = IntrusionDetectionSystem()
    
    page = st.sidebar.selectbox("Choose a page", ["Home", "Train Model", "Real-time Detection", "Model Info"])
    
    if page == "Home":
        st.header("Welcome to AI-Based Intrusion Detection System")
        st.write("""
        This system uses machine learning to detect network intrusions and anomalies.
        
        Features:
        - Random Forest classifier for high accuracy
        - Real-time network traffic analysis
        - Model training and evaluation
        - Threat classification and reporting
        """)
        
    elif page == "Train Model":
        st.header("Train Intrusion Detection Model")
        
        uploaded_file = st.file_uploader("Upload training data (CSV)", type=['csv'])
        
        if uploaded_file:
            data = pd.read_csv(uploaded_file)
            st.write("Data Preview:")
            st.dataframe(data.head())
            
            if st.button("Train Model"):
                with st.spinner("Training model..."):
                    X, y = st.session_state.ids.preprocess_data(data)
                    
                    if y is not None:
                        report, cm = st.session_state.ids.train_model(X, y)
                        
                        st.success("Model trained successfully!")
                        st.text("Classification Report:")
                        st.text(report)
                        
                        st.text("Confusion Matrix:")
                        st.write(cm)
                        
                        # Save model
                        if st.session_state.ids.save_model():
                            st.success("Model saved successfully!")
                    else:
                        st.error("No target variable 'Label' found in data")
    
    elif page == "Real-time Detection":
        st.header("Real-time Intrusion Detection")
        
        if not st.session_state.ids.is_trained:
            if os.path.exists("intrusion_model.pkl"):
                if st.session_state.ids.load_model():
                    st.success("Pre-trained model loaded!")
                else:
                    st.error("Failed to load model")
            else:
                st.warning("No trained model found. Please train a model first.")
                return
        
        uploaded_file = st.file_uploader("Upload network traffic data for detection", type=['csv'])
        
        if uploaded_file:
            data = pd.read_csv(uploaded_file)
            st.write("Data Preview:")
            st.dataframe(data.head())
            
            if st.button("Detect Intrusions"):
                with st.spinner("Analyzing traffic..."):
                    X, _ = st.session_state.ids.preprocess_data(data)
                    predictions, probabilities = st.session_state.ids.predict(X)
                    
                    # Create results dataframe
                    results = data.copy()
                    results['Prediction'] = predictions
                    results['Threat_Probability'] = probabilities.max(axis=1)
                    
                    # Show results
                    st.subheader("Detection Results")
                    
                    # Summary
                    intrusion_count = sum(predictions == 1) if 1 in predictions else 0
                    normal_count = len(predictions) - intrusion_count
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Normal Traffic", normal_count)
                    with col2:
                        st.metric("Intrusions Detected", intrusion_count)
                    
                    # Detailed results
                    st.dataframe(results[['Prediction', 'Threat_Probability']])
                    
                    # Alerts for high-risk traffic
                    high_risk = results[results['Threat_Probability'] > 0.8]
                    if not high_risk.empty:
                        st.error(f"⚠️ {len(high_risk)} high-risk connections detected!")
                        st.dataframe(high_risk)
    
    elif page == "Model Info":
        st.header("Model Information")
        
        if st.session_state.ids.is_trained:
            st.success("✅ Model is trained and ready")
            
            if hasattr(st.session_state.ids.model, 'feature_importances_'):
                st.subheader("Feature Importance")
                importances = st.session_state.ids.model.feature_importances_
                st.bar_chart(importances)
        else:
            st.warning("❌ No trained model available")
            
        st.subheader("System Requirements")
        st.write("""
        - Python 3.7+
        - scikit-learn
        - pandas
        - numpy
        - streamlit
        - joblib
        """)

if __name__ == "__main__":
    main()