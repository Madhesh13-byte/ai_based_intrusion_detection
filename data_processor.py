import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

class NetworkDataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_cicids_data(self, file_path):
        """Load CICIDS-2017 dataset"""
        try:
            data = pd.read_csv(file_path)
            # Common column name variations in CICIDS dataset
            if ' Label' in data.columns:
                data.rename(columns={' Label': 'Label'}, inplace=True)
            return data
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def clean_data(self, data):
        """Clean and preprocess network traffic data"""
        # Remove rows with infinite values
        data = data.replace([np.inf, -np.inf], np.nan)
        
        # Handle missing values
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        data[numeric_columns] = data[numeric_columns].fillna(0)
        
        # Remove duplicate rows
        data = data.drop_duplicates()
        
        return data
    
    def encode_categorical_features(self, data):
        """Encode categorical features"""
        categorical_columns = data.select_dtypes(include=['object']).columns
        
        for col in categorical_columns:
            if col != 'Label':  # Don't encode the target variable yet
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    data[col] = self.label_encoders[col].fit_transform(data[col].astype(str))
                else:
                    data[col] = self.label_encoders[col].transform(data[col].astype(str))
        
        return data
    
    def prepare_features_target(self, data):
        """Separate features and target variable"""
        if 'Label' in data.columns:
            # Encode target variable (BENIGN = 0, attacks = 1)
            y = data['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
            X = data.drop('Label', axis=1)
        else:
            X = data
            y = None
            
        return X, y
    
    def scale_features(self, X_train, X_test=None):
        """Scale numerical features"""
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def get_feature_names(self, data):
        """Get feature names after preprocessing"""
        processed_data = self.encode_categorical_features(data.copy())
        X, _ = self.prepare_features_target(processed_data)
        return X.columns.tolist()

def create_sample_data():
    """Create sample network traffic data for testing"""
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic network features
    data = {
        'Flow_Duration': np.random.exponential(1000, n_samples),
        'Total_Fwd_Packets': np.random.poisson(10, n_samples),
        'Total_Backward_Packets': np.random.poisson(8, n_samples),
        'Total_Length_of_Fwd_Packets': np.random.exponential(500, n_samples),
        'Total_Length_of_Bwd_Packets': np.random.exponential(400, n_samples),
        'Fwd_Packet_Length_Max': np.random.exponential(100, n_samples),
        'Fwd_Packet_Length_Min': np.random.exponential(50, n_samples),
        'Fwd_Packet_Length_Mean': np.random.exponential(75, n_samples),
        'Bwd_Packet_Length_Max': np.random.exponential(90, n_samples),
        'Bwd_Packet_Length_Min': np.random.exponential(45, n_samples),
        'Flow_Bytes_s': np.random.exponential(1000, n_samples),
        'Flow_Packets_s': np.random.exponential(10, n_samples),
        'Flow_IAT_Mean': np.random.exponential(100, n_samples),
        'Flow_IAT_Std': np.random.exponential(50, n_samples),
        'Flow_IAT_Max': np.random.exponential(200, n_samples),
        'Flow_IAT_Min': np.random.exponential(10, n_samples),
        'Fwd_IAT_Total': np.random.exponential(500, n_samples),
        'Fwd_IAT_Mean': np.random.exponential(50, n_samples),
        'Fwd_IAT_Std': np.random.exponential(25, n_samples),
        'Fwd_IAT_Max': np.random.exponential(100, n_samples),
        'Fwd_IAT_Min': np.random.exponential(5, n_samples),
        'Bwd_IAT_Total': np.random.exponential(400, n_samples),
        'Bwd_IAT_Mean': np.random.exponential(40, n_samples),
        'Bwd_IAT_Std': np.random.exponential(20, n_samples),
        'Bwd_IAT_Max': np.random.exponential(80, n_samples),
        'Bwd_IAT_Min': np.random.exponential(4, n_samples),
    }
    
    # Create labels (80% benign, 20% malicious)
    labels = ['BENIGN'] * int(0.8 * n_samples) + ['ATTACK'] * int(0.2 * n_samples)
    np.random.shuffle(labels)
    data['Label'] = labels
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    # Create and save sample data
    sample_data = create_sample_data()
    sample_data.to_csv('sample_network_data.csv', index=False)
    print("Sample network data created: sample_network_data.csv")
    print(f"Data shape: {sample_data.shape}")
    print(f"Label distribution:\n{sample_data['Label'].value_counts()}")