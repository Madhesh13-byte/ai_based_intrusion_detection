

# AI-Based Network Intrusion Detection System
🔗 [Live Demo](https://aibasedintrusiondetection-altl6e2ao8ppohoj26oyvl.streamlit.app/)
A comprehensive machine learning-based network intrusion detection system built with Python and Streamlit.

## Features

- **Multiple ML Algorithms**: Random Forest, Gradient Boosting, SVM, Neural Networks
- **Real-time Detection**: Analyze network traffic in real-time
- **Interactive Web Interface**: User-friendly Streamlit dashboard
- **Model Training & Evaluation**: Train custom models on your data
- **Feature Importance Analysis**: Understand which features matter most
- **CICIDS-2017 Dataset Support**: Compatible with standard intrusion detection datasets

## Installation

1. **Clone or download the project files**

2. **Install Python 3.7 or higher**
   - Download from: https://www.python.org/downloads/

3. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

1. **Run the application**:
   ```bash
   streamlit run main.py
   ```

2. **Open your browser** and go to `http://localhost:8501`

3. **Generate sample data** (for testing):
   ```bash
   python data_processor.py
   ```

## Usage Guide

### 1. Training a Model

1. Navigate to the "Train Model" page
2. Upload your network traffic data (CSV format)
3. Click "Train Model" to start training
4. View performance metrics and save the model

### 2. Real-time Detection

1. Go to the "Real-time Detection" page
2. Upload network traffic data for analysis
3. Click "Detect Intrusions" to analyze the data
4. View detection results and threat probabilities

### 3. Model Information

- Check model status and performance
- View feature importance rankings
- Monitor system requirements

## Data Format

The system expects CSV files with network traffic features. For CICIDS-2017 dataset:

- Features: Flow duration, packet counts, byte counts, IAT statistics, etc.
- Target: 'Label' column with 'BENIGN' for normal traffic, attack names for malicious traffic

### Sample Data Structure:
```
Flow_Duration,Total_Fwd_Packets,Total_Backward_Packets,...,Label
120000,10,8,...,BENIGN
50000,100,2,...,DDoS
```

## Supported Datasets

- **CICIDS-2017**: https://www.unb.ca/cic/datasets/ids-2017.html
- **Custom datasets** with similar network flow features

## Model Performance

The system typically achieves:
- **Accuracy**: 95-99%
- **Precision**: 90-98%
- **Recall**: 85-95%
- **F1-Score**: 90-96%

*Performance varies based on dataset quality and attack types*

## Architecture

```
├── main.py                 # Streamlit web application
├── data_processor.py       # Data preprocessing utilities
├── model_trainer.py        # ML model training and evaluation
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Advanced Usage

### Command Line Training

```bash
python model_trainer.py
```

This will:
- Generate sample data
- Train multiple models
- Compare performance
- Save the best model

### Custom Model Training

```python
from model_trainer import IntrusionDetectionModel
from data_processor import NetworkDataProcessor

# Load and preprocess data
processor = NetworkDataProcessor()
data = processor.load_cicids_data('your_data.csv')
data = processor.clean_data(data)
X, y = processor.prepare_features_target(data)

# Train model
model = IntrusionDetectionModel('random_forest')
results = model.train(X, y)

# Save model
model.save_model('my_model.pkl')
```

## Troubleshooting

### Common Issues

1. **Import Errors**:
   - Ensure all packages are installed: `pip install -r requirements.txt`

2. **Data Loading Issues**:
   - Check CSV format and column names
   - Ensure 'Label' column exists for training data

3. **Memory Issues**:
   - Reduce dataset size for large files
   - Use data sampling for initial testing

4. **Model Performance**:
   - Check data quality and balance
   - Try different algorithms
   - Adjust hyperparameters

### Performance Optimization

- Use feature selection for large datasets
- Consider data sampling for faster training
- Adjust model parameters based on your hardware

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## References

- CICIDS-2017 Dataset: https://www.unb.ca/cic/datasets/ids-2017.html
- Scikit-learn Documentation: https://scikit-learn.org/
- Streamlit Documentation: https://docs.streamlit.io/

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the code documentation
3. Create an issue with detailed information

---

**Note**: This system is for educational and research purposes. For production use, additional security measures and validation are recommended.
