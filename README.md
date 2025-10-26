# AutoImbalance - Dataset Balancing Tool

A modern web application that helps data scientists and machine learning engineers balance their imbalanced datasets with just a few clicks. Built with Django and React, featuring a futuristic UI and powerful balancing algorithms.

## Features

- 🔄 Multiple balancing techniques (SMOTE, Random Under-sampling, ADASYN)
- 📊 Interactive visualizations of class distributions
- 📈 Detailed metrics comparison (accuracy, precision, recall, F1-score)
- 🎯 Advanced visualizations including:
  - Class distribution comparison (before vs after balancing)
  - Feature importance analysis (top 10 features)
  - ROC curves for model comparison
  - Precision-Recall curves for model evaluation
- ⚡ Real-time processing and instant feedback
- 💾 Download balanced datasets
- 🎨 Modern, futuristic UI design

## Setup Instructions

### Backend Setup

1. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run migrations:
```bash
python manage.py migrate
```

4. Start the Django server:
```bash
python manage.py runserver
```

### Frontend Setup

1. Navigate to the frontend directory:
```bash
cd frontend
```

2. Install dependencies:
```bash
npm install
```

3. Start the development server:
```bash
npm start
```

The application will be available at http://localhost:3000

## Usage

1. Upload your imbalanced dataset (CSV format)
2. Select your preferred balancing technique
3. View the comparison metrics and visualizations
4. Download the balanced dataset

## API Documentation

### Balance Dataset Endpoint

`POST /api/balance/`

Request:
- Method: POST
- Content-Type: multipart/form-data
- Body: file (CSV file)

Response:
```json
{
    "success": true,
    "message": "File processed successfully",
    "dataset_stats": {
        "total_rows": 1100,
        "total_columns": 11,
        "missing_values": {},
        "column_types": {}
    },
    "imbalanced_metrics": {
        "logistic_accuracy": 0.85,
        "logistic_precision": 0.83,
        "logistic_recall": 0.82,
        "logistic_f1": 0.82,
        "logistic_roc_auc": 0.89,
        "rf_accuracy": 0.88,
        "rf_precision": 0.87,
        "rf_recall": 0.88,
        "rf_f1": 0.87,
        "rf_roc_auc": 0.92,
        "svm_accuracy": 0.86,
        "svm_precision": 0.84,
        "svm_recall": 0.85,
        "svm_f1": 0.84,
        "svm_roc_auc": 0.90
    },
    "balanced_metrics": {
        "logistic_accuracy": 0.88,
        "logistic_precision": 0.87,
        "logistic_recall": 0.88,
        "logistic_f1": 0.87,
        "logistic_roc_auc": 0.91,
        "rf_accuracy": 0.90,
        "rf_precision": 0.89,
        "rf_recall": 0.90,
        "rf_f1": 0.89,
        "rf_roc_auc": 0.94,
        "svm_accuracy": 0.89,
        "svm_precision": 0.88,
        "svm_recall": 0.89,
        "svm_f1": 0.88,
        "svm_roc_auc": 0.93
    },
    "imbalanced_dist": {
        "0": 1000,
        "1": 100
    },
    "balanced_dist": {
        "0": 1000,
        "1": 1000
    },
    "feature_importance": {
        "feature_0": 0.25,
        "feature_1": 0.18,
        "feature_2": 0.12,
        "feature_3": 0.10,
        "feature_4": 0.08,
        "feature_5": 0.07,
        "feature_6": 0.06,
        "feature_7": 0.05,
        "feature_8": 0.04,
        "feature_9": 0.03
    },
    "visualizations": {
        "class_distribution": "base64_encoded_image_data",
        "feature_importance": "base64_encoded_image_data",
        "roc_curves": "base64_encoded_image_data",
        "precision_recall_curves": "base64_encoded_image_data"
    },
    "balanced_data": "JSON_string_with_balanced_dataset"
}
```

## Security Notes

- File size is limited to 10MB
- Rate limiting is enabled (100 requests per hour)
- CORS is configured for localhost during development
- Authentication is required for production use

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.