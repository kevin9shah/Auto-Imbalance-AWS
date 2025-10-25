# AutoImbalance - Dataset Balancing Tool

A modern web application that helps data scientists and machine learning engineers balance their imbalanced datasets with just a few clicks. Built with Django and React, featuring a futuristic UI and powerful balancing algorithms.

## Features

- 🔄 Multiple balancing techniques (SMOTE, Random Under-sampling, ADASYN)
- 📊 Interactive visualizations of class distributions
- 📈 Detailed metrics comparison (accuracy, precision, recall, F1-score)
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
    "imbalanced_metrics": {
        "accuracy": 0.85,
        "precision": 0.83,
        "recall": 0.82,
        "f1_score": 0.82
    },
    "balanced_metrics": {
        "accuracy": 0.88,
        "precision": 0.87,
        "recall": 0.88,
        "f1_score": 0.87
    },
    "imbalanced_dist": {
        "class_0": 1000,
        "class_1": 100
    },
    "balanced_dist": {
        "class_0": 1000,
        "class_1": 1000
    }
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