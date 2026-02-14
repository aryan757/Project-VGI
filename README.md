# NASA Asteroids Classification Project

A complete, beginner-friendly machine learning project to classify NASA asteroids as hazardous or non-hazardous using multiple ML models and deploy via FastAPI.

## 📋 Project Overview

This project implements a classification pipeline following the "Golden Rule" approach:
- **Raw Data** → **Cleaning/EDA** → **Split/Scale** → **Model Training** → **Evaluation** → **Deployment**

The project uses **Object-Oriented Programming (OOP)** design with clean, modular code that's easy to understand and extend.

![System Architecture](./architecture_diagrams/architecture_diagram.png)

## 🗂️ Project Structure

![Class Structure Diagram](./architecture_diagrams/class_structure_diagram.png)

```
project/
├── data/
│   └── nasa.csv                  # Dataset (download from Kaggle)
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Load and inspect data
│   ├── preprocessor.py           # Clean, scale, split data
│   ├── eda.py                    # Exploratory data analysis
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base_model.py         # Abstract base class
│   │   ├── logistic.py           # Logistic Regression
│   │   ├── decision_tree.py      # Decision Tree
│   │   ├── random_forest.py      # Random Forest
│   │   ├── xgboost_model.py      # XGBoost
│   │   ├── knn.py                # K-Nearest Neighbors
│   │   ├── svc.py                # Support Vector Classifier
│   │   └── neural_net.py         # Neural Network (Keras)
│   ├── trainer.py                # Train all models
│   ├── evaluator.py              # Evaluate and compare models
│   └── predictor.py              # Make predictions
├── api/
│   ├── main.py                   # FastAPI application
│   └── requirements.txt          # Dependencies
├── notebooks/
│   └── exploration.ipynb         # Jupyter notebook for EDA
├── saved_models/                 # Saved models (auto-created)
├── config.py                     # Configuration and hyperparameters
├── README.md                     # This file
└── run.py                        # Main script
```

## 🚀 Quick Start

### 1. Download the Dataset

Download the NASA Asteroids dataset from Kaggle:
- **URL**: https://www.kaggle.com/datasets/shrutimehta/nasa-asteroids-classification
- **File**: `nasa.csv`
- **Place it in**: `data/nasa.csv`

### 2. Install Dependencies

```bash
pip install -r api/requirements.txt
```

**Required packages**:
- pandas, numpy
- scikit-learn, xgboost, tensorflow
- fastapi, uvicorn
- matplotlib, seaborn
- jupyter

### 3. Run the Project

```bash
python run.py
```

This will:
1. ✅ Load and inspect the data
2. ✅ Perform EDA (optional)
3. ✅ Clean and preprocess the data
4. ✅ Train all 7 models
5. ✅ Compare models and select the best one
6. ✅ Save the best model
7. ✅ Start the FastAPI server (optional)

## 📊 Models Included

The project trains and compares 7 different models:

1. **Logistic Regression** - Simple linear classifier
2. **Decision Tree** - Tree-based classifier
3. **Random Forest** - Ensemble of decision trees
4. **XGBoost** - Gradient boosting classifier
5. **K-Nearest Neighbors** - Instance-based learning
6. **Support Vector Classifier** - SVM with RBF kernel
7. **Neural Network** - Simple deep learning model (Keras)

All models are evaluated using:
- **Accuracy**
- **Precision**
- **Recall**
- **F1 Score**

The best model (highest F1 score) is automatically saved for deployment.

## 🌐 API Usage

### Start the API

After training, start the API server:

```bash
python run.py
# Or manually:
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### API Endpoints

- **`GET /`** - API information
- **`GET /health`** - Health check
- **`POST /predict`** - Predict single asteroid
- **`POST /predict/batch`** - Predict multiple asteroids
- **`GET /docs`** - Interactive API documentation (Swagger UI)

### Example API Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "Est Dia in KM(min)": 0.5,
      "Est Dia in KM(max)": 1.2,
      "Relative Velocity km per sec": 15.3,
      "Miss Dist.(kilometers)": 50000000.0
    }
  }'
```

**Response**:
```json
{
  "hazardous": 1,
  "probability": 0.87,
  "confidence": 0.87
}
```

## 🔧 Configuration

Edit `config.py` to customize:
- File paths
- Train/test split ratio
- Model hyperparameters
- API settings

## 📓 Jupyter Notebook

For interactive exploration, use the Jupyter notebook:

```bash
jupyter notebook notebooks/exploration.ipynb
```

## 🎯 Key Features

- ✅ **Clean OOP Design** - One class per file, clear responsibilities
- ✅ **Beginner-Friendly** - Well-commented code with explanations
- ✅ **Multiple Models** - Compare 7 different ML algorithms
- ✅ **Automatic Model Selection** - Best model chosen by F1 score
- ✅ **REST API** - FastAPI with automatic documentation
- ✅ **Visualization** - EDA plots, confusion matrices, model comparison
- ✅ **Easy to Run** - Single command to train and deploy

## 📚 How to Use Each Component

### Data Loading
```python
from src.data_loader import DataLoader

loader = DataLoader()
data = loader.load()
loader.inspect()
X, y = loader.get_features_and_target()
```

### Preprocessing
```python
from src.preprocessor import Preprocessor

preprocessor = Preprocessor()
X_clean, y_clean = preprocessor.clean(X, y)
X_train, X_test, y_train, y_test = preprocessor.split(X_clean, y_clean)
X_train_scaled, X_test_scaled = preprocessor.scale()
```

### Training
```python
from src.trainer import Trainer

trainer = Trainer()
trained_models = trainer.train_all_models(X_train_scaled, y_train)
```

### Evaluation
```python
from src.evaluator import Evaluator

evaluator = Evaluator()
comparison_table = evaluator.generate_comparison_table(trained_models, X_test_scaled, y_test)
best_model, best_score = evaluator.get_best_model(trained_models, X_test_scaled, y_test)
```

### Prediction
```python
from src.predictor import Predictor

predictor = Predictor()
predictor.load_all()
result = predictor.predict_single(features)
```

## 🤝 Contributing

Feel free to extend this project by:
- Adding more models
- Implementing hyperparameter tuning
- Adding more evaluation metrics
- Improving the API with more endpoints

## 📝 License

This project is for educational purposes.

## 🙏 Acknowledgments

- Dataset: [NASA Asteroids Classification on Kaggle](https://www.kaggle.com/datasets/shrutimehta/nasa-asteroids-classification)
- Built with: scikit-learn, XGBoost, TensorFlow, FastAPI

---

**Happy Coding! 🚀**
