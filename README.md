# 🚗 Car Price Prediction Using Machine Learning

## 📌 Project Overview
This project uses Machine Learning to predict the selling price of used cars based on various features such as car name, manufacturing year, present price, kilometers driven, fuel type, transmission, and ownership history.

The project uses a Random Forest Regression model to estimate car selling prices.

## 🎯 Objectives
- Analyze used car data.
- Perform data preprocessing and feature engineering.
- Train a Machine Learning regression model.
- Evaluate model performance.
- Visualize actual vs predicted car prices.

## 📂 Dataset
- **Source:** [Kaggle – Car Price Prediction (Used Cars)](https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars)
- **Rows:** 301
- **Columns:** 9
- **Missing Values:** 0

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## ⚙️ Machine Learning Workflow
1. Data Loading
2. Data Exploration
3. Data Preprocessing
4. Feature Engineering (Car Age)
5. Categorical Encoding using OneHotEncoder
6. Train-Test Split
7. Random Forest Regression
8. Model Evaluation
9. Data Visualization

## 🤖 Model Used
**Random Forest Regressor**

The model is trained using an 80/20 train-test split.

## 📊 Model Performance

| Evaluation Metric | Result |
|---|---:|
| MAE | 0.62099 |
| MSE | 0.86409 |
| RMSE | 0.92956 |
| R² Score | 0.96249 |

*Results are based on the current train-test split.*

## 📈 Visualization

### Actual vs Predicted Car Prices

![Actual vs Predicted](actual_vs_predicted.png)

## 📁 Project Structure

```text
CodeAlpha_CarPricePrediction/
│
├── Task 3.py
├── car data.csv
├── actual_vs_predicted.png
├── t3,1.PNG
├── t3,2.PNG
├── t3,3.PNG
├── t3,4.PNG
└── README.md
```

## ▶️ How to Run

1. Clone or download this repository.
2. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Run the Python script:

```bash
python "Task 3.py"
```

## 👨‍💻 Project Information

**Internship:** CodeAlpha  
**Task:** Task 3 – Car Price Prediction with Machine Learning

---

⭐ If you find this project useful, feel free to explore the code and learn from it!
