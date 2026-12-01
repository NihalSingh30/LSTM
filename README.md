# Apple Stock Price Prediction Using LSTM

## 1. Introduction

This project demonstrates the implementation of a Long Short-Term Memory (LSTM) neural network for predicting stock closing prices using historical time-series data.

Sequential data is a type of data in which the order of observations matters. Stock prices are an example of sequential data because their values are recorded over time and may contain temporal patterns.

Traditional feedforward neural networks process inputs independently and do not inherently maintain information from previous time steps. In contrast, Recurrent Neural Networks (RNNs), particularly LSTM, can process sequential information and learn temporal dependencies.

The objective of this project is to demonstrate how an LSTM model can learn patterns from historical stock prices and generate predictions for the next trading day.

**Project Information:**
- Model: Long Short-Term Memory (LSTM)
- Programming Language: Python
- Framework: TensorFlow / Keras
- Dataset Source: Yahoo Finance
- Development Environment: Google Colab
- Stock Symbol: AAPL (Apple Inc.)

## 2. Case Description

### Problem Statement

Stock prices fluctuate over time due to various market conditions and other external factors. Analyzing historical stock prices can help identify patterns and understand how sequential data can be used for forecasting.

This project addresses the problem of predicting Apple's next-day closing stock price based on its previous 60 trading days.

### Proposed Solution

An LSTM neural network is implemented to process historical stock prices as sequential input.

The model receives a sequence of 60 consecutive closing prices and produces one predicted closing price for the following trading day.

**Problem Definition:**

| Component | Description |
|---|---|
| Input | Previous 60 trading days of closing prices |
| Output | Predicted closing price for the next trading day |
| Model | LSTM |
| Task | Time-Series Forecasting |
| Evaluation | MAE and RMSE |

### Why LSTM?

LSTM is selected because it uses memory cells and gating mechanisms to control how information is retained, updated, and passed through sequential data.

Its main components include:
- Forget Gate: Determines which information should be discarded.
- Input Gate: Controls which new information should be stored.
- Output Gate: Determines which information is used to produce the output.
- Cell State: Maintains information throughout the sequence.

These mechanisms make LSTM suitable for learning temporal patterns in historical stock price data.

## 3. Data Description

### Dataset Source

The dataset is collected from Yahoo Finance using the Python `yfinance` library.

Dataset URL: https://finance.yahoo.com/quote/AAPL/history/

**Dataset Information:**

| Attribute | Description |
|---|---|
| Company | Apple Inc. |
| Stock Symbol | AAPL |
| Time Period | Last 5 years |
| Data Frequency | Daily trading data |
| Selected Feature | Close |
| Data Type | Time-Series Data |

The original historical stock dataset contains several attributes, including Open, High, Low, Close, and Volume.

However, this implementation only uses the `Close` column, which represents the adjusted closing price because the download uses `auto_adjust=True`.

### Data Preprocessing

Several preprocessing steps are performed before training the model:

1. Data Collection: Historical stock prices are downloaded from Yahoo Finance.
2. Feature Selection: Only the closing price is selected.
3. Normalization: MinMaxScaler transforms the values into a range between 0 and 1.
4. Data Splitting: The dataset is divided chronologically into 80% training data and 20% testing data.
5. Sequence Generation: Historical observations are converted into sequences of 60 time steps.

### Dataset Splitting

The dataset is divided into three subsets:

| Dataset | Percentage | Purpose |
|---|---:|---|
| Training | 80% initially | Model training |
| Validation | 10% of training sequences | Monitoring model performance during training |
| Testing | 20% | Final model evaluation |

The validation data is obtained using Keras `validation_split=0.1` during training.

The validation subset is taken from the training sequences and is not used to update model weights.

**Sequence Example:**

| Input Sequence | Target |
|---|---|
| Day 1–60 | Day 61 |
| Day 2–61 | Day 62 |
| Day 3–62 | Day 63 |

This process allows the model to learn relationships between previous stock prices and subsequent observations.

## 4. Performance Analysis

### Model Evaluation

The trained LSTM model is evaluated using two metrics:

**Mean Absolute Error (MAE)**

MAE measures the average absolute difference between actual and predicted stock prices.

A lower MAE indicates that predictions are closer to actual values on average.

**Root Mean Squared Error (RMSE)**

RMSE measures prediction errors while assigning greater penalties to larger errors.

A lower RMSE indicates smaller prediction errors.

### Actual vs Predicted Results

The actual and predicted stock prices are visualized using a line chart.

The blue line represents actual closing prices, while the orange line represents the LSTM predictions.

The visualization shows that the model can capture some of the general long-term price trends. However, its predictions are smoother than the actual stock prices and do not capture every short-term fluctuation.

This indicates that the model learns some temporal patterns but has limitations when responding to sudden price movements.

### Baseline Comparison

To provide a more meaningful evaluation, the LSTM model is also compared with a simple baseline model.

The baseline assumes that the next trading day's closing price will be equal to the previous trading day's closing price.

The comparison uses MAE and RMSE to determine whether the LSTM provides an improvement over this simple approach.

### Performance Metrics

The numerical evaluation results should be reported after executing the notebook.

| Metric | LSTM | Baseline |
|---|---|---|
| MAE | Colab result | Colab result |
| RMSE | Colab result | Colab result |

**Overall Analysis**

The experiment demonstrates that LSTM can be applied to real-world sequential financial data. Although the model captures some general trends, it does not perfectly reproduce actual stock price fluctuations.

The results illustrate both the capabilities and limitations of LSTM in time-series forecasting.

This project is intended for educational purposes and is not designed as a financial trading or investment recommendation system.

## 5. Coding

### Tools and Libraries

The project is implemented using Python and the following libraries:

| Library | Purpose |
|---|---|
| yfinance | Download historical stock data |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Data normalization and evaluation metrics |
| TensorFlow / Keras | LSTM model implementation |

### Model Architecture

The LSTM model consists of the following layers:

| Layer | Configuration |
|---|---|
| Input | 60 time steps, 1 feature |
| LSTM | 50 units, return_sequences=True |
| Dropout | 0.2 |
| LSTM | 50 units |
| Dropout | 0.2 |
| Dense | 25 units, ReLU activation |
| Output | 1 unit |

**Training Configuration:**

- Optimizer: Adam
- Loss Function: Mean Squared Error
- Maximum Epochs: 100
- Batch Size: 32
- Early Stopping: Patience of 10 epochs
- Validation Split: 10%

### Google Colab Implementation

The complete implementation, including dataset collection, preprocessing, sequence generation, LSTM model construction, training, evaluation, and visualization, is available in the Google Colab notebook.

**Google Colab Notebook:** [Insert your published Google Colab notebook link here]

### How to Run the Project

1. Open the Google Colab notebook.
2. Run the library installation and import cells.
3. Download the historical AAPL stock dataset using Yahoo Finance.
4. Perform data preprocessing and normalization.
5. Generate sequences using the previous 60 trading days.
6. Build and compile the LSTM model.
7. Train the model using the training dataset.
8. Evaluate the model using the testing dataset.
9. Visualize actual and predicted stock prices.

### Conclusion

This project demonstrates the practical application of LSTM for time-series forecasting using historical Apple stock prices.

Through this implementation, sequential financial data is processed into time-step sequences and used to train an LSTM neural network.

The experiment provides a practical understanding of how recurrent neural networks process sequential information, how LSTM learns temporal patterns, and how model performance can be evaluated using MAE and RMSE.
