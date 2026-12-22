# Housing Prices Prediction

Linear regression written from scratch in NumPy (no scikit-learn model) to predict house prices from a Kaggle housing dataset.

## What it does

- Splits the data 80/20 into training and test sets and min-max normalizes each feature using the training data's range.
- Starts with one feature (square footage) and fits a line with gradient descent, using hand-written mean squared error and gradient functions.
- Extends the model to three features: square footage, condition (1-5) and number of bedrooms, trained for 5,000 iterations.
- Plots the data and the fitted line, and converts predictions back to dollars to compare them with real sale prices.

Example from the test set: actual price $328,000, predicted $331,530.

## Run it

Open `Housing_Prices_Prediction_colab.ipynb` in Google Colab. The notebook reads `data.csv` from a `Housing_Prices_Prediction` folder in Google Drive, so put the dataset there (or change `csv_path`).

## What I'd do next

- Report MSE on the whole test set, not single examples.
- Vectorize the gradient loops with NumPy.
- Compare against scikit-learn's `LinearRegression` and add more features (location, year built).
