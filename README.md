student Exam Score Prediction (CatBoost)

This project predicts student exam scores using CatBoostRegressor for Kaggle challenge

# overview

Uses CatBoost for regression

Handles categorical features automatically

Uses 5-Fold Cross Validation

Saves the final trained model


# requirements
pip install catboost scikit-learn pandas numpy joblib 

# how to run
python main.py


# output

RMSE for each fold

average cross-validation RMSE

Final model saved as catboost_model.pkl