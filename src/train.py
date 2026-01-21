from catboost import CatBoostRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
import joblib
import pandas as pd
import numpy as np


train_df = pd.read_csv("data/train.csv")

X = train_df.drop(columns=['exam_score', 'id'])
y = train_df['exam_score']

cat_features = train_df.select_dtypes(include=['object', 'string']).columns
cat_feature_indices = [X.columns.get_loc(col) for col in cat_features]

kf = KFold(n_splits=5, shuffle=True, random_state=42 )
cv_rmse_list = []
fold = 1

for train_index, val_index in kf.split(X):
    X_train, X_val = X.iloc[train_index], X.iloc[val_index]
    y_train, y_val = y.iloc[train_index], y.iloc[val_index]

    model = CatBoostRegressor(
        iterations=1000,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="RMSE",
        l2_leaf_reg=5,
        random_strength=1,
        bagging_temperature=0.8,
        border_count=128,
        early_stopping_rounds=100,
        random_seed=42,
        verbose=200
    )

    model.fit(
        X_train,
        y_train,
        cat_features=cat_feature_indices,
        eval_set=(X_val,y_val),
        use_best_model=True
    )

    val_preds = model.predict(X_val)
    rmse = root_mean_squared_error(y_val, val_preds)
    cv_rmse_list.append(rmse)

    print(f"Fold {fold} RMSE: {rmse:.4f}")
    fold += 1


print(f"average cv rmse: {np.mean(cv_rmse_list):.4f}")
print(f"cv rmse std: {np.std(cv_rmse_list):.4f}")


final_model = CatBoostRegressor(
    iterations=1000,
    depth=6,
    learning_rate=0.05,
    loss_function="RMSE",
    eval_metric="RMSE",
    l2_leaf_reg=5,
    random_strength=1,
    bagging_temperature=0.8,
    border_count=128,
    random_seed=42,
    verbose=False
)

final_model.fit(
    X,
    y,
    cat_features=cat_feature_indices,
    verbose=False
)




joblib.dump(final_model, 'catboost_model.pkl')
print('done')