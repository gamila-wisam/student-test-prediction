import pandas as pd
import joblib

test_df = pd.read_csv('data/test.csv')

X_test = test_df.drop(columns=['id'])

model = joblib.load('catboost_model.pkl')  # loading model

predictions = model.predict(X_test)

submission = pd.DataFrame({
    'id': test_df['id'],
    'exam_score': predictions
})

submission.to_csv("submission.csv", index=False)
print('end')
