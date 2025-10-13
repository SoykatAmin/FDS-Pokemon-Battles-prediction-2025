import pandas as pd

def generate_submission(model, X_test, test_df):
    """
    Generate predictions and create the submission CSV.
    """
    print("Generating predictions on the test set...")
    test_predictions = model.predict(X_test)

    submission_df = pd.DataFrame({
        'battle_id': test_df['battle_id'],
        'player_won': test_predictions
    })

    submission_df.to_csv('submission.csv', index=False)
    print("\n'submission.csv' file created successfully!")
    print(submission_df.head())
    return submission_df