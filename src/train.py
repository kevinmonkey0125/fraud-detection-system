import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import joblib
import matplotlib.pyplot as plt
import os

# Import custom modules from preprocessing.py
from preprocessing import load_data, generate_basic_features, generate_aggregated_features, encode_categorical_data

def run_training():
    # 1. Load Data
    # Ensure the path is correct relative to where you run the script
    train, test = load_data('../data/raw/')
    
    # 2. Basic Feature Engineering
    print("Running Basic Feature Engineering...")
    train = generate_basic_features(train)
    test = generate_basic_features(test)
    
    # 3. Aggregated Features (UID logic)
    train, test = generate_aggregated_features(train, test)
    
    # 4. Encoding
    train, test = encode_categorical_data(train, test)
    
    # 5. Prepare Training Data
    target = 'isFraud'
    drop_cols = [target, 'TransactionDT', 'TransactionID']
    features = [c for c in train.columns if c not in drop_cols]
    
    # Time-based Split (First 80% for Train, Last 20% for Validation)
    split_idx = int(len(train) * 0.8)
    
    X_train = train[features].iloc[:split_idx]
    y_train = train[target].iloc[:split_idx]
    
    X_val = train[features].iloc[split_idx:]
    y_val = train[target].iloc[split_idx:]
    
    print(f"Training with {len(features)} features...")
    print(f"Train size: {len(X_train)}, Validation size: {len(X_val)}")
    
    # 6. LightGBM Parameters
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 64,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.7,
        'bagging_freq': 1,
        'verbose': -1,
        'seed': 42
    }
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val)
    
    # 7. Start Training
    print("Starting LightGBM Training...")
    clf = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=100)
        ]
    )
    
    # 8. Evaluation
    y_pred = clf.predict(X_val)
    score = roc_auc_score(y_val, y_pred)
    print(f"Final Validation AUC Score: {score:.5f}")
    
    # 9. Save Model and Artifacts
    if not os.path.exists('../models'):
        os.makedirs('../models')
        
    print("Saving model and feature list...")
    joblib.dump(clf, '../models/lgbm_fraud_model.pkl')
    # Save the list of features used; this is crucial for the inference API later
    joblib.dump(features, '../models/model_features.pkl')
    
    # 10. Feature Importance Plot (Save to file instead of showing window)
    print("Saving feature importance plot...")
    ax = lgb.plot_importance(clf, max_num_features=20, importance_type='gain', figsize=(10, 8))
    plt.title("Top 20 Features by Importance (Gain)")
    plt.tight_layout()
    plt.savefig('../models/feature_importance.png')
    
    print("Training pipeline completed successfully.")

if __name__ == "__main__":
    run_training()