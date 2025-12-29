import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import gc

def load_data(data_dir='../data/raw/'):
    """
    Load and merge Transaction and Identity datasets.
    """
    print("Loading Data...")
    
    # Load Train Data
    train = pd.read_csv(f'{data_dir}train_transaction.csv')
    train_id = pd.read_csv(f'{data_dir}train_identity.csv')
    train = train.merge(train_id, on='TransactionID', how='left')

    # Load Test Data
    test = pd.read_csv(f'{data_dir}test_transaction.csv')
    test_id = pd.read_csv(f'{data_dir}test_identity.csv')
    test = test.merge(test_id, on='TransactionID', how='left')
    
    # Fix column names in Test set (replace hyphens with underscores)
    test.columns = [col.replace('-', '_') for col in test.columns]
    
    # Clean up memory
    del train_id, test_id
    gc.collect()
    
    return train, test

def generate_basic_features(df):
    """
    Generate basic features that do not require cross-dataset statistics.
    Applied independently to Train and Test dataframes.
    """
    df = df.copy()
    
    # 1. Time Features
    # Convert TransactionDT to days
    df['day'] = df['TransactionDT'] / (24*60*60)
    df['hour'] = (df['TransactionDT'] // 3600) % 24
    df['week_day'] = (df['TransactionDT'] // (3600 * 24)) % 7
    
    # 2. Email Features
    # Ensure string type and handle missing values
    df['P_emaildomain'] = df['P_emaildomain'].astype(str).fillna('missing')
    df['R_emaildomain'] = df['R_emaildomain'].astype(str).fillna('missing')
    
    # Extract Email Suffix
    df['P_email_suffix'] = df['P_emaildomain'].apply(lambda x: x.split('.')[-1] if '.' in x else 'missing')
    
    # Check if P and R domains match
    df['email_match'] = np.where(df['P_emaildomain'] == df['R_emaildomain'], 1, 0)
    
    # 3. Decimal Analysis (Benford's Law check)
    df['amt_decimal'] = df['TransactionAmt'] % 1
    df['amt_len'] = df['TransactionAmt'].astype(str).apply(len)
    
    return df

def generate_aggregated_features(train, test):
    """
    Generate complex features involving UID creation and statistical aggregations.
    This step combines Train and Test sets to calculate global statistics (Transductive Learning).
    """
    print("Generating Aggregated Features (UIDs)...")
    
    # 1. Create D1n (Calculated Day 1 / Start Date) to identify clients
    for df in [train, test]:
        # D1 is 'days since start', TransactionDT is 'current time'
        # Subtracting them gives a fixed start date
        df['D1n'] = df['day'] - df['D1']
        df['D1n'] = df['D1n'].fillna(-999).astype(int)
        
        # Construct UID using Card, Address, and Calculated Start Date
        df['uid'] = df['card1'].astype(str) + '_' + df['addr1'].astype(str) + '_' + df['D1n'].astype(str)

    # 2. Aggregation Loop
    # Calculate Mean, Std, and Count for specific columns grouped by UID
    agg_cols = ['TransactionAmt', 'dist1']
    agg_types = ['mean', 'std', 'count']
    
    # Concatenate Train and Test to get the full distribution for the UID
    temp_df = pd.concat([train[['uid'] + agg_cols], test[['uid'] + agg_cols]])
    
    for col in agg_cols:
        for agg_type in agg_types:
            new_col_name = f'uid_{col}_{agg_type}'
            
            # Compute statistics
            mapper = temp_df.groupby('uid')[col].agg(agg_type)
            
            # Map values back to original dataframes
            train[new_col_name] = train['uid'].map(mapper)
            test[new_col_name] = test['uid'].map(mapper)
    
    # 3. Cleanup
    # Remove the raw UID string column to prevent high cardinality overfitting
    del train['uid'], test['uid']
    
    return train, test

def encode_categorical_data(train, test):
    """
    Perform Label Encoding on all object-type columns.
    Fits on both Train and Test to handle unseen labels.
    """
    print("Encoding Categorical Data...")
    
    cat_cols = [col for col in train.columns if train[col].dtype == 'object']
    
    for col in cat_cols:
        le = LabelEncoder()
        
        # Convert to string and fill NaNs
        train[col] = train[col].astype(str)
        test[col] = test[col].astype(str)
        
        # Fit on combined data
        le.fit(list(train[col].values) + list(test[col].values))
        
        # Transform
        train[col] = le.transform(train[col].values)
        test[col] = le.transform(test[col].values)
        
    return train, test