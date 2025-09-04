import pandas as pd
import numpy as np
import os
import glob
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# --- Configuration ---
# Define paths relative to the 'src' directory
BASE_DATA_DIR = '../data/'
CICIDS2017_RAW_DIR = os.path.join(BASE_DATA_DIR, 'cicids2017/')
NF_BOT_IOT_RAW_PATH = os.path.join(BASE_DATA_DIR, 'nf-bot-iot/NF-BoT-IoT.parquet')

# Define output paths for the processed files
CICIDS2017_PROCESSED_PATH = os.path.join(BASE_DATA_DIR, 'cicids2017_processed.parquet')
NF_BOT_IOT_PROCESSED_PATH = os.path.join(BASE_DATA_DIR, 'nf-bot-iot_processed.parquet')


def process_cicids2017(raw_dir, output_path):
    """
    Cleans, combines, and preprocesses the raw CICIDS2017 CSV files.
    This function encapsulates the logic from our previous script.
    """
    print("--- Starting CICIDS2017 Processing ---")
    if os.path.exists(output_path):
        print(f"Processed file already exists at {output_path}. Skipping.")
        return

    csv_files = glob.glob(os.path.join(raw_dir, '*.csv'))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in directory: {raw_dir}")

    df_list = []
    for filename in tqdm(csv_files, desc="Loading CICIDS2017 CSVs"):
        df = pd.read_csv(filename, encoding='latin1')
        df.columns = df.columns.str.strip()
        df_list.append(df)

    combined_df = pd.concat(df_list, axis=0, ignore_index=True)
    print(f"Combined CICIDS2017 shape: {combined_df.shape}")

    # Handle infinite and missing values
    combined_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    combined_df.dropna(inplace=True) # A simpler strategy than imputation for now

    # Encode the label: 0 for BENIGN, 1 for Attack
    combined_df['Label'] = combined_df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
    
    # Drop any remaining non-numeric columns if they exist (besides the label)
    non_numeric_cols = combined_df.select_dtypes(exclude=np.number).columns.tolist()
    if 'Label' in non_numeric_cols:
        non_numeric_cols.remove('Label')
    if non_numeric_cols:
        print(f"Dropping non-numeric columns: {non_numeric_cols}")
        combined_df.drop(columns=non_numeric_cols, inplace=True)


    combined_df.to_parquet(output_path, index=False)
    print(f"Successfully processed and saved CICIDS2017 data to {output_path}")
    print("-" * 35 + "\n")


def process_nf_bot_iot(raw_path, output_path):
    """
    Loads and standardizes the NF-BoT-IoT dataset.
    """
    print("--- Starting NF-BoT-IoT Processing ---")
    if os.path.exists(output_path):
        print(f"Processed file already exists at {output_path}. Skipping.")
        return
        
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw NF-BoT-IoT file not found: {raw_path}")

    df = pd.read_parquet(raw_path)
    print(f"Loaded NF-BoT-IoT shape: {df.shape}")

    # The 'Label' column is already binary (0/1), which is great.
    # The 'Attack' column is categorical and can be dropped for binary classification.
    df = df.drop(columns=['Attack'])
    
    # Ensure all data types are numeric, as expected from EDA
    df = df.astype(np.float32)

    df.to_parquet(output_path, index=False)
    print(f"Successfully processed and saved NF-BoT-IoT data to {output_path}")
    print("-" * 35 + "\n")


def load_and_split_data(processed_path, test_size=0.2, random_state=42):
    """
    Loads a processed parquet file and performs a stratified train-test split.

    Args:
        processed_path (str): Path to the processed .parquet file.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test
    """
    if not os.path.exists(processed_path):
        raise FileNotFoundError(f"Processed data file not found: {processed_path}")

    df = pd.read_parquet(processed_path)
    
    X = df.drop(columns=['Label'])
    y = df['Label']

    # Stratified split is crucial for imbalanced datasets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Data from {os.path.basename(processed_path)} split into training and testing sets.")
    print(f"X_train shape: {X_train.shape}, y_train distribution:\n{y_train.value_counts(normalize=True)}")
    print(f"X_test shape: {X_test.shape}, y_test distribution:\n{y_test.value_counts(normalize=True)}")
    
    return X_train, X_test, y_train, y_test


if __name__ == '__main__':
    # This block will execute when you run `python data_handler.py`
    
    # Step 1: Process the raw data files into standardized Parquet files.
    process_cicids2017(CICIDS2017_RAW_DIR, CICIDS2017_PROCESSED_PATH)
    process_nf_bot_iot(NF_BOT_IOT_RAW_PATH, NF_BOT_IOT_PROCESSED_PATH)

    # Step 2: Demonstrate how to use the loading and splitting function.
    print("\n--- Loading and Splitting CICIDS2017 ---")
    X_train_cicids, X_test_cicids, y_train_cicids, y_test_cicids = load_and_split_data(CICIDS2017_PROCESSED_PATH)
    
    print("\n--- Loading and Splitting NF-BoT-IoT ---")
    X_train_nfbotiot, X_test_nfbotiot, y_train_nfbotiot, y_test_nfbotiot = load_and_split_data(NF_BOT_IOT_PROCESSED_PATH)