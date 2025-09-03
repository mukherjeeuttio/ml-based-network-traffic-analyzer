import pandas as pd
import numpy as np
import os
import glob
from tqdm import tqdm # A library to show progress bars, very useful for long operations

def clean_and_combine_cicids2017(data_dir, output_path):
    """
    Loads all CICIDS2017 CSV files from a directory, cleans them,
    combines them, and saves the result to a Parquet file.

    Args:
        data_dir (str): The path to the directory containing the CSV files.
        output_path (str): The path to save the final Parquet file.
    """
    # --- 1. Locate all CSV files ---
    # The glob module finds all pathnames matching a specified pattern
    csv_files = glob.glob(os.path.join(data_dir, '*.csv'))
    
    if not csv_files:
        print(f"Error: No CSV files found in directory: {data_dir}")
        return

    print(f"Found {len(csv_files)} CSV files to process.")

    # --- 2. Load and Combine ---
    df_list = []
    # Use tqdm to create a progress bar for the loop
    for filename in tqdm(csv_files, desc="Loading and Cleaning CSVs"):
        try:
            df = pd.read_csv(filename, encoding='latin1') # Use 'latin1' encoding for compatibility
            
            # --- 3. Clean Column Names ---
            # Some files have leading spaces in column names
            df.columns = df.columns.str.strip()
            
            df_list.append(df)
        except Exception as e:
            print(f"Error loading {filename}: {e}")

    # Concatenate all dataframes into one
    combined_df = pd.concat(df_list, axis=0, ignore_index=True)
    print(f"\nCombined dataset shape: {combined_df.shape}")

    # --- 4. Handle Infinite Values ---
    # Replace infinite values with NaN so they can be imputed
    combined_df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # --- 5. Impute Missing Values ---
    # First, let's see how many missing values we have now
    print(f"\nTotal missing values before imputation: {combined_df.isna().sum().sum()}")
    
    # We will use the median for imputation as it's robust to outliers.
    # We calculate the median for each column and then fill NaN values.
    combined_df.fillna(combined_df.median(numeric_only=True), inplace=True)
    
    print(f"Total missing values after imputation: {combined_df.isna().sum().sum()}")
    
    # --- 6. Encode the Target Label ---
    print("\nEncoding the 'Label' column...")
    # Create the binary label: 1 for attack, 0 for benign
    attack_labels = combined_df['Label'].unique()[combined_df['Label'].unique() != 'BENIGN']
    combined_df['Label'] = combined_df['Label'].apply(lambda x: 1 if x in attack_labels else 0)

    print("Label distribution after encoding:")
    print(combined_df['Label'].value_counts())

    # --- 7. Save the Result ---
    try:
        combined_df.to_parquet(output_path, index=False)
        print(f"\nSuccessfully saved the cleaned data to: {output_path}")
    except Exception as e:
        print(f"Error saving file to Parquet: {e}")


if __name__ == '__main__':
    # This block runs when the script is executed directly
    # Assumes the script is in 'ai-network-traffic-analyzer/src/'
    
    # Define the input directory for the raw CSVs
    INPUT_DATA_DIR = '../data/cicids2017/'
    
    # Define the output path for the processed file.
    # We save it in the parent 'data' directory for easy access.
    OUTPUT_FILE_PATH = '../data/cicids2017_processed.parquet'

    # Run the main function
    clean_and_combine_cicids2017(INPUT_DATA_DIR, OUTPUT_FILE_PATH)