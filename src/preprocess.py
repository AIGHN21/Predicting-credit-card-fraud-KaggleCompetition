import pandas as pd
import numpy as np



def merge_dataframes(df1, df2):
    """
    Merges two dataframes and returns a new dataframe with the merged data.
    
    Parameters:
    df1 (pd.DataFrame): The first dataframe to merge.
    df2 (pd.DataFrame): The second dataframe to merge.
    
    Returns:
    pd.DataFrame: A new dataframe containing the merged data from df1 and df2.
    """
    merged_df = pd.concat([df1, df2], ignore_index=True)
    return merged_df
def main():
    train_df = pd.read_csv("./data/raw/train.csv")
    df_fraud = train_df[train_df['is_fraud'] == 1]
    df_not_fraud = train_df[train_df['is_fraud'] == 0].iloc[:16000]
    df_merge = merge_dataframes(df_fraud, df_not_fraud)
    df_random = df_merge.sample(frac=1, random_state=42).reset_index(drop=True)
    df_random.to_csv("./data/processed/train_processed.csv", index=False)
if __name__ == "__main__":
    main()
