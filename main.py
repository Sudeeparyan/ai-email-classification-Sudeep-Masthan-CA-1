from preprocess import *
from embeddings import *
from modelling.modelling import *
from modelling.data_model import *
from design_choice_1.chained_classifier import run_chained_classification
from design_choice_2.hierarchical_classifier import run_hierarchical_classification
import random
import numpy as np
import pandas as pd

seed = 0
random.seed(seed)
np.random.seed(seed)

def load_data():
    df = get_input_data()
    return df

def preprocess_data(df):
    df = de_duplication(df)
    df = noise_remover(df)
    df[Config.TICKET_SUMMARY] = translate_to_en(df[Config.TICKET_SUMMARY].tolist())
    return df

def get_embeddings(df):
    X = get_tfidf_embd(df)
    return X, df

def get_data_object(X, df):
    return Data(X, df)

def perform_modelling(data, df, name):
    model_predict(data, df, name)

if __name__ == '__main__':
    # Step 1: Load and preprocess
    print("="*80)
    print("EMAIL CLASSIFIER - Multi-Label Classification System")
    print("="*80)

    df = load_data()
    df = preprocess_data(df)
    df[Config.INTERACTION_CONTENT] = df[Config.INTERACTION_CONTENT].values.astype('U')
    df[Config.TICKET_SUMMARY] = df[Config.TICKET_SUMMARY].values.astype('U')

    # Store all processed groups for final output
    processed_dfs = []

    # Process each group separately (AppGallery, Purchasing)
    for group_name in df['group'].unique():
        print(f"\n{'='*80}")
        print(f"Processing Dataset: {group_name}")
        print(f"{'='*80}")

        # Filter data for this group
        group_df = df[df['group'] == group_name].reset_index(drop=True)

        # Step 2: Base classification (Type 2 only)
        print(f"\nBase Classification - Type 2 only ({group_name})")
        X, group_df = get_embeddings(group_df)
        data = get_data_object(X, group_df)
        perform_modelling(data, group_df, f'RandomForest_BaseRun_{group_name}')

        # Step 3: Design Choice 1 - Chained Multi-Output
        print("\n" + "="*60)
        print(f"DESIGN CHOICE 1 - CHAINED MULTI-OUTPUT ({group_name})")
        print("="*60)
        run_chained_classification(group_df)

        # Step 4: Design Choice 2 - Hierarchical Modelling
        print("\n" + "="*60)
        print(f"DESIGN CHOICE 2 - HIERARCHICAL MODELLING ({group_name})")
        print("="*60)
        run_hierarchical_classification(group_df)

        processed_dfs.append(group_df)

    # Save final output with all predictions
    final_df = pd.concat(processed_dfs, ignore_index=True)
    output_path = 'out.csv'
    final_df.to_csv(output_path, index=False)
    print(f"\n{'='*80}")
    print(f"Successfully completed! Results saved to: {output_path}")
    print(f"{'='*80}")
