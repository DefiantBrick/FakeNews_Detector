import os
import pandas as pd

def shrink_split(input_path, output_path, target_samples):
    if not os.path.exists(input_path):
        print(f"Skipping: File not found at {input_path}")
        return

    print(f"Reading {os.path.basename(input_path)}...")
    df = pd.read_csv(input_path, sep="\t")
    original_size = len(df)

    label_col = '2_way_label' if '2_way_label' in df.columns else 'label'
    if label_col not in df.columns:
        print(f"Error: Missing label column in {os.path.basename(input_path)}")
        print(f"Available columns are: {list(df.columns)}")
        return

    if original_size <= target_samples:
        print(f"{os.path.basename(input_path)} is already small ({original_size:,} rows). Saving copy.")
        df.to_csv(output_path, sep="\t", index=False)
        return

    frac_needed = target_samples / original_size

    shrunk_df = df.groupby(label_col, group_keys=False).sample(
        frac=frac_needed, 
        random_state=42
    )
    
    shrunk_df = shrunk_df.head(target_samples).reset_index(drop=True)

    if label_col in shrunk_df.columns:
        shrunk_df.to_csv(output_path, sep="\t", index=False)
        print(f"Shrunk from {original_size:,} to {len(shrunk_df):,} rows -> Saved to {os.path.basename(output_path)}")
        print(f"Class Distribution:\n{shrunk_df[label_col].value_counts().to_string()}\n")
    else:
        print(f"Unexpected Error: '{label_col}' disappeared during sampling pipeline.")

SPLITS_TO_PROCESS = [
    {
        "input": "./data/multimodal_train.tsv",
        "output": "./data/multimodal_train_shrunk.tsv",
        "target": 20000
    },
    {
        "input": "./data/multimodal_validate.tsv",
        "output": "./data/multimodal_val_shrunk.tsv",
        "target": 2000
    },
    {
        "input": "./data/multimodal_test.tsv",
        "output": "./data/multimodal_test_shrunk.tsv",
        "target": 2000
    }
]

os.makedirs("./data", exist_ok=True)

for split in SPLITS_TO_PROCESS:
    shrink_split(split["input"], split["output"], split["target"])
print("All targets processed successfully!")