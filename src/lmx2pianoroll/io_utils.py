import os
import json
import pandas as pd
import torch
import torch.nn.functional as F
from lmx2pianoroll.utils import clean_lmx
from lmx2pianoroll.parser import parse_lmx
from lmx2pianoroll.transform import bake_piano_roll


def clean_csv(input_csv: str, output_csv: str):
    # confirm overwrite existing file
    if os.path.exists(output_csv):
        user_input = input(f"File {output_csv} already exists. Overwrite? (y/n)")
        if user_input.lower() != 'y':
            print("Operation cancelled.")
            return

    # Load the CSV
    df = pd.read_csv(input_csv)
    
    # apply function row by row
    results = df.apply(
        lambda row: clean_lmx(str(row.iloc[1]), str(row.iloc[2])), 
        axis=1
    )
    
    clean_lmx_list, clean_probs_list = zip(*results)
    df.iloc[:, 1] = clean_lmx_list # type: ignore
    df.iloc[:, 2] = clean_probs_list # type: ignore
    
    # Save output
    df.to_csv(output_csv, index=False)
    print(f"Successfully processed {len(df)} rows. Saved to: {output_csv}")


def process_csv(csv_path: str, output_dir: str, max_counter: int | None = None) -> None:
    """
    Reads OMR .csv, parses LMX to piano rolls, stacks instruments by section,
    and saves each section as a separate .pt file to disk.

    csv_path: str
        Path to the input dataset.
    output_dir: str
        Directory to save the resulting .pt files. Created if it does not exist.
    max_counter: int
        For testing purposes. Limits the number of section IDs to parse.
    """
    
    os.makedirs(output_dir, exist_ok=True)
    dataframe = pd.read_csv(csv_path)


    # helper function to extract identifiers from the image path
    def extract_group_identifier_and_instrument_index(filepath: str) -> tuple[str, int]:
        filename = os.path.basename(filepath).replace(".png", "")
        parts = filename.rsplit(":", 1)
        return parts[0], int(parts[1])


    # extract identifiers and populate new columns in the dataset
    dataframe[['group_id', 'instrument_index']] = dataframe['Image Path'].apply(
        lambda filepath: pd.Series(extract_group_identifier_and_instrument_index(filepath))
    )


    processed_groups_count = 0
    total_unique_groups = dataframe['group_id'].nunique()
    if max_counter is not None:
        total_unique_groups = min(total_unique_groups, max_counter)
    
    # Iterate through grouped data, generate tensors, and save to disk
    for group_id, group_dataframe in dataframe.groupby('group_id'):
        processed_groups_count += 1
        print(f"Processing group: {group_id} - {processed_groups_count}/{total_unique_groups}")

        group_dataframe = group_dataframe.sort_values('instrument_index')
        
        piano_rolls_list = []
        
        for _, row in group_dataframe.iterrows():
            pending_notes, total_ticks = parse_lmx(row['LMX'], row['Probabilities'])
            piano_roll_tensor = bake_piano_roll(pending_notes, total_ticks)
            piano_rolls_list.append(piano_roll_tensor)
            
        maximum_length = max(roll.shape[1] for roll in piano_rolls_list)
        padded_piano_rolls_list = []
        
        for roll in piano_rolls_list:
            if roll.shape[1] < maximum_length:
                padding_amount = maximum_length - roll.shape[1]
                # Pad only the end of the last dimension (time)
                roll = F.pad(roll, (0, padding_amount, 0, 0)) 
            padded_piano_rolls_list.append(roll)
            
        stacked_piano_roll_tensor = torch.stack(padded_piano_rolls_list, dim=0)
        
        output_file_path = os.path.join(output_dir, f"{group_id}.pt")
        torch.save(stacked_piano_roll_tensor, output_file_path)
        
        if max_counter is not None and processed_groups_count >= max_counter:
            print("Reached max_counter limit. Stopping early.")
            break