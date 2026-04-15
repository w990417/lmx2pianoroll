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


def process_csv(csv_path: str, max_counter:int|None=None) -> dict[str, torch.Tensor]:
    """
    Reads OMR .csv, parses LMX to piano rolls and stacks instruments by section.
    Returns a dictionary mapping section IDs to (C,88,T) tensors.

    max_counter:int
            For testing purposes. Limits the number of section id's to parse from the .csv.
    """
    
    df = pd.read_csv(csv_path)

    def extract_id_and_instrument(path):
        filename = os.path.basename(path).replace(".png", "")
        parts = filename.rsplit(":", 1) # split the final ":" for the instrument part
        return parts[0], int(parts[1])
    
    df[['group_id', 'instr_idx']] = df['Image Path'].apply(
        lambda x: pd.Series(extract_id_and_instrument(x))
    )

    # group by group_id and process LMX
    results = {}
    counter = 0
    for group_id, group_df in df.groupby('group_id'):
        group_df = group_df.sort_values('instr_idx')

        rolls = []
        for _, row in group_df.iterrows():
            pending_notes, total_ticks = parse_lmx(row['LMX'], row['Probabilities'])
            roll = bake_piano_roll(pending_notes, total_ticks)
            rolls.append(roll)
            
        # pad to maximum length before stacking
        max_len = max(r.shape[1] for r in rolls)
        padded_rolls = []
        for r in rolls:
            if r.shape[1] < max_len:
                pad_amount = max_len - r.shape[1]
                # Pad only the end of the last dimension (time)
                r = F.pad(r, (0, pad_amount, 0, 0)) 
            padded_rolls.append(r)
            
        # stack along the channel dimension -> (C, 88, T)
        stacked_tensor = torch.stack(padded_rolls, dim=0)
        results[group_id] = stacked_tensor
        
        counter += 1
        if max_counter is not None and counter >= max_counter:
            break
        
    return results