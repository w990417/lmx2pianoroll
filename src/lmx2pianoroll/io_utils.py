import os
import json
import pandas as pd
from lmx2pianoroll.utils import is_pitch, is_tuplet, is_voice, is_duration, is_modifier, is_structure, is_rest

def process_log_probs(raw_log_probs_str:str) -> list[float]:
    """Convert log probability values from string to a list. Also strips the [[double bracket]] into a [single bracket]."""
    
    raw_log_probs = json.loads(raw_log_probs_str.strip('"'))
    log_probs = raw_log_probs[0] if isinstance(raw_log_probs[0], list) else raw_log_probs
    
    return log_probs


def clean_lmx(lmx_str:str, log_probs_str:str) -> tuple[str, str]:
    """Zip LMX tokens and log_probabilities and only keep the wanted token-confidence pair.
    If the number of log probabilities are greater than the number of LMX tokens, drop the last log probability
    """

    lmx_tokens:list[str] = lmx_str.split()
    log_probs_list:list[float] = process_log_probs(log_probs_str)

    # drop the last log_probs (match lmx tokens and log_probs lengths)
    if len(lmx_tokens) + 1 == len(log_probs_list):
        log_probs_list = log_probs_list[:-1]
    elif len(lmx_tokens) == len(log_probs_list):
        pass
    else:
        raise ValueError(f"Unexpected lengths of lmx_tokens and log_probs. Expected log_probs to be +1 of lmx tokens. {len(lmx_tokens)} and {len(log_probs_list)}")
    assert len(lmx_tokens) == len(log_probs_list), f"{len(lmx_tokens)} != {len(log_probs_list)}"

    # append whitelist tokens-probs
    clean_tokens = []
    clean_probs = []

    for token, prob in zip(lmx_tokens, log_probs_list):
        #if in whitelist
        if is_pitch(token) or is_tuplet(token) or is_voice(token) or is_duration(token) or is_modifier(token) or is_structure(token) or is_rest(token):
            clean_tokens.append(token)
            clean_probs.append(prob)
            
    assert len(clean_tokens) == len(clean_probs), f"len(clean_tokens) ({len(clean_tokens)}) != len(clean_probs) ({len(clean_probs)})"
    
    return " ".join(clean_tokens), str(clean_probs) # type: ignore


def process_csv_file(input_csv: str, output_csv: str):
    # confirm overwrite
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

