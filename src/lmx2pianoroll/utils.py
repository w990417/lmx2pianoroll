import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from lmx2pianoroll.constants import DURATION_TOKENS, MODIFIER_TOKENS, STRUCTURE_TOKENS, REST_TOKENS, PITCH_PATTERN, TUPLET_PATTERN, VOICE_PATTERN


def is_pitch(token:str) -> bool:
    return bool(PITCH_PATTERN.fullmatch(token))


def is_rest(token:str) -> bool:
    return token in REST_TOKENS


def is_tuplet(token:str) -> bool:
    return bool(TUPLET_PATTERN.fullmatch(token))


def is_voice(token:str) -> int:
    regex_match = VOICE_PATTERN.match(token)
    if regex_match:
        voice_idx = regex_match.group(1)
        return int(voice_idx)
    return 0


def is_duration(token:str) -> bool:
    return token in DURATION_TOKENS


def is_modifier(token:str) -> bool:
    return token in MODIFIER_TOKENS


def is_structure(token:str) -> bool:
    return token in STRUCTURE_TOKENS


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
    
    return " ".join(clean_tokens), str(clean_probs)


def get_midi_index(pitch_str:str, offset:int=0, shift:bool=True, check_range:bool=True)->int:
    """Maps LMX pitch label (C4, E5, B2 etc.) to 0-87 index (piano roll range)
    - offset:int=0
            Shifts pitch when accidentals are encountered.    
    - shift:bool=True
            If True, shift the Scientific Pitch Notation (SPN; C4=60; A0=21)
            to 88 pitches dim (0~87; A0=0)

    - check_range:bool=True
            If True, check that the output integer is within the range [0,87]
    """
    
    note_name_map = {'C':0, 'D':2, 'E':4, 'F':5, 'G':7, 'A':9, 'B':11}
    pitch_regex = PITCH_PATTERN.match(pitch_str)
    if not pitch_regex:
        raise ValueError(f"pitch token is not recognised.")

    pitch_name, octave = pitch_regex.groups()
    midi_pitch = note_name_map[pitch_name] + ((int(octave) + 1) * 12) # C1 -> 24

    if offset:
        midi_pitch += offset

    if shift:
        midi_pitch -= 21
    
    if check_range:
        assert 0 <= midi_pitch <= 87, "midi_pitch is outside the range of [0,87]"

    return midi_pitch

def plot_piano_roll(tensor: torch.Tensor, show_full_height:bool=True):
    """Plots the full tensor with average confidence in the title."""
    data = tensor.detach().cpu().numpy()
    
    if data.ndim == 3:
        num_channels = data.shape[0]
        for instrument_idx in range(num_channels):
            _plot_single_channel(data[instrument_idx], instrument_idx+1, show_full_height)
    else:
        _plot_single_channel(data, instrument_idx=0, show_full_height=show_full_height)


def _plot_single_channel(data:np.ndarray, instrument_idx:int, show_full_height:bool):
    # Calculate average of all non-zero values
    non_zero_vals = data[data > 0]
    average_confidence = non_zero_vals.mean() if non_zero_vals.size > 0 else 0.0
    
    # Find active notes for zooming
    active_pitches = np.where(data.max(axis=1) > 0)[0]
    if len(active_pitches) == 0:
        print("Tensor is empty.")
        return

    plt.figure(figsize=(15, 5))
    plt.imshow(data, aspect='auto', origin='lower', cmap='magma', interpolation='nearest')
    
    if show_full_height: # show the whole 88 notes
        plt.ylim(0, 87)
    else:    
        plt.ylim(max(0, active_pitches.min() - 2), min(127, active_pitches.max() + 2))
    

    # Visual formatting
    plt.colorbar(label='Confidence')
    plt.xlabel('Ticks')
    plt.ylabel('MIDI Pitch')
    
    # add average confidence to title
    if instrument_idx:
        plt.title(f"Instrument {instrument_idx} | Average confidence = {average_confidence:.4f}")
    else:
        plt.title(f"Average confidence = {average_confidence:.4f}")
    plt.show()


def merge_violin_channels(stacked_tensor: torch.Tensor) -> torch.Tensor:
    """
    Merges violin channels (0 and 1) into a single channel.
    Conflicts (same time, same pitche) are resolved by keeping all active pitches
    but assigning them the maximum confidence present at that tick.
    """
    
    violin_1 = stacked_tensor[0]
    violin_2 = stacked_tensor[1]
    viola_cello = stacked_tensor[2:]

    merged_violins = torch.maximum(violin_1, violin_2).unsqueeze(0)
    merged_tensor = torch.cat([merged_violins, viola_cello], dim=0)

    assert merged_tensor.shape[0] == 3, "[DEBUG] unexpected tensor shape after merging violin channels"
    
    return merged_tensor

