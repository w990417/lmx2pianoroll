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
        raise ValueError("pitch token is not recognised.")

    pitch_name, octave = pitch_regex.groups()
    midi_pitch = note_name_map[pitch_name] + ((int(octave) + 1) * 12) # C1 -> 24

    if offset:
        midi_pitch += offset

    if shift:
        midi_pitch -= 21
    
    if check_range:
        assert 0 <= midi_pitch <= 87, "midi_pitch is outside the range of [0,87]"

    return midi_pitch

def plot_piano_roll(tensor: torch.Tensor):
    """Plots the full tensor with average confidence in the title."""
    data = tensor.detach().cpu().numpy()
    
    # Calculate average of all non-zero values
    non_zero_vals = data[data > 0]
    avg_conf = non_zero_vals.mean() if non_zero_vals.size > 0 else 0.0
    
    # Find active notes for zooming
    active_pitches = np.where(data.max(axis=1) > 0)[0]
    if len(active_pitches) == 0:
        print("Tensor is empty.")
        return

    plt.figure(figsize=(15, 5))
    plt.imshow(data, aspect='auto', origin='lower', cmap='magma', interpolation='nearest')
    
    # Visual formatting
    plt.ylim(max(0, active_pitches.min() - 2), min(127, active_pitches.max() + 2))
    plt.colorbar(label='Confidence')
    plt.xlabel('Ticks')
    plt.ylabel('MIDI Pitch')
    
    # Updated title
    plt.title(f"average confidence = {avg_conf:.4f}")
    plt.show()