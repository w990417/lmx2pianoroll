import numpy as np
import torch
from lmx2pianoroll.types import Note


def bake_piano_roll(pending_notes: list[Note], total_ticks:int, max_midi:int=88, show_confidence:bool=True) -> torch.Tensor:
    """Convert pending_notes from parse_lmx() into piano roll (np.ndarray)
    
    - total_ticks
            The length (tick count) of the output piano roll.
    
    - show_confidence
            Tensor values are confidence values for each note. If False, 1 for note, 0 for rest.
    """

    piano_roll = torch.zeros((max_midi, total_ticks))

    for note in pending_notes:
        
        # keep 0s for rests
        if note.pitch_token == 'rest' or note.midi_pitch == -1:
            continue
        
        start_tick = note.start_tick
        end_tick = note.start_tick + note.duration
        if show_confidence:
            # average_confidence = sum(note.confidence) / len(note.confidence)
            # piano_roll[note.midi_pitch, start_tick:end_tick] = average_confidence
            average_confidence = sum(note.confidence) / len(note.confidence)
            
            # if multi-voice conflict (same tick, same pitch) -> keep higher confidence
            current_slice = piano_roll[note.midi_pitch, start_tick:end_tick]
            new_confidence_slice = torch.full_like(current_slice, average_confidence)
            piano_roll[note.midi_pitch, start_tick:end_tick] = torch.maximum(current_slice, new_confidence_slice)
        else:
            piano_roll[note.midi_pitch, start_tick:end_tick] = 1.0


    return piano_roll
