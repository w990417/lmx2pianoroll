import re
import numpy as np
from lmx2pianoroll.types import Note
from lmx2pianoroll.utils import is_pitch, is_tuplet, is_voice, is_duration, is_modifier, is_structure, is_rest, get_midi_index, process_log_probs
from lmx2pianoroll.constants import DURATION_MAP


def parse_lmx(lmx_str:str, log_probs:str, resolution:int=48) -> tuple[list[Note], int]:
    """Parse partwise LMX string to a 2D tensor. Input lmx_str and log_probs from cleaned.csv.
    
    - resolution:int=48
            Ticks per quarter note.
    """
    # prepare tokens and confidences
    lmx_tokens = lmx_str.split()
    list_log_probs:list[float] = process_log_probs(log_probs)
    list_confidence = np.exp(list_log_probs)
    if (len(lmx_tokens) + 1) == len(list_confidence):
        list_confidence = list_confidence[:-1]
    assert len(lmx_tokens) == len(list_confidence), f"len(lmx_tokens) ({len(lmx_tokens)}) != len(list_confidence) ({len(list_confidence)})"

    # state variables (memories)
    pending_notes = []          # [{pitch_token, midi_pitch, confidence, duration}, ...]
    measure_accidentals = {}    # {"F4": 1, "G3": -1, ...}. Resets every 'measure' token.
    active_ties = {}            # {pitch_token: Note}

    # state variables (playhead/measure/voice)
    playheads = {1:0, 2:0, 3:0}  # last active tick for each voice
    last_duration = 0           # to know how far to advance the playhead
    is_in_chord = False         # flags if the next note is part of a chord
    curr_segment_ticks = 0      # how many ticks for the current note's duration?
    is_tied_continuation = False

    measure_start_tick = 0      # start tick of current measure
    measure_max_tick = 0        # furthest tick reached by any voice within current measure (high-water mark)
    curr_voice = 1              # current voice (default = voice:1)


    # empty init
    curr_note = Note()


    # main processing loop
    for token, conf in zip(lmx_tokens, list_confidence):
        
        if is_pitch(token) or is_rest(token):
            
            # for <measure> <rest> without rest duration
            if curr_note.pitch_token == 'rest' and curr_note.duration == 0:
                curr_note.duration = int(resolution * DURATION_MAP['whole'])
                last_duration = curr_note.duration

            # move playhead for pending_notes
            if not is_in_chord:   
                playheads[curr_voice] += last_duration
                measure_max_tick = max(playheads.values())

            if is_pitch(token):
                # consume chord flag
                curr_note_is_chord = is_in_chord
                is_in_chord = False
                last_duration = 0 # reset so we dont double advance
                
                # extend current note
                if token in active_ties:
                    curr_note = active_ties[token]
                    is_tied_continuation = True
                    
                else:
                    offset = measure_accidentals.get(token, 0)
                    midi_pitch = get_midi_index(token, offset)

                    curr_note = Note(pitch_token = token,
                                    midi_pitch = midi_pitch,
                                    confidence = [conf],
                                    start_tick= playheads[curr_voice],
                                    duration = 0,
                                    is_chord = curr_note_is_chord,
                                    is_tied = False
                                    )
                    pending_notes.append(curr_note)
                    is_tied_continuation = False
                    
            if is_rest(token):
                curr_note = Note(pitch_token = token, # "rest"
                                midi_pitch = -1,
                                confidence = [conf],
                                start_tick= playheads[curr_voice],
                                duration = 0, # default = 'whole' until modified
                                is_chord = False,  # never chord
                                is_tied = False
                                )
                pending_notes.append(curr_note)
                is_tied_continuation = False

        

        elif is_structure(token):
            if token == 'measure':
                
                # flush the final duration of the previous measure
                playheads[curr_voice] += last_duration
                last_duration = 0

                # calculate high-water mark for the new measure
                measure_max_tick = max(playheads.values())

                # init new measure't start tick <- end of last measure's tick
                measure_start_tick = measure_max_tick
                
                # reset playheads to start of new measure
                for key in playheads:
                    playheads[key] = measure_start_tick
                
                
                # clear accidentals (unless tied note with accidental carries on.)
                measure_accidentals.clear()


            elif token == 'chord':
                is_in_chord = True  # set flag for upcoming pitch token
            
            elif token in {'tied:start', 'tied:stop'}:
                # not in_chord -> grab last note. in_chord -> grab the same note from the tie
                if is_in_chord:
                    curr_note = pending_notes[-1]
                else:
                    midi_pitch = curr_note.midi_pitch
                    curr_note = active_ties.get(curr_note.pitch_token, pending_notes[-1])


                if token == 'tied:start':
                    curr_note.is_tied = True
                    active_ties[curr_note.pitch_token] = curr_note # insert to active_ties

                if token == 'tied:stop':
                    curr_note.is_tied = False
                    active_ties.pop(curr_note.pitch_token, None)

        
        elif is_modifier(token):
            if not pending_notes:
                raise ValueError("modifier encountered while pending_notes is empty")
            
            if token == 'sharp':
                curr_note.midi_pitch += 1
                measure_accidentals[curr_note.pitch_token] = 1
            
            if token == 'flat':
                curr_note.midi_pitch -= 1
                measure_accidentals[curr_note.pitch_token] = -1
            
            if token == 'natural':
                # debugging rest interacting with natural
                if curr_note.pitch_token == 'rest':
                    curr_note.midi_pitch = 0
                else:
                    curr_note.midi_pitch = get_midi_index(curr_note.pitch_token, offset=0)
                
                measure_accidentals.pop(curr_note.pitch_token, None) # reset accidental memory                
            
            if token == 'double-sharp':
                curr_note.midi_pitch += 2
                measure_accidentals[curr_note.pitch_token] = 2

            elif token == 'flat-flat':
                curr_note.midi_pitch -= 2
                measure_accidentals[curr_note.pitch_token] = -2
            
            # update confidence
            curr_note.confidence.append(conf)
        
        elif is_duration(token):
            if token == 'dot':                              
                if curr_segment_ticks == 0:
                    raise ValueError('"dot" token encountered before duration token')
    
                dot_ticks = int(curr_segment_ticks * 0.5)
                curr_note.duration += dot_ticks # update Note() value
                curr_segment_ticks += dot_ticks # update state var
            
            else: # base durations (not 'dot')
                ticks = int(resolution * DURATION_MAP[token])
                curr_note.duration += ticks
                curr_segment_ticks = ticks
            
            last_duration = curr_segment_ticks # updated on next is_pitch or is_rest
            
            # update confidence
            curr_note.confidence.append(conf)
        
        elif is_tuplet(token):
            tuplet_match = re.fullmatch(r"(\d+)in(\d+)", token)
            if tuplet_match:
                n, m = map(int, tuplet_match.groups())
                ratio = m/n

                # adjust the last duration that was added (turn into tuplet duration)
                curr_note.duration -= curr_segment_ticks # shouldn't have added the whole duration (we need to ONLY add the tuplet duration)
                tuplet_segment_ticks = round(curr_segment_ticks * ratio)
                curr_note.duration += tuplet_segment_ticks
                curr_segment_ticks = tuplet_segment_ticks

                # update confidence
                curr_note.confidence.append(conf)

        elif is_voice(token): 
            curr_voice = is_voice(token)
            
            # retroactively modify the start tick of the current note
            if not is_tied_continuation:
                curr_note.start_tick = playheads[curr_voice]
    
    playheads[curr_voice] += last_duration

    return pending_notes, measure_max_tick

