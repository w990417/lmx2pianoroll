from dataclasses import dataclass, fields


@dataclass
class Note:
    pitch_token: str
    midi_pitch: int
    confidence: list[float]
    duration: int
    is_chord: bool
    is_tied: bool
    start_tick: int

    def __init__(self, **kwargs):
        # init to None (for empty init)
        for field in fields(self):
            setattr(self, field.name, None)
        
        # override with provided kwargs
        for k, v in kwargs.items():
            if k in (f.name for f in fields(self)):
                setattr(self, k, v)