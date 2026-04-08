import re


# relative to quarter notes
DURATION_MAP = {
    'whole': 4.0,
    'half': 2.0,
    'quarter': 1.0,
    'eighth': 0.5,
    '16th': 0.25,
    '32nd': 0.125,
    '64th': 0.0625
}

DURATION_TOKENS = {'whole', 'half', 'quarter', 'eighth', '16th', '32nd', '64th', 'dot'}
MODIFIER_TOKENS = {'sharp', 'flat', 'natural', 'double-sharp', 'flat-flat'}
STRUCTURE_TOKENS = {'measure', 'chord', 'tied:start', 'tied:stop'}
REST_TOKENS = {'rest'}

PITCH_PATTERN = re.compile(r"([A-G])(\d)")
TUPLET_PATTERN = re.compile(r"(\d+)in(\d+)")
VOICE_PATTERN = re.compile(r"voice:(\d)")