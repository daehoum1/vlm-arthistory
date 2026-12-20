"""Shared labels, prompts and answer parsing."""
import re
import difflib

STYLE_NAMES = {
    'Abstract_Expressionism': 'Abstract Expressionism',
    'Action_painting': 'Action Painting',
    'Analytical_Cubism': 'Analytical Cubism',
    'Art_Nouveau_Modern': 'Art Nouveau',
    'Baroque': 'Baroque',
    'Color_Field_Painting': 'Color Field Painting',
    'Contemporary_Realism': 'Contemporary Realism',
    'Cubism': 'Cubism',
    'Early_Renaissance': 'Early Renaissance',
    'Expressionism': 'Expressionism',
    'Fauvism': 'Fauvism',
    'High_Renaissance': 'High Renaissance',
    'Impressionism': 'Impressionism',
    'Mannerism_Late_Renaissance': 'Mannerism',
    'Minimalism': 'Minimalism',
    'Naive_Art_Primitivism': 'Naive Art',
    'New_Realism': 'New Realism',
    'Northern_Renaissance': 'Northern Renaissance',
    'Pointillism': 'Pointillism',
    'Pop_Art': 'Pop Art',
    'Post_Impressionism': 'Post-Impressionism',
    'Realism': 'Realism',
    'Rococo': 'Rococo',
    'Romanticism': 'Romanticism',
    'Symbolism': 'Symbolism',
    'Synthetic_Cubism': 'Synthetic Cubism',
    'Ukiyo_e': 'Ukiyo-e',
}
ALIASES = {
    'late renaissance': 'Mannerism_Late_Renaissance',
    'primitivism': 'Naive_Art_Primitivism',
    'naive art primitivism': 'Naive_Art_Primitivism',
    'naïve art': 'Naive_Art_Primitivism',
    'art nouveau modern': 'Art_Nouveau_Modern',
    'color field': 'Color_Field_Painting',
    'colour field painting': 'Color_Field_Painting',
    'action painting': 'Action_painting',
    'post impressionism': 'Post_Impressionism',
    'postimpressionism': 'Post_Impressionism',
    'ukiyo e': 'Ukiyo_e',
    'nouveau realisme': 'New_Realism',
}

def _norm(s: str) -> str:
    s = s.lower().replace('-', ' ').replace('_', ' ')
    s = re.sub(r'[^a-zïé ]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()

_LOOKUP = {_norm(v): k for k, v in STYLE_NAMES.items()}
_LOOKUP.update({_norm(k): v for k, v in ALIASES.items()})
_KEYS = sorted(_LOOKUP, key=len, reverse=True)

STYLE_LIST_TEXT = ', '.join(sorted(STYLE_NAMES.values()))

PROMPTS = {
    'style': ('Which art style or movement does this painting belong to? '
              f'Choose exactly one from the following list: {STYLE_LIST_TEXT}. '
              'Answer with the style name only.'),
    'year': ('In what year was this painting most likely created? '
             'Answer with a single four-digit year only.'),
}

def parse_style(text: str):
    """Return (style_key or None, status)."""
    t = _norm(text)
    if t in _LOOKUP:
        return _LOOKUP[t], 'exact'
    for k in _KEYS:  # longest name contained in the answer
        if re.search(rf'\b{re.escape(k)}\b', t):
            return _LOOKUP[k], 'contains'
    m = difflib.get_close_matches(t, _KEYS, n=1, cutoff=0.8)
    if m:
        return _LOOKUP[m[0]], 'fuzzy'
    return None, 'fail'

def parse_year(text: str):
    """Return (year or None, status)."""
    m = re.search(r'(?<!\d)(1[0-9]\d\d|20[0-2]\d)s?(?!\d)', text)
    if m:
        y = int(m.group(1))
        return (y + 5 if text[m.end(1):m.end(1) + 1] == 's' else y), 'year'
    m = re.search(r'(\d{1,2})(?:st|nd|rd|th)\s+century', text.lower())
    if m:
        return (int(m.group(1)) - 1) * 100 + 50, 'century'
    return None, 'fail'
