"""
Darija Toxicity Detection - Text Cleaning Module

This module provides the DarijaCleaner class for preprocessing Moroccan Darija
and Arabizi text before toxicity classification.
"""

import re
from typing import Union


class DarijaCleaner:
    """
    Text cleaner for Moroccan Darija and Arabizi preprocessing.
    
    This class handles common patterns in Arabizi text including:
    - Punctuation removal (salam!! -> salam)
    - Separator cleaning (w.a.l.o -> walo)
    - Spaced character fixing (n 3 a l -> n3al)
    - Character elongation (heeeey -> hey)
    
    Example:
        >>> cleaner = DarijaCleaner()
        >>> cleaned = cleaner.clean_text("w.a.l.o")
        >>> print(cleaned)
        walo
    """
    
    def __init__(self):
        """Initialize the DarijaCleaner."""
        pass

    @staticmethod
    def clean_text(text: Union[str, any]) -> str:
        """
        Clean and normalize Darija/Arabizi text.
        
        Applies the following transformations:
        1. Converts to lowercase
        2. Removes ALL punctuation and symbols (keeping letters, numbers, spaces)
        3. Fixes spaced single characters
        4. Collapses character elongation (3+ repetitions)
        5. Normalizes whitespace
        """
        if text is None:
            return ""
            
        if not isinstance(text, str):
            text = str(text)

        # 1. Lowercase (for consistency)
        text = text.lower()

        # 2. Remove ALL Punctuation & Symbols (Key Fix)
        # Regex explanation:
        # [^\w\s] matches any character that is NOT a letter, number, or whitespace.
        # |_      explicitly matches underscores (since \w includes underscores).
        # This handles: "w.a.l.o", "salam!!", "test_word", "#hashtag"
        text = re.sub(r'[^\w\s]|_', '', text)

        # 3. Fix spaced single characters (e.g., "n 3 a l" -> "n3al")
        # Only removes space between single characters to preserve multi-word phrases
        # Regex explanation:
        # (?<=\b[a-z0-9]) : Lookbehind for a single char preceded by a word boundary
        # \s+             : The space to remove
        # (?=[a-z0-9]\b)  : Lookahead for a single char followed by a word boundary
        text = re.sub(r'(?<=\b[a-z0-9])\s+(?=[a-z0-9]\b)', '', text)

        # 4. Collapse characters repeated 3 or more times
        # Example: "heeeey" -> "hey"
        text = re.sub(r'(.)\1{2,}', r'\1', text)

        # 5. Final cleanup of extra spaces
        text = re.sub(r'\s+', ' ', text).strip()

        return text


if __name__ == "__main__":
    # Test the cleaner to verify functionality
    examples = [
        "i n 3 a l",               # Should become "in3al"
        "w.a.l.o",               # Should become "walo"
        "salam!!",               # Should become "salam"
        "!!!S-a-f-e!!!",         # Should become "safe"
        "3.14"                   # Should become "314"
    ]
    
    print("Testing DarijaCleaner:")
    print("-" * 50)
    for ex in examples:
        cleaned = DarijaCleaner.clean_text(ex)
        print(f"Original: '{ex:20}' → Cleaned: '{cleaned}'")