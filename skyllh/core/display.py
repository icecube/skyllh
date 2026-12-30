"""The display module provides global settings for pretty command line
displaying.
"""

import numpy as np

# Define the width (number of characters) of the display.
PAGE_WIDTH = 80

# Define the width (number of characters) for each text block indentation.
INDENTATION_WIDTH = 4


class ANSIColors:
    """This class defines the ANSI color codes, which can be used to change
    the text color in a terminal.
    """

    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


def add_leading_text_line_padding(padwidth: int, text: str) -> str:
    """Adds leading white spaces to all the lines of the given text.

    Parameters
    ----------
    padwidth
        The width of the padding.
    text
        The text with new line characters for each line.

    Returns
    -------
    padded_text
        The text where each line is padded with the given number of whitespaces.
    """
    return '\n'.join([' ' * padwidth + line for line in text.split('\n')])


def array_summary(arr: np.ndarray | None) -> str:
    """Creates a one-line summary of the given array for pretty printing.

    The value range is shown for boolean and numeric arrays. Empty arrays and
    arrays of other types, e.g. structured arrays, have no printable range, so
    their size is shown instead.

    Parameters
    ----------
    arr
        The array to summarize, or None if there are no values yet.

    Returns
    -------
    s
        The summary of the array.
    """
    if arr is None:
        return f'{{dtype: None, vmin: {np.nan: .3e}, vmax: {np.nan: .3e}}}'
    if arr.size == 0 or arr.dtype.kind not in 'biufc':
        return f'{{dtype: {arr.dtype!s}, size: {arr.size}}}'
    return f'{{dtype: {arr.dtype!s}, vmin: {np.min(arr): .3e}, vmax: {np.max(arr): .3e}}}'
