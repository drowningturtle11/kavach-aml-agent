import re


def inr(x: float) -> str:
    """Indian digit grouping: 1234567 -> Rs 12,34,567"""
    neg = x < 0
    x = abs(int(round(x)))
    s = str(x)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
        s = head + "," + tail
    return ("-" if neg else "") + "Rs " + s
