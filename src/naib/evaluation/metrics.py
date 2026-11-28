from __future__ import annotations


def automatic_asr_note() -> str:
    return (
        "Automatic ASR CER/WER is supplementary. It cannot measure naturalness, "
        "Hassaniya pronunciation accuracy, or perceived speaker consistency."
    )


def cer(reference: str, hypothesis: str) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    previous = list(range(len(reference) + 1))
    for i, hyp_char in enumerate(hypothesis, 1):
        current = [i]
        for j, ref_char in enumerate(reference, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (hyp_char != ref_char),
            ))
        previous = current
    return previous[-1] / len(reference)
