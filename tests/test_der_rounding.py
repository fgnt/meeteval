from decimal import Decimal

import pytest

from meeteval.der.api import dscore
from meeteval.der.md_eval import DiaErrorRate
from meeteval.io import RTTM, UEM


@pytest.mark.parametrize('count, duration, expected_der', [
    (1, '0.0855716', '5.9281'),
    (8, '0.01000049', '50.7248'),
])
def test_short_scored_speaker_time(count, duration, expected_der):
    recordings = [f'rec{i}' for i in range(count)]
    reference = RTTM.parse(''.join(
        f'SPEAKER {rec} 1 0 {duration} <NA> <NA> speaker <NA> <NA>\n'
        for rec in recordings
    ))
    hypothesis = reference + RTTM.parse(''.join(
        f'SPEAKER {rec} 1 0.5 0.507273 <NA> <NA> false_alarm <NA> <NA>\n'
        for rec in recordings
    ))
    uem = UEM.parse(''.join(f'{rec} 1 0 2\n' for rec in recordings))

    result = dscore(reference, hypothesis, collar=0, uem=uem)
    assert {rec: score.error_rate for rec, score in result.items()} == {
        rec: Decimal(expected_der) for rec in recordings
    }


def test_inconsistent_der_still_rejected():
    with pytest.raises(AssertionError):
        DiaErrorRate(5.93, 0.085572, 0, 0.507273, 0)
