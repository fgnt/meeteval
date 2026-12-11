import pytest

import meeteval
from meeteval.io import SegLST


def _many_speakers(num_speakers):
    """One segment per speaker, the same words in reference and hypothesis."""
    return SegLST([
        {'session_id': 'a', 'speaker': f'spk{i}', 'start_time': i, 'end_time': i + 1, 'words': f'word{i}'}
        for i in range(num_speakers)
    ])


def test_exact_orc_keeps_its_limit():
    segments = _many_speakers(11)
    with pytest.raises(RuntimeError, match='Are you sure'):
        meeteval.wer.orcwer(segments, segments)


@pytest.mark.parametrize('wer', ['greedy_orcwer', 'greedy_tcorcwer'])
def test_greedy_orc_accepts_many_speakers(wer):
    segments = _many_speakers(30)
    kwargs = {'collar': 5} if 'tc' in wer else {}
    er = getattr(meeteval.wer, wer)(segments, segments, **kwargs)['a']
    assert er.errors == 0


def test_cpwer_accepts_broadcast_numbers_of_speakers():
    segments = _many_speakers(30)
    assert meeteval.wer.cpwer(segments, segments)['a'].errors == 0
    with pytest.raises(RuntimeError, match='Are you sure'):
        meeteval.wer.cpwer(_many_speakers(51), _many_speakers(51))
