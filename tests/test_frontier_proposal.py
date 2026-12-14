from garvis.frontier_proposal import FrontierSession, propose_frontier


def record(outcome='VERIFIED_SOURCE', blob='a'):
    return {
        'origin': 'a', 'outcome': outcome,
        'raw_pre': {'blob': blob, 'imports': {'b': ['x'], 'c': ['y']}},
        'prediction_sha256': 'fixture',
    }


def test_unpinned_proposal():
    result = propose_frontier([record()], {'a': 'a', 'b': 'b'})
    assert len(result) == 1 and result[0]['target'] == 'c'
    assert result[0]['requires_scope_approval'] is True
    assert result[0]['status'] == 'PROPOSED_UNVERIFIED'


def test_negative_and_stale():
    assert not propose_frontier(
        [record('FAILED'), record('AMBIGUOUS'), record(blob='wrong')], {'a': 'a'}
    )


def test_duplicates():
    assert len(propose_frontier([record(), record()], {'a': 'a', 'b': 'b'})) == 1


def test_idle():
    s = FrontierSession()
    assert not s.observe_tick({'new_reports': [{}]})
    assert s.observe_tick({'new_reports': []})
    assert s.exhausted
    assert not FrontierSession().exhausted
