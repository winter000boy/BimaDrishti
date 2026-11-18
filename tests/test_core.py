"""Offline checks for the claim rule and the model pipeline (no internet needed).

Run:  python tests/test_core.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.claim import verify_claim
from src.predict import UNet, farm_grid, load_model, square_farm, water_probability

NORM = {'VV': (-24.5, -2.4, -10.5, 4.1), 'VH': (-35.2, -9.5, -17.3, 4.7)}   # dB ranges like the training data


def save_checkpoint(path, s1_is_db=True):
    torch.save({'state_dict': UNet(2, 8).state_dict(), 'channels': [0, 1], 'channel_names': ['VV', 'VH'], 'norm': NORM,
                'threshold': 0.5, 's1_is_db': s1_is_db, 'base_channels': 8}, path)


def test_claim_rules():
    assert verify_claim(60, 55, 0.95, 2, 50_000) == {'claimed_%': 60, 'satellite_%': 55, 'decision': 'APPROVE',
        'reason': 'claim within 15 points of the satellite estimate', 'sum_insured_Rs': 100_000, 'payout_Rs': 60_000}
    assert verify_claim(65, 50, 0.95)['decision'] == 'APPROVE'               # gap exactly 15
    assert verify_claim(80, 50, 0.95)['decision'] == 'MANUAL REVIEW'         # gap exactly 30
    flag = verify_claim(90, 20, 0.95, 2, 50_000)
    assert flag['decision'] == 'FLAG' and flag['payout_Rs'] == 0
    assert verify_claim(60, 55, 0.5)['decision'] == 'MANUAL REVIEW'         # radar covers too little of the farm


def test_farm_grid():
    crs, _, shape, mask, area = farm_grid(square_farm(32.03, 75.05))      # 200 m x 200 m in Gurdaspur
    assert crs == 'EPSG:32643'                                            # UTM zone 43N
    assert abs(area - 4.0) < 0.05, area
    assert 380 <= mask.sum() <= 420, mask.sum()                            # ~400 pixels of 10 m
    assert 220 <= min(shape) and max(shape) <= 224, shape                  # farm + 1 km margin each side
    for bad in ({'type': 'Point', 'coordinates': [75, 32]}, square_farm(32.03, 75.05, half_m=20_000), square_farm(32.03, 75.05, half_m=2)):
        try:
            farm_grid(bad)
        except ValueError:
            continue
        raise AssertionError(f'farm_grid accepted {bad}')


def test_model():
    with tempfile.TemporaryDirectory() as tmp:
        save_checkpoint(f'{tmp}/new.pt')
        model, ck = load_model(f'{tmp}/new.pt')
        raw = np.random.default_rng(0).normal(-12, 5, (2, 101, 133)).astype(np.float32)
        raw[:, :10, :10] = np.nan                                         # missing radar must not break the model
        p = water_probability(model, ck, raw)
        assert p.shape == (101, 133) and np.isfinite(p).all() and 0 <= p.min() and p.max() <= 1
        save_checkpoint(f'{tmp}/old.pt', s1_is_db=False)                  # a model from before the band-order fix
        try:
            load_model(f'{tmp}/old.pt')
        except ValueError:
            return
        raise AssertionError('old model was accepted')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
