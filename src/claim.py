"""PMFBY localized-calamity (inundation) claim decision: the same rule as Part 5 of the training notebook."""

APPROVE_TOLERANCE = 15       # claimed% - satellite% <= 15 points          -> APPROVE
FLAG_TOLERANCE    = 30       # claimed% - satellite%  > 30 points          -> FLAG (over-claim suspected)
MIN_VALID_FRAC    = 0.80     # satellite data must cover >= 80% of the farm, else MANUAL REVIEW


def verify_claim(claimed_pct, satellite_pct, valid_frac, area_ha=None, si_per_ha=None):
    if valid_frac < MIN_VALID_FRAC:
        decision, reason = 'MANUAL REVIEW', f'satellite data covers only {valid_frac:.0%} of the farm'
    else:
        gap = claimed_pct - satellite_pct
        if gap <= APPROVE_TOLERANCE:
            decision, reason = 'APPROVE', f'claim within {APPROVE_TOLERANCE} points of the satellite estimate'
        elif gap > FLAG_TOLERANCE:
            decision, reason = 'FLAG', f'claim is {gap:.0f} points above the satellite estimate'
        else:
            decision, reason = 'MANUAL REVIEW', f'claim is {gap:.0f} points above the satellite estimate'
    out = {'claimed_%': round(claimed_pct, 1), 'satellite_%': round(satellite_pct, 1), 'decision': decision, 'reason': reason}
    if area_ha is not None and si_per_ha is not None:
        out['sum_insured_Rs'] = round(area_ha * si_per_ha)
        out['payout_Rs'] = round(area_ha * si_per_ha * claimed_pct / 100) if decision == 'APPROVE' else 0
    return out
