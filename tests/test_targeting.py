# -*- coding: utf-8 -*-
# hensmith: Heat Exchanger Network Synthesis, Modeling, Integration,
# Thermodynamics, and Heuristics
# Copyright (C) 2026-, Sarang Bhagwat <sarangbhagwat.developer@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/hensmith/blob/master/LICENSE.txt
# for license details.
"""
Tests of `hensmith.targeting`.

A. Composite and grand composite curves: closed-form knots of Linnhoff &
   Hindmarsh's problem, consistency with the problem table on real-thermo
   cases, and approach contributions against an independent cascade.
B. Utility targets: the multiple-utility allocation on the grand composite
   curve with biosteam's agents (levels recomputed from the agents'
   attributes, list order, biosteam's dT, unserved remainders, served
   stretches), priced against an independent isolated pricing, a sensible
   agent's line against an independent cascade of each served stream at its
   own shift, and the balanced curves.
C. Supertargets: the area target against closed forms and an independent
   integration, the units target on references with process and utility
   pinches, the capital costs against biosteam's own costing, the
   economics, and the sweep against a closed-form optimum.
D. The facility and the report: the facility's targets equal the
   synthesis's bit for bit (before and after a simulation, with approach
   contributions and with replaced heat utilities), the report's areas
   against terminal log-mean temperature differences and against an
   independent integration on the network's own streams (branches of a
   split, phase changes), an infinite area where biosteam's utility
   crosses its stream inside the exchanger, the report at the units'
   current states only (a cached network re-simulated, also split, with
   replaced heat utilities and approach contributions; stale states
   detected, also with ideal thermodynamics, and a stream that changes
   temperature by a micro-kelvin not taken for stale), and no side
   effects on the flowsheet, the agents' stream dumps or a later
   synthesis.
E. Plots: stable gids whose data equal the curves, and readable labels,
   markers and legends.

Reference A: H1 400 -> 300 K and C1 330 -> 440 K, both 1 kW/K, at
T_min_app = 10 K: 50 kW hot and 40 kW cold utility, shifted pinch 390 K.
"""
import inspect
import math
import time
import types
import warnings
import numpy as np
import pytest
import biosteam as bst
from numpy.testing import assert_allclose
from hensmith import (HeatExchangerNetwork, PinchTargets, Supertargets, supertarget,
                      network_report, plot_composite_curves, plot_grand_composite_curve,
                      plot_supertargets)
from hensmith._curves import _copy
from hensmith.hxn_synthesis import _problem_table, temperature_interval_pinch_analysis
from hensmith.targeting import (_exchanger_costs, _economics, _lmtd, _profile_area,
                                _duty_off_stream)
from test_hxn import (build_system, cp_units, KEMP, simulate_HXN, simulate_strictly,
                      _gid_artists)
from test_hxn_contributions import classic_cascade, hx_utilities, KeptHeater
import test_hxn_targets

K = 273.15
kW = 3600.  # kJ/hr
#: Reference A (temperatures in K, CP in kW/K).
REF_A = [('H1', 400., 300., 1.), ('C1', 330., 440., 1.)]
#: A balanced pair: no utility up to T_min_app = 10 K, 10 K apart.
PAIR = [('H1', 400., 300., 1.), ('C1', 290., 390., 1.)]
#: Reference A with C1 heated to 520 K: natural gas above high pressure steam.
FURNACE = [('C1', 330., 520., 1.), ('H1', 400., 300., 1.)]
#: Contributions of the KEMP reference with approach contributions [K].
KEMP_C = {'C1': 1., 'C3': 2., 'H2': 6., 'H4': 8.}
#: Film coefficients of the KEMP reference of the area target [kW/m2/K].
KEMP_H = {'C1': 1., 'H2': 2., 'C3': .5, 'H4': 4.}

def targets_of(units, T_min_app, **kwargs):
    """`PinchTargets` of the units' heat utilities, sorted by duty as the
    facility sorts them."""
    hus = sorted([u.heat_utilities[0] for u in units], key=lambda hu: hu.duty)
    return PinchTargets.from_heat_utilities(hus, T_min_app, **kwargs)

def targets(name, rows, T_min_app, **kwargs):
    """`targets_of` constant-CP streams given in K."""
    return targets_of(cp_units(name, rows), T_min_app, **kwargs)

def agent(ID):
    return bst.HeatUtility.get_agent(ID)

def fresh_price(q, T_in, T_out, agent):
    """``(cost, utility duty, utility outlet T)`` of a heat utility priced
    with its own empty stream dump in its own temporary flowsheet (`q` > 0
    heats the process): an independent copy of the isolated pricing."""
    dump = agent.utility_stream_dump
    agent.utility_stream_dump = []
    try:
        with bst.Flowsheet('test_targeting_price'):
            hu = bst.HeatUtility()
            hu(q, T_in, T_out, agent=agent)
            return hu.cost, abs(hu.duty), hu.outlet_utility_stream.T
    finally:
        agent.utility_stream_dump = dump

def min_vertical_gap(hot_T, hot_H, cold_T, cold_H):
    """Smallest T_hot(H) - T_cold(H) over the H range both composite curves
    span (from docs/_demo_src/_common.py). Curves are piecewise linear in H,
    so the minimum is at a vertex; at a vertical (equal-H) run the hot curve
    takes its lower T and the cold curve its higher T (conservative)."""
    hot_H, hot_T = np.asarray(hot_H), np.asarray(hot_T)
    cold_H, cold_T = np.asarray(cold_H), np.asarray(cold_T)
    _, i = np.unique(hot_H, return_index=True)               # first = lower T
    hH, hT = hot_H[i], hot_T[i]
    _, j = np.unique(cold_H[::-1], return_index=True)        # last = higher T
    j = cold_H.size - 1 - j
    cH, cT = cold_H[j], cold_T[j]
    lo, hi = max(hH[0], cH[0]), min(hH[-1], cH[-1])
    Hs = np.concatenate([hH, cH])
    Hs = Hs[(Hs >= lo) & (Hs <= hi)]
    return float(np.min(np.interp(Hs, hH, hT) - np.interp(Hs, cH, cT)))

def min_driving_force(hot_T, hot_H, cold_T, cold_H):
    """Smallest T_hot - T_cold over every stretch of positive heat between
    the breakpoints of two piecewise-linear curves (a vertical run carries
    no heat: each stretch is evaluated inside the segments it lies in; a
    sliver of rounding, where the two curves' vertical runs end at heats
    that differ only by rounding, would pair one curve's run with the
    other's, and is skipped, as `_bath` skips slivers)."""
    end = min(hot_H[-1], cold_H[-1])
    X = np.unique(np.concatenate([hot_H, cold_H]))
    X = X[(X >= 0) & (X <= end)]
    def T_at(T, H, i, x):
        return T[i] + (T[i + 1] - T[i]) * (x - H[i]) / (H[i + 1] - H[i])
    gaps = []
    for x, y in zip(X[:-1], X[1:]):
        if y - x <= 1e-9 * end: continue
        m = 0.5 * (x + y)
        i = np.searchsorted(hot_H, m, 'right') - 1
        j = np.searchsorted(cold_H, m, 'right') - 1
        for z in (x, y):
            gaps.append(T_at(hot_T, hot_H, i, z) - T_at(cold_T, cold_H, j, z))
    return min(gaps)

def points(T, H):
    """The polyline's points with repeated ones dropped."""
    keep = np.ones(T.size, dtype=bool)
    keep[1:] = (np.diff(T) != 0) | (np.diff(H) != 0)
    return np.column_stack([T[keep], H[keep]])

def by_ID(utilities):
    return {u.ID: u for u in utilities}

def member(T_a, T_b, Q, h=1.):
    """A member of `integrated_area`."""
    return (min(T_a, T_b), max(T_a, T_b), Q, h)

def utility_members(utilities, h=None):
    """The `integrated_area` members of the served utilities ``(hot,
    cold)``: latent at the agent's temperature (no `T_limit`), else linear
    between the utility's inlet and outlet temperatures."""
    h = h or {}
    hot, cold = [], []
    for u in utilities:
        if u.agent.T_limit is None: T_a = T_b = u.agent.T
        else: T_a, T_b = u.T_utility_in, u.T_utility_out
        (hot if u.heating else cold).append(member(T_a, T_b, u.duty, h.get(u.ID, 1.)))
    return hot, cold

def integrated_area(hot, cold, n=1_500_000):
    """
    Area [m2] by midpoint integration of ``sum_j (1/h_j) (dq_j/dH) / dT``
    over the heat of two composite curves, each built here from members
    ``(T_a, T_b, Q [kJ/hr], h)``: linear from T_a to T_b, or latent at T_a
    == T_b. At each H the curve's temperature is found by inverting the
    cumulative heat, and the heat is shared by the members present there in
    proportion to their heat capacity flow rates (on a latent flat, by the
    latent members at that temperature).
    """
    def side(members):
        knots = np.unique([T for m in members for T in m[:2]])
        def H_at(T, right):
            total = np.zeros(T.size)
            for T_a, T_b, Q, _ in members:
                if T_a == T_b: total += Q * ((T > T_a) | (right & (T == T_a)))
                else: total += Q * np.clip((T - T_a) / (T_b - T_a), 0., 1.)
            return total
        T = np.repeat(knots, 2)
        H = np.column_stack([H_at(knots, False), H_at(knots, True)]).ravel()
        return T, H
    hot_T, hot_H = side(hot)
    cold_T, cold_H = side(cold)
    end = min(hot_H[-1], cold_H[-1])
    dH = end / n
    H = (np.arange(n) + 0.5) * dH
    def weights(members, T):
        latent = [m for m in members if m[0] == m[1]]
        flat = np.zeros(T.size, dtype=bool)
        for T_a, _, _, _ in latent: flat |= T == T_a
        CP = np.zeros(T.size)
        w = np.zeros(T.size)
        Q_flat = np.zeros(T.size)
        w_flat = np.zeros(T.size)
        for T_a, T_b, Q, h in members:
            if T_a == T_b:
                at = T == T_a
                Q_flat += Q * at
                w_flat += Q * at / h
            else:
                present = (T > T_a) & (T < T_b)
                CP += Q / (T_b - T_a) * present
                w += Q / (T_b - T_a) * present / h
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(flat, w_flat / Q_flat, w / CP)
    Th = np.interp(H, hot_H, hot_T)
    Tc = np.interp(H, cold_H, cold_T)
    return float(np.sum((weights(hot, Th) + weights(cold, Tc)) / (Th - Tc)) * dH / kW)

def rows_members(rows, offset=0., h=None):
    """``(hot, cold)`` `integrated_area` members of constant-CP rows."""
    h = h or {}
    hot, cold = [], []
    for ID, T_in, T_out, CP in rows:
        m = member(T_in + offset, T_out + offset, CP * abs(T_in - T_out) * kW,
                   h.get(ID, 1.))
        (hot if T_in > T_out else cold).append(m)
    return hot, cold

@pytest.fixture(scope='module')
def kemp_hxn():
    """KEMP synthesized by the facility at 10 K."""
    units = cp_units('test_targeting_kemp_hxn', KEMP, K)
    sys, HXN = simulate_HXN(units, 10.)
    return units, HXN

@pytest.fixture(scope='module')
def kemp_hxn_replaced():
    """KEMP synthesized by the facility at 10 K, replacing the units' heat
    utilities."""
    units = cp_units('test_targeting_kemp_hxn_replaced', KEMP, K)
    sys, HXN = simulate_HXN(units, 10., replace_unit_heat_utilities=True)
    return units, HXN

@pytest.fixture(scope='module')
def quickstart_hxn():
    """The documentation's quickstart system simulated with its facility at
    5 K (two auxiliary exchangers of the column D0, a boiling and a
    condensing stream): ``(sys, HXN)``."""
    sys, HXN, _ = build_system()
    sys.simulate()
    return sys, HXN

@pytest.fixture(scope='module')
def quickstart(quickstart_hxn):
    """The targets of the documentation's quickstart system at 5 K."""
    hus = sorted(quickstart_hxn[1].original_heat_utils, key=lambda hu: hu.duty)
    return PinchTargets.from_heat_utilities(hus, 5.)

def liquids(name, **kwargs):
    """The liquids of the second example of `HeatExchangerNetwork` (and of
    `network_report`) simulated with a facility at 10 K with the options
    `kwargs`: ``(sys, HXN, units)``."""
    bst.main_flowsheet.set_flowsheet(name)
    bst.settings.set_thermo(['Water', 'Ethanol'], cache=True)
    def process_stream(ID, T_in, T_out, P, **kmol_hr):
        inlet = bst.Stream(ID + '_in', T=T_in, P=P, phase='l',
                           units='kmol/hr', **kmol_hr)
        return bst.HXutility(ID, ins=inlet, T=T_out, rigorous=False)
    units = [process_stream('H1', 400., 320., 5e5, Water=60.),
             process_stream('H2', 390., 330., 5e5, Ethanol=30.),
             process_stream('C1', 310., 410., 5e5, Water=150.),
             process_stream('H3', 360., 300., 101325., Water=200.)]
    sys, HXN = simulate_HXN(units, 10., **kwargs)
    return sys, HXN, units

# %% Composites and grand composite curve

def test_composites_closed_form_kemp():
    t = targets_of(cp_units('test_targeting_kemp', KEMP, K), 10.)
    hot_T, hot_H, cold_T, cold_H = t.composite_curves()
    hot = [(30, 0), (60, 45), (90, 180), (145, 427.5), (150, 450), (170, 510)]
    cold = [(20, 60), (50, 120), (80, 180), (135, 510), (140, 530)]
    to_K = lambda knots: np.array([(T + K, H * kW) for T, H in knots])
    assert_allclose(points(hot_T, hot_H), to_K(hot), rtol=1e-12)
    assert_allclose(points(cold_T, cold_H), to_K(cold), rtol=1e-12)
    shifted = t.composite_curves(shifted=True)
    assert_allclose(points(*shifted[:2]), to_K(hot) - [10., 0.], rtol=1e-12)
    assert_allclose(points(*shifted[2:]), to_K(cold), rtol=1e-12)
    T, H = t.grand_composite_curve()
    assert T[0] == t.table.Ts[0] and H[0] == pytest.approx(20 * kW, rel=1e-12)
    assert H.min() == pytest.approx(0., abs=1e-9 * kW)
    assert T[np.argmin(H)] == t.pinch_T == 80. + K

@pytest.mark.parametrize('name', ['linnhoff', 'two_stream', 'condenser_at_pinch',
                                  'binary_glide'])
def test_composites_consistent_with_table(name):
    units, T_min_app = test_hxn_targets.CASES[name]()
    t = targets_of(units, T_min_app)
    hus = sorted([u.heat_utilities[0] for u in units], key=lambda hu: hu.duty)
    # bit for bit the synthesis's own pinch analysis
    analysis = temperature_interval_pinch_analysis(hus, T_min_app)
    assert t.Q_hot.hex() == analysis[1].hex()
    assert t.Q_cold.hex() == analysis[2].hex()
    # and the problem table of the same streams given directly
    direct = PinchTargets(t.streams_inlet, t.streams_quenched, t.is_hot, T_min_app)
    assert direct.table.residual.tobytes() == t.table.residual.tobytes()
    assert direct.labels == [s.ID for s in t.streams_inlet]
    assert direct.units is direct.heat_utilities is None
    assert t.units == [hu.unit for hu in hus if hu.duty > 0] + [
        hu.unit for hu in hus if hu.duty < 0]
    hot_T, hot_H, cold_T, cold_H = t.composite_curves()
    assert_allclose(cold_H[-1] - hot_H[-1], t.Q_hot, rtol=1e-9)
    assert_allclose(cold_H[0], t.Q_cold, rtol=1e-9)
    assert min_vertical_gap(hot_T, hot_H, cold_T, cold_H) >= T_min_app - 1e-6
    if t.Q_hot > 0:
        shifted_gap = min_vertical_gap(*t.composite_curves(shifted=True))
        assert abs(shifted_gap) <= 1e-6
    T, H = t.grand_composite_curve()
    assert np.all(np.diff(T) <= 0)
    assert abs(H.min()) <= t._tol
    assert_allclose([H[0], H[-1]], [t.Q_hot, t.Q_cold], rtol=1e-12, atol=t._tol)
    # the utility targets add up to the MER targets, the balanced grand
    # composite curve is non-negative and zero at the pinch, the balanced
    # composite curves end at the same heat, and the area is finite
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        utilities = t.utility_targets()
        area = t.area_target(utilities)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert_allclose([sum(u.duty for u in utilities if u.heating),
                     sum(u.duty for u in utilities if not u.heating)],
                    [t.Q_hot, t.Q_cold], rtol=1e-9, atol=t._tol)
    T, B = t.balanced_grand_composite_curve(utilities)
    assert B.min() >= -t._tol and B[T == t.pinch_T].min() <= t._tol
    hot_T, hot_H, cold_T, cold_H = t.balanced_composite_curves(utilities)
    assert_allclose(hot_H[-1], cold_H[-1], rtol=1e-9)
    assert 0. < area < math.inf

def test_contributions():
    assert 'approach_contributions' in inspect.signature(_problem_table).parameters
    units = cp_units('test_targeting_contributions', KEMP, K)
    t = targets_of(units, 10.)
    N = len(units)
    # all unspecified: the default, bit for bit
    none = PinchTargets(t.streams_inlet, t.streams_quenched, t.is_hot, 10.,
                        [None] * N, curves=t.curves)
    assert none.approach_contributions is None
    assert none.table.residual.tobytes() == t.table.residual.tobytes()
    assert none.Q_hot.hex() == t.Q_hot.hex()
    # ... at any T_min_app (only a given value needs T_min_app > 0), with
    # the length checked all the same
    t0 = targets_of(units, 0.)
    none0 = PinchTargets(t.streams_inlet, t.streams_quenched, t.is_hot, 0.,
                         [float('nan')] * N, curves=t.curves)
    assert none0.approach_contributions is None
    assert none0.Q_hot.hex() == t0.Q_hot.hex()
    with pytest.raises(ValueError, match=f'{N + 1} approach contributions '
                                         f'given for {N} streams'):
        PinchTargets(t.streams_inlet, t.streams_quenched, t.is_hot, 10.,
                     [None] * (N + 1), curves=t.curves)
    assert targets_of(units, 10., approach_contributions={}).approach_contributions is None
    # KEMP with contributions against the classic cascade (hot T - c, cold T + c)
    tc = targets_of(units, 10., approach_contributions=KEMP_C)
    labels = tc.labels
    assert labels == ['C1', 'C3', 'H2', 'H4']
    rows = {ID: (T_in + K, T_out + K, CP) for ID, T_in, T_out, CP in KEMP}
    streams = [dict(T_in=rows[ID][0], T_out=rows[ID][1], CP=rows[ID][2],
                    kind='hot' if rows[ID][0] > rows[ID][1] else 'cold')
               for ID in labels]
    c = [KEMP_C[ID] for ID in labels]
    Qh, Qc, zeros = classic_cascade(streams, c)
    assert_allclose([tc.Q_hot / kW, tc.Q_cold / kW], [Qh, Qc], rtol=1e-9)
    assert_allclose([Qh, Qc], [12., 52.], rtol=1e-12)
    assert tc.approach_contributions == tuple(c)
    assert abs(min_vertical_gap(*tc.composite_curves(shifted=True))) <= 1e-6
    real_gap = min_vertical_gap(*tc.composite_curves())
    assert real_gap >= min(c[2:]) + min(c[:2]) - 1e-9
    assert real_gap == pytest.approx(8.222222, abs=1e-6)
    # the levels of section 3.4, recomputed from shifts computed here
    hot = np.array([s['kind'] == 'hot' for s in streams])
    shift = np.where(hot, 5. + np.array(c), 5. - np.array(c))
    assert_allclose(tc.shift, shift, rtol=0, atol=0)
    pinch = zeros[0] - 5.
    assert tc.pinch_T == pytest.approx(pinch, abs=1e-9)
    top = np.array([max(s['T_in'], s['T_out']) for s in streams]) - shift
    bottom = np.array([min(s['T_in'], s['T_out']) for s in streams]) - shift
    dT = bst.HeatUtility.dT
    LP, CW = agent('low_pressure_steam'), agent('cooling_water')
    # a stream reaching beyond its limit caps the level at the limit, one
    # wholly beyond it at its own end (constant-CP streams: no point loads),
    # all within the served streams' limits
    R = LP.T - LP.dT - dT
    above = [j for j in range(N) if not hot[j] and top[j] > pinch]
    L_LP = min([max(R - shift[j] for j in above)]
               + [max(R - shift[j], bottom[j]) for j in above if top[j] > R - shift[j]])
    R = CW.T + CW.dT + dT
    below = [j for j in range(N) if hot[j] and bottom[j] < pinch]
    L_CW = max([min(R - shift[j] for j in below)]
               + [min(R - shift[j], top[j]) for j in below if bottom[j] < R - shift[j]])
    utilities = by_ID(tc.utility_targets())
    assert set(utilities) == {'low_pressure_steam', 'cooling_water'}
    assert utilities['low_pressure_steam'].level == L_LP
    assert utilities['cooling_water'].level == L_CW
    assert_allclose([L_LP, L_CW], [403.189, 299.372], rtol=1e-12)
    # every form of synthesize_network: a mapping keyed by unit ID, a
    # sequence aligned with the heat utilities as given (a zero-duty one
    # included and dropped) and a callable; the per-stream sequence of
    # __init__ (stream order)
    zero = cp_units('test_targeting_contributions_zero', [('Z', 350., 350., 1.)])
    assert zero[0].heat_utilities[0].duty == 0.
    given = sorted(units, key=lambda u: u.heat_utilities[0].duty)
    given.insert(2, zero[0])
    hus = [u.heat_utilities[0] for u in given]
    forms = [KEMP_C, [KEMP_C.get(u.ID, 5.) for u in given],
             lambda hu: KEMP_C.get(hu.unit.ID)]
    for form in forms:
        other = PinchTargets.from_heat_utilities(hus, 10., form)
        assert other.labels == labels
        assert other.approach_contributions == tc.approach_contributions
        assert other.Q_hot.hex() == tc.Q_hot.hex()
    direct = PinchTargets(tc.streams_inlet, tc.streams_quenched, tc.is_hot, 10.,
                          c, curves=tc.curves)
    assert direct.Q_hot.hex() == tc.Q_hot.hex()
    with pytest.raises(ValueError, match='5 approach contributions given for 4'):
        PinchTargets.from_heat_utilities(hus[:4], 10., forms[1])
    with pytest.raises(TypeError, match='a heat utility cannot be'):
        PinchTargets.from_heat_utilities(hus, 10., {hus[0]: 1.})
    with pytest.raises(TypeError, match='approach_contributions must be a sequence'):
        PinchTargets(tc.streams_inlet, tc.streams_quenched, tc.is_hot, 10.,
                     KEMP_C, curves=tc.curves)
    with pytest.raises(ValueError, match='approach contribution of stream 1'):
        PinchTargets(tc.streams_inlet, tc.streams_quenched, tc.is_hot, 10.,
                     [1., 0., None, None], curves=tc.curves)
    # at: unspecified streams follow T_min_app, specified ones stay or scale
    with pytest.raises(ValueError, match='T_min_app must be finite and > 0'):
        tc.at(0.)
    with pytest.raises(ValueError, match='T_min_app must be finite and > 0'):
        tc.at(0., scale_contributions=True)
    partial = targets_of(units, 10., approach_contributions={'C1': 2.})
    at20 = partial.at(20.)
    assert at20.approach_contributions == (2., None, None, None)
    assert_allclose(at20.shift, [8., 0., 20., 20.], rtol=0, atol=0)
    assert partial.at(20., scale_contributions=True).approach_contributions == (
        4., None, None, None)
    assert at20.curves is partial.curves and at20.units is partial.units
    assert at20.labels == partial.labels
    assert t.at(0.).Q_hot < t.Q_hot
    assert t.at(10.).Q_hot.hex() == t.Q_hot.hex()

# %% Utilities

def test_two_steam_two_coolant_allocation():
    t = targets('test_targeting_ref_A', REF_A, 10.)
    assert (t.Q_hot / kW, t.Q_cold / kW, t.pinch_T, t.cut) == (
        pytest.approx(50.), pytest.approx(40.), 390., 'below')
    dT = bst.HeatUtility.dT
    LP, MP = agent('low_pressure_steam'), agent('medium_pressure_steam')
    CW, ChW = agent('cooling_water'), agent('chilled_water')
    q_LP = LP.T - LP.dT - dT - 390.
    q_CW = 330. - (CW.T + CW.dT + dT - 10.)
    utilities = t.utility_targets()
    assert [u.ID for u in utilities] == [
        'low_pressure_steam', 'medium_pressure_steam', 'cooling_water', 'chilled_water']
    assert [u.heating for u in utilities] == [True, True, False, False]
    assert_allclose([u.duty / kW for u in utilities],
                    [q_LP, 50. - q_LP, q_CW, 40. - q_CW], rtol=1e-9)
    served = [(390., 407.189), (407.189, 440.), (340., 312.372), (312.372, 300.)]
    assert_allclose([(u.T_in, u.T_out) for u in utilities], served, rtol=1e-12)
    for u in utilities:
        cost, utility_duty, T_out = fresh_price(
            u.duty if u.heating else -u.duty, u.T_in, u.T_out, u.agent)
        assert u.cost == pytest.approx(cost, rel=1e-12)
        assert u.utility_duty == pytest.approx(utility_duty, rel=1e-12)
        assert u.utility_duty == pytest.approx(
            u.duty / u.agent.heat_transfer_efficiency, rel=1e-12)
        assert u.T_utility_out == T_out
        assert u.flow > 0.
    assert by_ID(utilities)['cooling_water'].T_utility_out == CW.T_limit
    assert by_ID(utilities)['medium_pressure_steam'].level > t.table.Ts[0]

def test_list_order_rule():
    t = targets('test_targeting_list_order', REF_A, 10.)
    LP, MP = agent('low_pressure_steam'), agent('medium_pressure_steam')
    CW, ChW = agent('cooling_water'), agent('chilled_water')
    utilities = t.utility_targets([MP, LP], [ChW, CW])
    assert [(u.ID, round(u.duty / kW, 9)) for u in utilities] == [
        ('medium_pressure_steam', 50.), ('chilled_water', 40.)]
    assert [(u.T_in, u.T_out) for u in utilities] == [(390., 440.), (340., 300.)]

def test_dT_follows_biosteam(monkeypatch):
    t = targets('test_targeting_dT', REF_A, 10.)
    before = by_ID(t.utility_targets())
    monkeypatch.setattr(bst.HeatUtility, 'dT', 10.)
    after = by_ID(t.utility_targets())
    LP, CW = 'low_pressure_steam', 'cooling_water'
    assert after[LP].duty == pytest.approx(before[LP].duty - 5 * kW, rel=1e-9)
    assert after[CW].duty == pytest.approx(before[CW].duty - 5 * kW, rel=1e-9)
    assert after[CW].T_out == pytest.approx(before[CW].T_out + 5., rel=1e-12)
    for u in after.values():
        cost, _, T_out = fresh_price(u.duty if u.heating else -u.duty,
                                     u.T_in, u.T_out, u.agent)
        assert u.cost == pytest.approx(cost, rel=1e-12)
        assert u.T_utility_out == T_out

def test_unserved_warns():
    t = targets('test_targeting_unserved', REF_A, 10.)
    LP, CW = agent('low_pressure_steam'), agent('cooling_water')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        utilities = t.utility_targets([LP], [CW])
    messages = [str(w.message) for w in caught if w.category is RuntimeWarning]
    assert len(messages) == 2
    assert 'heating agent' in messages[0] and 'kJ/hr' in messages[0]
    assert 'cooling agent' in messages[1]
    unserved = [u for u in utilities if u.ID is None]
    assert [(u.heating, u.level) for u in unserved] == [(True, math.inf),
                                                        (False, -math.inf)]
    assert_allclose([u.duty / kW for u in unserved], [32.811, 12.372], rtol=1e-9)
    for u in unserved:
        assert u.agent is None
        assert all(math.isnan(x) for x in (u.cost, u.flow, u.utility_duty,
                                           u.T_utility_in, u.T_utility_out))
    # the unserved heat is missing from the balanced composites: the
    # unserved cooling, the coldest of the cold side, is a gap at the start
    # of the cold one (which keeps the curves aligned, dT apart at cooling
    # water), the unserved heating one at the end of the hot one
    curves = t.balanced_composite_curves(utilities)
    hot_T, hot_H, cold_T, cold_H = curves
    assert hot_H[0] == 0. and cold_H[0] == pytest.approx(12.372 * kW, rel=1e-9)
    assert_allclose(cold_H[-1] - hot_H[-1], 32.811 * kW, rtol=1e-9)
    assert min_vertical_gap(*curves) == pytest.approx(bst.HeatUtility.dT, abs=1e-6)
    # so the area, the capital cost and the total annualized cost are nan
    assert math.isnan(t.area_target(utilities))
    assert math.isnan(t.capital_cost_target(utilities)['installed_cost'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        summary = t.summary(heating_agents=[LP], cooling_agents=[CW])
    for key in ('utility_cost', 'area', 'installed_cost', 'TAC'):
        assert math.isnan(summary[key]), key
    assert summary['N_units'] == t.units_target(utilities)['total']

def test_kemp_single_LP(kemp_hxn):
    units, HXN = kemp_hxn
    t = targets_of(units, 10.)
    utilities = t.utility_targets()
    assert [(u.ID, round(u.duty / kW, 9)) for u in utilities] == [
        ('low_pressure_steam', 20.), ('cooling_water', 60.)]
    # the network serves C1 with medium pressure steam (its outlet, 135 degC,
    # is above low pressure steam's limit) and H4 with chilled water
    agents = {}
    for hx in HXN.new_HX_utils:
        for hu in hx.heat_utilities:
            if hu.agent: agents[hu.unit.ID] = hu.agent.ID
    index = {hx.ID: i for i, hx in enumerate(HXN.original_heat_exchangers)}
    assert agents == {f'Util_{index["C1"]}_hs': 'medium_pressure_steam',
                      f'Util_{index["H4"]}_cs': 'chilled_water'}
    network_cost = sum(hu.cost for hx in HXN.new_HX_utils for hu in hx.heat_utilities)
    assert network_cost > sum(u.cost for u in utilities)

def test_served_interval_and_balanced():
    t = targets('test_targeting_balanced', REF_A, 10.)
    utilities = t.utility_targets()
    hot_T, hot_H, cold_T, cold_H = t.balanced_composite_curves(utilities)
    hot = [(300, 0), (340, 40), (400, 100), (412.189, 100), (412.189, 117.189),
           (454.77, 117.189), (454.77, 150)]
    cold = [(280.372, 0), (300.372, 12.372), (305.372, 12.372), (324.817, 40),
            (330, 40), (390, 100), (440, 150)]
    assert_allclose(points(hot_T, hot_H / kW), hot, rtol=1e-9)
    assert_allclose(points(cold_T, cold_H / kW), cold, rtol=1e-9)
    assert_allclose([hot_H[-1], cold_H[-1]], 150 * kW, rtol=1e-9)
    T, B = t.balanced_grand_composite_curve(utilities)
    assert np.all(np.diff(T) <= 0) and B.min() >= -1e-9
    for level in (390., 407.189):
        assert B[T == level].min() == pytest.approx(0., abs=1e-9)
    assert B[0] == pytest.approx(by_ID(utilities)['medium_pressure_steam'].duty, rel=1e-12)
    assert B[-1] == pytest.approx(by_ID(utilities)['chilled_water'].duty, rel=1e-12)
    # cooling water serves the stretch it reaches, priced as biosteam prices
    # that stream (outlet 5 K below the process inlet), and the balanced
    # composites keep a positive driving force
    rows = [('H2', 400., 350., 1.), ('C2', 340., 390., 1.), ('H1', 322., 315., 1.)]
    t = targets('test_targeting_served', rows, 10.)
    CW = by_ID(t.utility_targets())['cooling_water']
    assert (CW.T_in, CW.T_out) == (322., 315.)
    assert CW.T_utility_out == pytest.approx(317., abs=1e-9)
    for T_min_app in (1., 5., 10.):
        tt = t.at(T_min_app)
        curves = tt.balanced_composite_curves()
        assert_allclose(curves[1][-1], curves[3][-1], rtol=1e-9)
        assert min_driving_force(*curves) > 0.
        assert 0. < tt.area_target() < math.inf

def test_pricing_is_isolated():
    # a fuel case: C1 330 -> 520 K needs natural gas above high pressure steam
    t = targets('test_targeting_isolated', [('C1', 330., 520., 1.),
                                            ('H1', 400., 300., 1.)], 10.)
    agents = bst.HeatUtility.heating_agents + bst.HeatUtility.cooling_agents
    dumps = [(a.utility_stream_dump, list(a.utility_stream_dump)) for a in agents]
    registered = lambda: {ID: id(s) for ID, s in bst.main_flowsheet.stream.data.items()}
    registry = registered()
    gas = agent('natural_gas')
    before = fresh_price(10 * kW, 450., 500., gas)[0]
    first = t.utility_targets()
    second = t.utility_targets()
    assert [u.cost for u in first] == [u.cost for u in second]
    assert [u.ID for u in first] == ['low_pressure_steam', 'medium_pressure_steam',
                                    'high_pressure_steam', 'natural_gas',
                                    'cooling_water', 'chilled_water']
    assert_allclose([u.duty / kW for u in first[:4]], [17.189, 42.581, 54.221, 16.009],
                    atol=1e-9)
    fuel = first[3]
    # as biosteam prices it (its flue temperature is biosteam's furnace
    # model's: the stack's, after it preheats the furnace's air and fuel)
    cost, _, T_flue = fresh_price(fuel.duty, fuel.T_in, fuel.T_out, gas)
    assert fuel.T_in == pytest.approx(503.991, abs=1e-9)
    assert fuel.T_utility_out == pytest.approx(T_flue, rel=1e-12)
    assert fuel.cost == pytest.approx(cost, rel=1e-12)
    assert registered() == registry
    assert '_hensmith_targets' not in bst.Flowsheet.flowsheet.__dict__
    for a, (dump, items) in zip(agents, dumps):
        assert a.utility_stream_dump is dump and a.utility_stream_dump == items
    assert fresh_price(10 * kW, 450., 500., gas)[0] == before
    # a flowsheet of the temporary one's ID that is already registered is
    # registered again on exit, and gets none of the pricing's streams
    flowsheets = bst.Flowsheet.flowsheet.__dict__
    mine = bst.Flowsheet('_hensmith_targets')
    try:
        assert [u.cost for u in t.utility_targets()] == [u.cost for u in first]
        assert flowsheets['_hensmith_targets'] is mine and not mine.stream.data
        assert registered() == registry
    finally:
        flowsheets.pop('_hensmith_targets', None)

def vacuum_condenser(name, T_sat):
    """A vacuum condenser and a liquid cooler of water: 40 kmol/hr of vapour
    condensed at `T_sat` [K] (from 0.5 K above it) and 20 kmol/hr of liquid
    cooled from 345 K to `T_sat`."""
    test_hxn_targets.setup(name, ['Water'])
    P = bst.settings.chemicals.Water.Psat(T_sat)
    vapour = bst.Stream(name + '_vapour', Water=40., T=T_sat + .5, P=P, phase='g')
    condenser = bst.HXutility(name + '_condenser', ins=vapour, V=0., rigorous=True)
    liquid = bst.Stream(name + '_liquid', Water=20., T=345., P=3e5)
    cooler = bst.HXutility(name + '_cooler', ins=liquid, T=T_sat, rigorous=False)
    condenser.simulate()
    cooler.simulate()
    return [condenser, cooler]

@pytest.mark.parametrize('T_sat', [316., 330.])
def test_sensible_line_condenser(T_sat):
    # cooling water serves a condenser at the cold end of its stretch:
    # priced from the warm end alone (biosteam's rule) it would leave at its
    # limit, 324.817 K, passing the condensing temperature with most of its
    # duty taken (the balanced composites would cross)
    t = targets_of(vacuum_condenser(f'test_targeting_vacuum_{T_sat:.0f}', T_sat), 10.)
    dT, CW = bst.HeatUtility.dT, agent('cooling_water')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        utilities = t.utility_targets()
        area = t.area_target(utilities)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    (u,) = utilities
    assert u.ID == 'cooling_water' and u.duty == pytest.approx(t.Q_cold, rel=1e-12)
    # the highest outlet of a line that has taken H when it passes the knot
    # (T, H) of the hot composite at T - dT or below: the series minimum flow
    hot_T, hot_H, _, _ = t.composite_curves()
    knot = hot_H > 0.
    bound = CW.T + np.min((hot_T[knot] - dT - CW.T) * hot_H[-1] / hot_H[knot])
    T_out = min(CW.T_limit, bound)
    assert u.T_utility_out == pytest.approx(T_out, rel=1e-9)
    priced = fresh_price(-u.duty, min(u.T_in, bound + dT), u.T_out, CW)[0]
    assert u.cost == pytest.approx(priced, rel=1e-9)
    warm_end = fresh_price(-u.duty, u.T_in, u.T_out, CW)[0]
    if T_sat == 316.:
        assert T_out < T_sat - dT + 1. and u.cost > 3 * warm_end
    else:
        assert u.T_utility_out == CW.T_limit and u.cost == warm_end
    # the line keeps dT below the hot composite, so the area is finite, at
    # any T_min_app
    curves = t.balanced_composite_curves(utilities)
    assert min_vertical_gap(*curves) >= dT - 1e-6
    assert 0. < area < math.inf
    for T_min_app in (2., 20.):
        assert 0. < t.at(T_min_app).area_target() < math.inf

def test_sensible_line_point_load_alone():
    # a pure condenser, a point load alone at the cold end of cooling water's
    # stretch, is present there: the line keeps dT below its condensing
    # temperature (taken for absent, cooling water would leave at its limit
    # and the balanced composites would cross by 4.5 K)
    test_hxn_targets.setup('test_targeting_line_point_load', ['Water'])
    P = bst.settings.chemicals.Water.Psat(318.)
    vapour = bst.Stream(None, Water=40., T=318., P=P, phase='g')
    vapour.vle(V=1., P=P)
    liquid = vapour.copy()
    liquid.vle(V=0., P=P)
    hot_in = bst.Stream(None, Water=200., T=345., P=3e5)
    hot_out = hot_in.copy()
    hot_out.T = 330.
    t = PinchTargets([vapour, hot_in], [liquid, hot_out], [True, True], 10.,
                     labels=['COND', 'H'])
    Ts = t.grid['Ts']
    assert t.grid['k_lo'][0] == t.grid['k_hi'][0] == Ts.size - 1
    T_c = Ts[-1] + t.shift[0]
    dT, CW = bst.HeatUtility.dT, agent('cooling_water')
    assert Ts[-1] > CW.T + CW.dT + dT - t.shift[0] # the stretch ends at the grid's end
    (u,) = t.utility_targets()
    assert u.ID == CW.ID and u.duty == pytest.approx(t.Q_cold, rel=1e-12)
    assert (u.T_in, u.T_out) == (pytest.approx(345., abs=1e-9), T_c)
    # the line has taken the condensation's heat when it reaches T_c - dT
    T_out = CW.T + (T_c - dT - CW.T) * u.duty / (vapour.H - liquid.H)
    assert u.T_utility_out == pytest.approx(T_out, rel=1e-12)
    assert T_out < CW.T_limit - 10.
    assert u.cost == pytest.approx(fresh_price(-u.duty, T_out + dT, u.T_out, CW)[0],
                                   rel=1e-9)
    curves = t.balanced_composite_curves([u])
    assert min_vertical_gap(*curves) == pytest.approx(dT, abs=1e-6)
    assert min_driving_force(*curves) >= dT - 1e-6

def test_sensible_line_constant_cp():
    dT = bst.HeatUtility.dT
    # cooling water: 40 of its 64 kW are below 316 K
    t = targets('test_targeting_line_water', [('H1', 340., 312.372, 1.),
                                              ('H2', 316., 312.372, 10.)], 10.)
    CW = agent('cooling_water')
    (u,) = t.utility_targets()
    q = 340. - 312.372 + 10. * (316. - 312.372)
    assert u.duty / kW == pytest.approx(q, rel=1e-9)
    T_out = CW.T + (316. - dT - CW.T) * q / (q - (340. - 316.))
    assert u.T_utility_out == pytest.approx(T_out, rel=1e-9) and T_out < 315.
    assert u.cost == pytest.approx(fresh_price(-u.duty, T_out + dT, u.T_out, CW)[0],
                                   rel=1e-9)
    curves = t.balanced_composite_curves([u])
    assert min_vertical_gap(*curves) == pytest.approx(dT, abs=1e-6)
    assert 0. < t.area_target([u]) < math.inf
    # a sensible heating agent against a concave cold composite: 110 of the
    # 180 kW of a hot oil (480 -> 420 K at most) are above 460 K
    t = targets('test_targeting_line_oil', [('C1', 390., 470., 1.),
                                            ('C2', 460., 470., 10.)], 10.)
    oil = bst.UtilityAgent('test_targeting_hot_oil', Water=1, T=480., P=5e6,
                           phase='l', thermo=bst.HeatUtility.thermo_water,
                           T_limit=420., heat_transfer_price=1e-6)
    (u,) = t.utility_targets([oil], [])
    assert (u.ID, u.T_in, u.T_out) == ('test_targeting_hot_oil', 390., 470.)
    T_out = oil.T - (oil.T - dT - 460.) * 180. / 110.
    assert u.T_utility_out == pytest.approx(T_out, rel=1e-9) and T_out > 455.
    cost, utility_duty, priced = fresh_price(u.duty, T_out - dT, u.T_out, oil)
    assert (u.cost, u.utility_duty) == (pytest.approx(cost, rel=1e-12),
                                        pytest.approx(utility_duty, rel=1e-12))
    assert priced == pytest.approx(T_out, rel=1e-12)
    curves = t.balanced_composite_curves([u])
    assert min_vertical_gap(*curves) == pytest.approx(dT, abs=1e-6)
    assert 0. < t.area_target([u]) < math.inf

def sensible_line_sweep(t, agents, T_min_apps):
    """``{T_min_app: utility targets}`` over a sweep of `t`, asserting that
    the balanced composite curves keep min(T_min_app, dT) apart (no warning,
    a finite area that falls with T_min_app)."""
    dT, sweep, areas = bst.HeatUtility.dT, {}, []
    for T_min_app in T_min_apps:
        at = t.at(T_min_app)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            utilities = at.utility_targets(*agents)
            areas.append(at.area_target(utilities))
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        curves = at.balanced_composite_curves(utilities)
        assert min_driving_force(*curves) >= min(T_min_app, dT) - 1e-9
        sweep[T_min_app] = utilities
    assert np.all(np.isfinite(areas)) and np.all(np.diff(areas) < 0.)
    return sweep

def test_sensible_line_process_in_stretch():
    # a process stream of the other kind inside a sensible agent's stretch:
    # the line must keep dT from the process where the agent has taken little
    # of its duty, not only at the stretch's warm end (cooling) or cold end
    # (heating), which crossed the curves (area inf at any T_min_app)
    dT, T_min_apps = bst.HeatUtility.dT, (1., 2., 3., 5., 8., 10.)
    # chilled water serves H1 from 312.372 K (the utility pinch of cooling
    # water) to 287.372 K, but C1, from 297 K, takes most of H1's heat above
    # 297 K + T_min_app: the bound is there
    t = targets('test_targeting_line_cold_in', [('H1', 518.9, 272.3, 4.99),
                                                ('C1', 297., 450.3, 4.85)], 10.)
    CHW = agent('chilled_water')
    for T_min_app, utilities in sensible_line_sweep(t, (), T_min_apps).items():
        assert [u.ID for u in utilities] == ['cooling_water', 'chilled_water',
                                             'chilled_brine']
        u = utilities[1]
        T_C1 = 297. + T_min_app # H1 where C1 starts
        below = 4.99 * kW * (T_C1 - u.T_out) # H1's heat below it
        T_out = min(CHW.T_limit, CHW.T + (T_C1 - dT - CHW.T) * u.duty / below)
        assert u.T_utility_out == pytest.approx(T_out, rel=1e-12)
        priced = fresh_price(-u.duty, min(u.T_in, T_out + dT), u.T_out, CHW)[0]
        assert u.cost == pytest.approx(priced, rel=1e-12)
        if T_min_app <= 5.: assert T_out < CHW.T_limit - 2.
    # its mirror: a hot oil (500 K, down to 300 K at most) serves C1 from 290
    # K, but H1, up to 450 K, gives most of C1's heat below 450 K - T_min_app
    t = targets('test_targeting_line_hot_in', [('C1', 290., 470., 5.),
                                               ('H1', 450., 320., 4.85)], 10.)
    oil = bst.UtilityAgent('test_targeting_hot_oil_in', Water=1, T=500., P=5e6,
                           phase='l', thermo=bst.HeatUtility.thermo_water,
                           T_limit=300., heat_transfer_price=1e-6)
    q = (5. * 180. - 4.85 * 130.) * kW
    for T_min_app, utilities in sensible_line_sweep(t, ([oil], []), T_min_apps).items():
        (u,) = utilities
        assert (u.T_in, u.T_out) == (pytest.approx(290., abs=1e-9),
                                     pytest.approx(470., abs=1e-9))
        assert u.duty == pytest.approx(q, rel=1e-12)
        T_H1 = 450. - T_min_app # C1 where H1 starts
        above = 5. * kW * (470. - T_H1) # C1's heat above it
        T_out = oil.T - (oil.T - dT - T_H1) * q / above
        assert u.T_utility_out == pytest.approx(T_out, rel=1e-12)
        assert u.cost == pytest.approx(fresh_price(u.duty, T_out - dT, u.T_out, oil)[0],
                                       rel=1e-12)

def line_gaps(t, rows, u):
    """
    ``{ID: smallest gap [K]}`` between the line of the sensible utility `u`
    (linear in its heat, from `T_utility_in` at its level to `T_utility_out`)
    and each constant-CP stream of `rows` (as in `targets`), each at its own
    shift, every stream on the level's served side being served by `u`: an
    independent cascade over the shifted stretch below `u.level` (above it,
    for cooling), positive where the line is hotter than a cold stream
    (colder than a hot one).
    """
    shift = dict(zip(t.labels, t.shift))
    ends = {}
    for ID, T_a, T_b, CP in rows:
        lo, hi = min(T_a, T_b) - shift[ID], max(T_a, T_b) - shift[ID]
        if u.heating: hi = min(hi, u.level)
        else: lo = max(lo, u.level)
        if lo < hi: ends[ID] = (lo, hi, CP * kW)
    knots = np.ravel([(lo, hi) for lo, hi, _ in ends.values()])
    P = np.unique(np.concatenate([knots, np.linspace(knots.min(), knots.max(), 2001)]))
    def given(p): # the heat `u` has exchanged beyond the shifted positions p
        if u.heating:
            return sum(CP * np.clip(hi - np.maximum(lo, p), 0., None)
                       for lo, hi, CP in ends.values())
        return sum(CP * np.clip(np.minimum(hi, p) - lo, 0., None)
                   for lo, hi, CP in ends.values())
    assert u.duty == pytest.approx(given(-math.inf if u.heating else math.inf),
                                   rel=1e-12)
    gaps = {}
    for ID, (lo, hi, _) in ends.items():
        p = P[(lo <= P) & (P <= hi)]
        T_line = u.T_utility_in + (u.T_utility_out - u.T_utility_in) * given(p) / u.duty
        gap = T_line - (p + shift[ID])
        gaps[ID] = float(np.min(gap if u.heating else -gap))
    return gaps

def test_sensible_line_streams_of_other_shifts():
    # with approach contributions the streams at a position of a sensible
    # agent's stretch are at different real temperatures: its line must keep
    # dT from the hottest cold stream there (the coldest hot one, for
    # cooling). A hot oil (480 K, dT 0) serves C1 (390 -> 470 K, shift 4 K)
    # and C2 (400 -> 475 of 478 K, shift -4 K): where C1 ends (shifted 466
    # K) it has given only C2's 13 kW above it, and C1 is 8 K hotter than C2
    # there. Bounded by C2 there, it would leave at 395.1 K and pass 3 K
    # below C1 at shifted 404 K.
    dT, water = bst.HeatUtility.dT, bst.HeatUtility.thermo_water
    rows = [('C1', 390., 470., 1.), ('C2', 400., 478., 1.)]
    t = targets('test_targeting_line_shifts_heat', rows, 10.,
                approach_contributions={'C1': 1., 'C2': 9.})
    shift = dict(zip(t.labels, t.shift))
    assert (shift['C1'], shift['C2']) == (4., -4.)
    oil = bst.UtilityAgent('test_targeting_hot_oil_shifts', Water=1, T=480., P=5e6,
                           phase='l', thermo=water, T_limit=300.,
                           heat_transfer_price=1e-6)
    NG = agent('natural_gas')
    u, gas = t.utility_targets([oil, NG], [])
    assert (u.ID, gas.ID) == (oil.ID, NG.ID)
    assert (u.T_in, u.T_out) == (pytest.approx(390., abs=1e-9), 475.)
    q = 155. * kW
    assert u.duty == pytest.approx(q, rel=1e-12)
    T_out = oil.T - (oil.T - dT - 470.) * q / (13. * kW)
    assert u.T_utility_out == pytest.approx(T_out, rel=1e-12)
    assert u.cost == pytest.approx(fresh_price(u.duty, T_out - dT, u.T_out, oil)[0],
                                   rel=1e-12)
    # both keep dT: C2 at the level (its limit), C1 where it ends
    assert line_gaps(t, rows, u) == pytest.approx({'C1': dT, 'C2': dT}, abs=1e-9)
    # its mirror: a coolant (300 K, dT 0) serves H1 (390 -> 310 K, shift 6
    # K) and H2 (380 -> 305 of 302 K, shift 14 K): where H1 ends (shifted
    # 304 K) it has taken only H2's 13 kW below it, and H1 is 8 K colder
    # than H2 there
    rows = [('H1', 390., 310., 1.), ('H2', 380., 302., 1.)]
    t = targets('test_targeting_line_shifts_cool', rows, 10.,
                approach_contributions={'H1': 1., 'H2': 9.})
    shift = dict(zip(t.labels, t.shift))
    assert (shift['H1'], shift['H2']) == (6., 14.)
    coolant = bst.UtilityAgent('test_targeting_coolant_shifts', Water=1, T=300.,
                               P=101325., phase='l', thermo=water, T_limit=370.,
                               heat_transfer_price=1e-6)
    CHW = agent('chilled_water')
    u, chilled = t.utility_targets([], [coolant, CHW])
    assert (u.ID, chilled.ID) == (coolant.ID, CHW.ID)
    assert (u.T_in, u.T_out) == (pytest.approx(390., abs=1e-9), 305.)
    assert u.duty == pytest.approx(q, rel=1e-12)
    T_out = coolant.T + (310. - dT - coolant.T) * q / (13. * kW)
    assert u.T_utility_out == pytest.approx(T_out, rel=1e-12)
    assert u.cost == pytest.approx(fresh_price(-u.duty, T_out + dT, u.T_out, coolant)[0],
                                   rel=1e-12)
    assert line_gaps(t, rows, u) == pytest.approx({'H1': dT, 'H2': dT}, abs=1e-9)

def test_sensible_line_stream_ending_without_driving_force():
    # with approach contributions a stream can end at a sensible agent's
    # zero-margin temperature, agent.T - dT (its limit when agent.dT is 0),
    # while another stream sets the level higher: the agent, having given
    # heat above that end, would have to leave at its inlet temperature
    # there (biosteam would divide by a zero enthalpy change). That end
    # caps the level, as a stream reaching beyond its limit does. A hot oil
    # (480 K, dT 0) serves C1 (390 -> 480 K, shift -4 K, limit 479 K
    # shifted) and C2 (400 -> 475 K, shift 0, limit 475 K, its end): it is
    # placed at 475 K and natural gas serves the 9 kW of C1 above it.
    dT, water = bst.HeatUtility.dT, bst.HeatUtility.thermo_water
    rows = [('C1', 390., 480., 1.), ('C2', 400., 475., 1.)]
    t = targets('test_targeting_line_end_heat', rows, 10.,
                approach_contributions={'C1': 9.})
    shift = dict(zip(t.labels, t.shift))
    assert (shift['C1'], shift['C2']) == (-4., 0.)
    oil = bst.UtilityAgent('test_targeting_hot_oil_end', Water=1, T=480., P=5e6,
                           phase='l', thermo=water, T_limit=300.,
                           heat_transfer_price=1e-6)
    assert oil.dT == 0. and 475. == oil.T - dT
    NG = agent('natural_gas')
    u, gas = t.utility_targets([oil, NG], [])
    assert (u.ID, gas.ID) == (oil.ID, NG.ID)
    assert u.level == 475.
    assert (u.T_in, u.T_out) == (pytest.approx(390., abs=1e-9), 475.)
    q = 156. * kW
    assert u.duty == pytest.approx(q, rel=1e-12)
    assert gas.duty == pytest.approx(9. * kW, rel=1e-12)
    # bounded where C2 starts (shifted 400 K), having given 150 kW above it
    T_out = oil.T - (oil.T - dT - 400.) * q / (150. * kW)
    assert u.T_utility_out == pytest.approx(T_out, rel=1e-12)
    assert math.isfinite(u.flow) and math.isfinite(u.cost)
    assert u.cost == pytest.approx(fresh_price(u.duty, T_out - dT, u.T_out, oil)[0],
                                   rel=1e-12)
    assert line_gaps(t, rows, u) == pytest.approx({'C1': 9., 'C2': dT}, abs=1e-9)
    assert math.isfinite(t.summary(heating_agents=[oil, NG],
                                   cooling_agents=[])['utility_cost'])
    # its mirror: a coolant (300 K, dT 0) serves H1 (390 -> 300 K, shift 14
    # K, limit 291 K shifted) and H2 (380 -> 305 K, shift 10 K, limit 295
    # K, its end): it is placed at 295 K and chilled water serves the 9 kW
    # of H1 below it
    rows = [('H1', 390., 300., 1.), ('H2', 380., 305., 1.)]
    t = targets('test_targeting_line_end_cool', rows, 10.,
                approach_contributions={'H1': 9.})
    shift = dict(zip(t.labels, t.shift))
    assert (shift['H1'], shift['H2']) == (14., 10.)
    coolant = bst.UtilityAgent('test_targeting_coolant_end', Water=1, T=300.,
                               P=101325., phase='l', thermo=water, T_limit=385.,
                               heat_transfer_price=1e-6)
    assert coolant.dT == 0. and 305. == coolant.T + dT
    CHW = agent('chilled_water')
    u, chilled = t.utility_targets([], [coolant, CHW])
    assert (u.ID, chilled.ID) == (coolant.ID, CHW.ID)
    assert u.level == 295.
    assert (u.T_in, u.T_out) == (pytest.approx(390., abs=1e-9), 305.)
    assert u.duty == pytest.approx(q, rel=1e-12)
    assert chilled.duty == pytest.approx(9. * kW, rel=1e-12)
    # bounded where H2 starts (shifted 370 K), having taken 150 kW below it
    T_out = coolant.T + (380. - dT - coolant.T) * q / (150. * kW)
    assert u.T_utility_out == pytest.approx(T_out, rel=1e-12)
    assert math.isfinite(u.flow) and math.isfinite(u.cost)
    assert u.cost == pytest.approx(fresh_price(-u.duty, T_out + dT, u.T_out, coolant)[0],
                                   rel=1e-12)
    assert line_gaps(t, rows, u) == pytest.approx({'H1': 9., 'H2': dT}, abs=1e-9)
    assert math.isfinite(t.summary(heating_agents=[],
                                   cooling_agents=[coolant, CHW])['utility_cost'])

def test_pricing_temperatures():
    dT = bst.HeatUtility.dT
    # the hot stream's top, 445 K shifted, is above every cold stream: medium
    # pressure steam serves C1 up to its outlet, 440 K
    t = targets('test_targeting_ends', [('H1', 455., 300., 1.),
                                        ('C1', 330., 440., 3.)], 10.)
    MP = by_ID(t.utility_targets())['medium_pressure_steam']
    assert (MP.T_in, MP.T_out) == (pytest.approx(407.189, abs=1e-9), 440.)
    # with approach contributions, the temperatures of the streams served:
    # the outlet within the agent's limit, as biosteam requires
    rng = np.random.default_rng(11)
    for n in range(24):
        rows = []
        for i in range(int(rng.integers(2, 6))):
            a, b = rng.uniform(290., 520., 2).round(1)
            if abs(a - b) < 2.: b = a + 5.
            rows.append((('H' if a > b else 'C') + str(i), float(a), float(b),
                         round(float(rng.uniform(.1, 5.)), 2)))
        contributions = {ID: round(float(rng.uniform(.5, 15.)), 1)
                         for ID, *_ in rows if rng.random() < .6}
        t = targets(f'test_targeting_ends_{n}', rows,
                    float(rng.choice([1., 5., 10., 20.])),
                    approach_contributions=contributions or None)
        for u in t.utility_targets():
            a = u.agent
            if a is None or a.isfuel: continue
            if u.heating:
                assert u.T_in <= u.T_out and u.T_out + dT <= a.T - a.dT + 1e-6
                if a.T_limit: assert u.T_utility_out >= u.T_in + dT - 1e-6
            else:
                assert u.T_in >= u.T_out and u.T_out - dT >= a.T + a.dT - 1e-6
                if a.T_limit: assert u.T_utility_out <= u.T_in - dT + 1e-6

def water_boiler(ID, T_sat, kmol_hr):
    """Saturated liquid water boiled to saturated vapour at `T_sat` [K]: a
    point load alone (water thermo and flowsheet set by the caller)."""
    P = bst.settings.chemicals.Water.Psat(T_sat)
    liquid = bst.Stream(ID + '_liquid', Water=kmol_hr, T=T_sat, P=P, phase='l')
    boiler = bst.HXutility(ID, ins=liquid, V=1., rigorous=True)
    boiler.simulate()
    return boiler

def test_point_loads_at_stretch_ends():
    # a stream served only at a point load at an end of a stretch (a boiler
    # at the pinch with the cut 'above', a condenser at it with the cut
    # 'below') is served there: the targets give its temperature, not a
    # stretch end (shifted, with approach contributions), and a sensible
    # agent keeps dT from it, as biosteam requires and the balanced
    # composites need
    dT = bst.HeatUtility.dT
    # the reference case: C1 leaves boiled at the pinch, not at H1's inlet
    units, T_min_app = test_hxn_targets.case_two_stream()
    t = targets_of(units, T_min_app)
    T_sat = units[1].outs[0].T
    LP = by_ID(t.utility_targets())['low_pressure_steam']
    assert t.cut == 'above'
    assert (LP.T_in, LP.T_out) == (pytest.approx(T_sat, abs=1e-9),) * 2
    # a hot oil serving a boiler at the pinch leaves dT above it
    test_hxn_targets.setup('test_targeting_boiler', ['Water'])
    H1 = test_hxn_targets.utility_hx('H1', 395., 5e5, 'l', 300., Water=100.)
    C1 = water_boiler('C1', bst.settings.chemicals.Water.Tb, 10.)
    T_b = C1.outs[0].T
    oil = bst.UtilityAgent('test_targeting_boiler_oil', Water=1, T=480., P=5e6,
                           phase='l', thermo=bst.HeatUtility.thermo_water,
                           T_limit=300., heat_transfer_price=1e-6)
    for c in ({}, {'C1': 3.}, {'C1': 3., 'H1': 1.}):
        t = targets_of([H1, C1], 10., approach_contributions=c)
        assert t.cut == 'above'
        utilities = t.utility_targets([oil], None)
        u = utilities[0]
        assert u.ID == oil.ID and u.duty == pytest.approx(t.Q_hot, rel=1e-12)
        assert (u.T_in, u.T_out) == (pytest.approx(T_b, abs=1e-9),) * 2
        assert u.T_utility_out == pytest.approx(T_b + dT, abs=1e-9)
        assert u.cost == pytest.approx(fresh_price(u.duty, T_b, T_b, oil)[0], rel=1e-9)
        gap = c.get('H1', 5.) + c.get('C1', 5.)
        curves = t.balanced_composite_curves(utilities)
        assert min_driving_force(*curves) >= min(gap, dT) - 1e-9
    # cooling water serving a condenser at the pinch leaves dT below it
    test_hxn_targets.setup('test_targeting_condenser', ['Water'])
    P = bst.settings.chemicals.Water.Psat(320.)
    vapour = bst.Stream('test_targeting_condenser_vapour', Water=10., T=335., P=P,
                        phase='g')
    COND = bst.HXutility('COND', ins=vapour, V=0., rigorous=True)
    liquid = bst.Stream('test_targeting_condenser_liquid', Water=100., T=300., P=3e5)
    C2 = bst.HXutility('C2', ins=liquid, T=330., rigorous=False)
    COND.simulate(); C2.simulate()
    T_c, CW = COND.outs[0].T, agent('cooling_water')
    for c in ({}, {'COND': 1.}, {'COND': 1., 'C2': 1.}):
        t = targets_of([COND, C2], 10., approach_contributions=c)
        assert t.cut == 'below'
        utilities = t.utility_targets()
        u = by_ID(utilities)['cooling_water']
        assert u.duty == pytest.approx(t.Q_cold, rel=1e-12)
        assert (u.T_in, u.T_out) == (pytest.approx(T_c, abs=1e-9),) * 2
        assert u.T_utility_out == pytest.approx(T_c - dT, abs=1e-9)
        assert u.cost == pytest.approx(fresh_price(-u.duty, T_c, T_c, CW)[0], rel=1e-9)
        gap = c.get('COND', 5.) + c.get('C2', 5.)
        curves = t.balanced_composite_curves(utilities)
        assert min_driving_force(*curves) >= min(gap, dT) - 1e-9
    # no stream with heat in a stretch is an internal error, never a
    # stretch end taken for a temperature
    with pytest.raises(RuntimeError, match='no stream has heat in the stretch'):
        t._ends(np.zeros((2, 3)), 0, 2, 300., 310., True)

def test_point_loads_at_the_pinch_follow_the_cut():
    # the point loads at the pinch temperature lie on the side of the cut:
    # a condenser there with the cut 'below' is served below the pinch, so
    # it caps the cooling levels. Cooling water, whose limit lies above the
    # condensing temperature, then serves nothing and chilled water serves
    # all, leaving above the coldest temperature at which biosteam takes it
    # (on the other side, cooling water would leave below its limit)
    test_hxn_targets.setup('test_targeting_cut_condenser', ['Water'])
    P = bst.settings.chemicals.Water.Psat(311.)
    vapour = bst.Stream(None, Water=20., T=311., P=P, phase='g')
    liquid = vapour.copy()
    liquid.vle(V=0., P=P)
    hot_in = bst.Stream(None, Water=200., T=330., P=3e5)
    hot_out = hot_in.copy()
    hot_out.T = 300.
    # the cold inlet at the condenser's shifted temperature
    cold_in = bst.Stream(None, Water=400., T=liquid.T - 6., P=3e5)
    cold_out = cold_in.copy()
    cold_out.T = 340.
    t = PinchTargets([cold_in, vapour, hot_in], [cold_out, liquid, hot_out],
                     [False, True, True], 10., [None, 1., 9.],
                     labels=['C', 'COND', 'H'])
    assert t.cut == 'below'
    assert t.pinch_T + t.shift[1] == pytest.approx(liquid.T, abs=1e-9)
    dT = bst.HeatUtility.dT
    cooling = [u for u in t.utility_targets() if not u.heating]
    assert [u.ID for u in cooling] == ['chilled_water']
    assert cooling[0].duty == pytest.approx(t.Q_cold, rel=1e-12)
    for u in cooling: # biosteam's get_suitable_cooling_agent
        assert u.T_out > u.agent.T + u.agent.dT + dT
    # a boiler at the pinch with the cut 'above' is served above it: above
    # the pinch are C1's latent heat, H1 and low pressure steam (2 units),
    # below it H1, C1's sensible heat and cooling water (2 units)
    units, T_min_app = test_hxn_targets.case_two_stream()
    t = targets_of(units, T_min_app)
    assert t.cut == 'above'
    assert t.units_target() == {'above': 2, 'below': 2, 'total': 4}

@pytest.mark.parametrize('offset', [-1e-11, 0., 1e-11])
def test_level_at_a_point_load_up_to_rounding(offset):
    # a level equal to a grid temperature serves that temperature's point
    # loads, also when it is off by rounding: a steam whose limit (its T
    # less its dT and biosteam's) lies within rounding of where a boiler
    # boils serves it all
    test_hxn_targets.setup('test_targeting_snap', ['Water'])
    boiler = water_boiler('B', 380., 10.)
    t = targets_of([boiler], 10.)
    k = np.flatnonzero(np.abs(t.table.point_H[0]) > 0.)
    assert k.size == 1
    T_b = t.grid['Ts'][k[0]] + t.shift[0]
    dT = bst.HeatUtility.dT
    T = T_b + dT + offset
    steam = bst.UtilityAgent('test_targeting_snap_steam', Water=1, T=T,
                             P=bst.settings.chemicals.Water.Psat(T), phase='g',
                             thermo=bst.HeatUtility.thermo_water,
                             regeneration_price=0.2378)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning) # nothing unserved
        utilities = t.utility_targets([steam], None)
    assert [u.ID for u in utilities] == [steam.ID]
    assert utilities[0].duty == pytest.approx(t.Q_hot, rel=1e-12)

def test_levels_of_streams_beyond_reach():
    # a level serves only what lies below it (above it, for cooling): a
    # stream lying wholly beyond an agent's limit bounds the level only at
    # its own end, so its contribution moves no level (it moved duty to a
    # dearer agent). B lies above low pressure steam's limit, then below
    # cooling water's.
    cases = [[('A', 330., 406., 1.), ('B', 420., 430., 1.), ('H1', 380., 300., 1.)],
             [('A', 340., 313., 1.), ('B', 300., 290., 1.), ('C1', 350., 420., 1.)]]
    for n, rows in enumerate(cases):
        base = targets(f'test_targeting_beyond_{n}', rows, 10.).utility_targets()
        for c in (1., 2.5, 4.9):
            t = targets(f'test_targeting_beyond_{n}_{c}', rows, 10.,
                        approach_contributions={'B': c})
            utilities = t.utility_targets()
            assert [(u.ID, u.level) for u in utilities] == [(u.ID, u.level) for u in base]
            assert_allclose([u.duty for u in utilities], [u.duty for u in base], rtol=1e-12)
            assert_allclose([u.cost for u in utilities], [u.cost for u in base], rtol=1e-9)
    # a boiler wholly beyond low pressure steam's limit, below the limit of
    # the stream it serves: the level stays just short of the boiler (a
    # level at a grid temperature serves its point loads)
    test_hxn_targets.setup('test_targeting_beyond_boiler', ['Water'])
    A = test_hxn_targets.utility_hx('A', 330., 6e5, 'l', 406., Water=50.)
    B = water_boiler('B', 409., 5.)
    H = test_hxn_targets.utility_hx('H', 380., 6e5, 'l', 300., Water=50.)
    t = targets_of([A, B, H], 10., approach_contributions={'B': 1.})
    level = B.ins[0].T - t.shift[t.labels.index('B')] # where B boils, shifted: 405 K
    dT, LP = bst.HeatUtility.dT, agent('low_pressure_steam')
    utilities = by_ID(t.utility_targets())
    u, MP = utilities['low_pressure_steam'], utilities['medium_pressure_steam']
    assert level - 1e-8 < u.level < level < LP.T - LP.dT - dT
    assert u.T_out == u.level and u.T_out + dT <= LP.T - LP.dT
    assert (MP.T_in, MP.T_out) == (pytest.approx(level, abs=1e-8),
                                   pytest.approx(B.outs[0].T, abs=1e-9))
    assert u.duty + MP.duty == pytest.approx(t.Q_hot, rel=1e-12)
    # its mirror: a condenser wholly beyond cooling water's limit, above the
    # limit of the stream it serves (and above CW.T + dT, where a sensible
    # agent's line would have no driving force left, which also keeps a
    # level short of a point load): the level stays just short of it
    test_hxn_targets.setup('test_targeting_beyond_condenser', ['Water'])
    P = bst.settings.chemicals.Water.Psat(311.)
    vapour = bst.Stream(None, Water=10., T=311., P=P, phase='g')
    vapour.vle(V=1., P=P)
    liquid = vapour.copy()
    liquid.vle(V=0., P=P)
    hot_in = bst.Stream(None, Water=100., T=340., P=3e5)
    hot_out = hot_in.copy()
    hot_out.T = 300.
    t = PinchTargets([vapour, hot_in], [liquid, hot_out], [True, True], 10.,
                     [1., 9.], labels=['COND', 'H'])
    level = liquid.T - t.shift[0] # where COND condenses, shifted: 305 K
    CW, CHW = agent('cooling_water'), agent('chilled_water')
    assert CW.T + dT < liquid.T < CW.T + CW.dT + dT
    u, chilled = t.utility_targets()
    assert (u.ID, chilled.ID) == (CW.ID, CHW.ID)
    assert level < u.level < level + 1e-8
    assert u.T_out == u.level + t.shift[1] and u.T_out - dT > CW.T + CW.dT
    # cooling water serves H above its outlet; chilled water serves the
    # condenser and H below it
    cooled = hot_in.copy()
    cooled.T = u.T_out
    assert u.duty == pytest.approx(hot_in.H - cooled.H, rel=1e-12)
    assert chilled.duty == pytest.approx(vapour.H - liquid.H + cooled.H - hot_out.H,
                                         rel=1e-12)

def test_levels_of_streams_past_a_zero():
    # the heat of a level reaches only the next zero of the balanced curve
    # given the agents placed before it: a stream wholly past that zero (a
    # utility pinch, or a second process pinch) moves no level. Heating: low
    # pressure steam takes 25.5 kW and leaves a utility pinch at shifted
    # 447 K; Ck (shifted 420 -> 446.5 K) lies below it and is served by
    # Hmid, so it does not cap medium pressure steam at its own limit (MP's
    # less 4.5 K), and MP, not high pressure steam, serves Ctop's 20 kW.
    rows = [('Ctop', 447., 449., 10.), ('Hmid', 457., 410., 3.),
            ('Ck', 424.5, 451., 1.), ('Clow', 330., 400., 2.)]
    t = targets('test_targeting_past_zero_heat', rows, 10.,
                approach_contributions={'Ck': .5})
    utilities = t.utility_targets()
    LP, MP = agent('low_pressure_steam'), agent('medium_pressure_steam')
    assert [u.ID for u in utilities] == [LP.ID, MP.ID]
    assert_allclose([u.duty for u in utilities], [25.5 * kW, 20. * kW], rtol=1e-12)
    u = utilities[1]
    assert u.level == MP.T - MP.dT - bst.HeatUtility.dT
    assert (u.T_in, u.T_out) == (pytest.approx(447., abs=1e-9),
                                 pytest.approx(449., abs=1e-9))
    assert u.cost == pytest.approx(fresh_price(20. * kW, 447., 449., MP)[0], rel=1e-9)
    # biosteam's own choice for Ctop
    hu = bst.HeatUtility()
    hu(20. * kW, 447., 449.)
    assert hu.agent is MP
    # cooling: the curve is zero at shifted 450 K (the pinch) and 300 K. H1
    # (shifted 450 -> 302 or 307 K) lies between the two and gives all its
    # heat to C2, so wherever it ends it moves no level: cooling water
    # serves H2 (shifted 300 -> 280 K) down to its limit, 312.372 K real.
    CW, CHW = agent('cooling_water'), agent('chilled_water')
    T_limit = CW.T + CW.dT + bst.HeatUtility.dT # real
    results = []
    for end, CP in ((308., 1.), (313., 148. / 143.)):
        rows = [('C1', 450., 500., 1.), ('H1', 456., end, CP),
                ('C2', 300., 440., 148. / 140.), ('H2', 314., 294., 10.)]
        t = targets(f'test_targeting_past_zero_cool_{end:g}', rows, 10.,
                    approach_contributions={'H1': 1., 'H2': 9.})
        assert (t.Q_hot, t.Q_cold) == (pytest.approx(50. * kW, rel=1e-12),
                                       pytest.approx(200. * kW, rel=1e-12))
        T, H = t.grand_composite_curve()
        assert np.abs(H[(T == 450.) | (T == 300.)]).max() <= 1e-6
        cool = [u for u in t.utility_targets() if not u.heating]
        assert [u.ID for u in cool] == [CW.ID, CHW.ID]
        u = cool[0]
        assert u.duty == pytest.approx(10. * kW * (314. - T_limit), rel=1e-9)
        assert (u.T_in, u.T_out) == (pytest.approx(314., abs=1e-9),
                                     pytest.approx(T_limit, abs=1e-9))
        assert u.cost == pytest.approx(fresh_price(-u.duty, 314., T_limit, CW)[0],
                                       rel=1e-9)
        results.append([(u.level, u.duty, u.cost) for u in cool])
    assert_allclose(results[0], results[1], rtol=1e-12)

def latent_water(ID, T, phase, **prices):
    """A latent water agent at `T` [K] (no `T_limit`): condensing steam
    (`phase` 'g', a heating agent) or boiling water ('l', a cooling one)."""
    water = bst.HeatUtility.thermo_water
    return bst.UtilityAgent(ID, Water=1, T=T, P=water.chemicals.Water.Psat(T),
                            phase=phase, thermo=water, **prices)

def test_levels_of_streams_between_zeros():
    # of several zeros of the balanced curve beyond the pinch, the heat of a
    # level reaches only the furthest (the highest above the pinch, the
    # lowest below it): a stream between two zeros moves no level, though it
    # reaches beyond the agent's limit. Cooling: the curve is zero at
    # shifted 450 K (the pinch), 445, 400 and 360 K. S (shifted 395 -> 365
    # K) lies between the zeros at 400 and 360 K and gives all its heat to
    # CS; in reach, it would cap the boiling water (latent at 370 K, R = 375
    # K real) at S's limit, shifted 369.5 K, short of the zero at 360 K,
    # where the water gets nothing, and chilled water would serve HL. The
    # water serves HL (shifted 355 -> 335 K, 400 -> 380 K real) whole, at
    # HL's limit, shifted 330 K.
    dT = bst.HeatUtility.dT
    rows = [('C1', 450., 500., 1.), ('HA', 455., 415., 1.), ('CA', 400., 440., 1.),
            ('S', 400.5, 370.5, 1.), ('CS', 360., 390., 1.), ('HL', 400., 380., 1.)]
    t = targets('test_targeting_between_zeros_cool', rows, 10.,
                approach_contributions={'S': .5, 'HL': 40.})
    shift = dict(zip(t.labels, t.shift))
    assert (shift['S'], shift['HL'], t.pinch_T) == (5.5, 45., 450.)
    assert (t.Q_hot, t.Q_cold) == (pytest.approx(50. * kW, rel=1e-12),
                                   pytest.approx(20. * kW, rel=1e-12))
    T, H = t.grand_composite_curve()
    assert np.abs(H[np.isin(T, [450., 445., 400., 360.])]).max() <= 1e-6
    assert_allclose(H[np.isin(T, [390., 365.])], 5. * kW, rtol=1e-9)
    boiling = latent_water('test_targeting_between_zeros_boiling', 370., 'l',
                           heat_transfer_price=1e-7)
    cool = [u for u in t.utility_targets(None, [boiling, agent('chilled_water')])
            if not u.heating]
    assert [u.ID for u in cool] == [boiling.ID]
    u, = cool
    assert u.level == pytest.approx(boiling.T + boiling.dT + dT - shift['HL'], abs=1e-9)
    assert u.level == pytest.approx(330., abs=1e-9)
    assert u.duty == pytest.approx(20. * kW, rel=1e-12)
    assert (u.T_in, u.T_out) == (pytest.approx(400., abs=1e-9),
                                 pytest.approx(380., abs=1e-9))
    assert u.cost == pytest.approx(fresh_price(-u.duty, 400., 380., boiling)[0],
                                   rel=1e-9)
    # heating: the curve has no zero above the pinch (shifted 400 K). A1
    # (latent at 415 K, R = 410 K real) serves 5 kW at shifted 420 K, where
    # S, reaching beyond A1's limit (shifted 405.5 K), starts, and leaves
    # zeros at 420 and 440 K, with Hb's heat between them. S (shifted 420 ->
    # 430 K) lies between the two; in reach, it would cap A2 (latent at 431
    # K, R = 426 K real) at S's limit, shifted 421.5 K, short of the zero at
    # 440 K, where A2 gets nothing, and natural gas would serve CL. A2
    # serves CL (shifted 440 -> 460 K, 405 -> 425 K real) whole, at CL's
    # limit, shifted 461 K.
    rows = [('C0', 400., 410., 1.), ('Ha', 430., 420., .5), ('S', 424.5, 434.5, 1.),
            ('Hb', 450., 440., 1.), ('CL', 405., 425., 1.), ('Hlow', 410., 380., 1.)]
    t = targets('test_targeting_between_zeros_heat', rows, 10.,
                approach_contributions={'S': .5, 'CL': 40.})
    shift = dict(zip(t.labels, t.shift))
    assert (shift['C0'], shift['S'], shift['CL'], t.pinch_T) == (0., 4.5, -35., 400.)
    assert (t.Q_hot, t.Q_cold) == (pytest.approx(25. * kW, rel=1e-12),
                                   pytest.approx(30. * kW, rel=1e-12))
    T, H = t.grand_composite_curve()
    assert np.abs(H[T > 400.]).min() == pytest.approx(5. * kW, rel=1e-9)
    assert_allclose(H[np.isin(T, [440., 420.])], 5. * kW, rtol=1e-9)
    A1 = latent_water('test_targeting_between_zeros_A1', 415., 'g',
                      regeneration_price=0.2)
    A2 = latent_water('test_targeting_between_zeros_A2', 431., 'g',
                      regeneration_price=0.2)
    heat = [u for u in t.utility_targets([A1, A2, agent('natural_gas')], None)
            if u.heating]
    assert [u.ID for u in heat] == [A1.ID, A2.ID]
    assert_allclose([u.level for u in heat], [420., 461.], atol=1e-9)
    assert heat[1].level == pytest.approx(A2.T - A2.dT - dT - shift['CL'], abs=1e-9)
    assert_allclose([u.duty for u in heat], [5. * kW, 20. * kW], rtol=1e-12)
    assert_allclose([(u.T_in, u.T_out) for u in heat], [(400., 410.), (405., 425.)],
                    atol=1e-9)
    for u, a in zip(heat, (A1, A2)):
        assert u.cost == pytest.approx(fresh_price(u.duty, u.T_in, u.T_out, a)[0],
                                       rel=1e-9)

def test_levels_of_streams_across_the_pinch():
    # an agent serves only the streams with heat on its side of the pinch
    # (cold streams above it, hot ones below it): a stream wholly on the
    # other side moves no level, though it reaches beyond the agent's limit.
    # Heating: the pinch is at shifted 400 K. CB (shifted 380 -> 398 K) lies
    # below it and gets all its heat from H1; served, it would cap the steam
    # (latent at 407 K, R = 402 K real) at CB's limit, shifted 397.5 K,
    # below the pinch, where the steam gets nothing, and natural gas would
    # serve all of Cup. The steam serves Cup (400 -> 410 K) up to its limit,
    # 402 K, and natural gas the rest.
    dT = bst.HeatUtility.dT
    rows = [('Cup', 400., 410., 1.), ('CB', 384.5, 402.5, 1.), ('H1', 410., 380., 2.)]
    t = targets('test_targeting_across_pinch_heat', rows, 10.,
                approach_contributions={'CB': .5})
    shift = dict(zip(t.labels, t.shift))
    assert (shift['Cup'], shift['CB'], t.pinch_T) == (0., 4.5, 400.)
    assert (t.Q_hot, t.Q_cold) == (pytest.approx(10. * kW, rel=1e-12),
                                   pytest.approx(42. * kW, rel=1e-12))
    steam = latent_water('test_targeting_across_pinch_steam', 407., 'g',
                         regeneration_price=0.2)
    gas = agent('natural_gas')
    heat = [u for u in t.utility_targets([steam, gas], None) if u.heating]
    assert [u.ID for u in heat] == [steam.ID, gas.ID]
    u, fuel = heat
    assert u.level == pytest.approx(steam.T - steam.dT - dT - shift['Cup'], abs=1e-9)
    assert u.level == pytest.approx(402., abs=1e-9)
    assert_allclose([u.duty for u in heat], [2. * kW, 8. * kW], rtol=1e-12)
    assert_allclose([(u.T_in, u.T_out) for u in heat], [(400., 402.), (402., 410.)],
                    atol=1e-9)
    for u, a in zip(heat, (steam, gas)):
        assert u.cost == pytest.approx(fresh_price(u.duty, u.T_in, u.T_out, a)[0],
                                       rel=1e-9)
    # cooling, its mirror: HB (shifted 420 -> 402 K) lies above the pinch
    # (shifted 400 K) and gives all its heat to C1; served, it would cap the
    # boiling water (latent at 403 K, R = 408 K real) at HB's limit, shifted
    # 402.5 K, above the pinch, and cooling water would serve all of Hdown.
    # The water serves Hdown (410 -> 400 K) down to its limit, 408 K, and
    # cooling water the rest.
    rows = [('Hdown', 410., 400., 1.), ('HB', 425.5, 407.5, 1.), ('C1', 400., 430., 2.)]
    t = targets('test_targeting_across_pinch_cool', rows, 10.,
                approach_contributions={'HB': .5})
    shift = dict(zip(t.labels, t.shift))
    assert (shift['Hdown'], shift['HB'], t.pinch_T) == (10., 5.5, 400.)
    assert (t.Q_hot, t.Q_cold) == (pytest.approx(42. * kW, rel=1e-12),
                                   pytest.approx(10. * kW, rel=1e-12))
    boiling = latent_water('test_targeting_across_pinch_boiling', 403., 'l',
                           heat_transfer_price=1e-6)
    CW = agent('cooling_water')
    cool = [u for u in t.utility_targets(None, [boiling, CW]) if not u.heating]
    assert [u.ID for u in cool] == [boiling.ID, CW.ID]
    u = cool[0]
    assert u.level == pytest.approx(boiling.T + boiling.dT + dT - shift['Hdown'],
                                    abs=1e-9)
    assert u.level == pytest.approx(398., abs=1e-9)
    assert_allclose([u.duty for u in cool], [2. * kW, 8. * kW], rtol=1e-12)
    assert_allclose([(u.T_in, u.T_out) for u in cool], [(410., 408.), (408., 400.)],
                    atol=1e-9)
    for u, a in zip(cool, (boiling, CW)):
        assert u.cost == pytest.approx(fresh_price(-u.duty, u.T_in, u.T_out, a)[0],
                                       rel=1e-9)

def test_sensible_agent_without_driving_force():
    # a sensible agent with agent.dT = 0 (UtilityAgent's default) has no
    # driving force left at a point load at its limit, agent.T - dT
    # (agent.T + dT for cooling): it would leave at its inlet temperature at
    # an unbounded flow, and biosteam's rule, strict there, does not take
    # it. Its level stays just short of the point load; it serves the rest
    # at a finite flow and the next agent the point load.
    dT = bst.HeatUtility.dT
    water = bst.HeatUtility.thermo_water
    test_hxn_targets.setup('test_targeting_stuck_boiler', ['Water'])
    oil = bst.UtilityAgent('test_targeting_stuck_oil', Water=1, T=480., P=5e6,
                           phase='l', thermo=water, T_limit=420.,
                           regeneration_price=0.01)
    B = water_boiler('B', oil.T - dT, 10.)
    L = test_hxn_targets.utility_hx('L', 400., 5e6, 'l', 470., Water=50.)
    T_b = B.ins[0].T
    assert T_b == oil.T - oil.dT - dT and not B.outs[0].T + dT < oil.T - oil.dT
    t = targets_of([B, L], 10.)
    HP = agent('high_pressure_steam')
    u, steam = t.utility_targets([oil, HP], None)
    assert u.ID == oil.ID and T_b - 1e-8 < u.level < T_b
    assert (u.T_utility_in, u.T_utility_out) == (oil.T, oil.T_limit)
    assert u.duty == pytest.approx(L.heat_utilities[0].unit_duty, rel=1e-9)
    assert u.cost == pytest.approx(fresh_price(u.duty, 400., 470., oil)[0], rel=1e-9)
    assert steam.ID == HP.ID
    assert steam.duty == pytest.approx(B.heat_utilities[0].unit_duty, rel=1e-9)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        u, unserved = t.utility_targets([oil], None)
    assert unserved.ID is None and unserved.duty == steam.duty
    assert [str(x.message) for x in w] == [
        f'no heating agent can serve {steam.duty:.6g} kJ/hr of the hot utility '
        'target; it is left unserved']
    # at the caller's line, not at hensmith's
    assert [x.filename for x in w] == [__file__]
    # cooling: a condenser at a coolant's limit goes to the next coolant
    test_hxn_targets.setup('test_targeting_stuck_condenser', ['Water'])
    P = bst.settings.chemicals.Water.Psat(305.)
    vapour = bst.Stream('test_targeting_stuck_vapour', Water=10., T=305., P=P,
                        phase='g')
    COND = bst.HXutility('COND', ins=vapour, V=0., rigorous=True)
    COND.simulate()
    H = test_hxn_targets.utility_hx('H', 340., 3e5, 'l', 310., Water=50.)
    T_c = COND.outs[0].T
    coolant = bst.UtilityAgent('test_targeting_stuck_coolant', Water=1,
                               T=T_c - dT, P=101325., phase='l', thermo=water,
                               T_limit=T_c - 1., regeneration_price=0.01)
    t = targets_of([COND, H], 10.)
    CHW = agent('chilled_water')
    u, chilled = t.utility_targets(None, [coolant, CHW])
    assert u.ID == coolant.ID and u.level > T_c - t.T_min_app
    assert u.level - (T_c - t.T_min_app) < 1e-8
    assert (u.T_utility_in, u.T_utility_out) == (coolant.T, coolant.T_limit)
    assert u.duty == pytest.approx(-H.heat_utilities[0].unit_duty, rel=1e-9)
    assert chilled.ID == CHW.ID
    assert chilled.duty == pytest.approx(-COND.heat_utilities[0].unit_duty, rel=1e-9)

# %% Area, units, capital and total annualized cost

def test_bath_balanced_pair(quickstart):
    t = targets('test_targeting_pair', PAIR, 10.)
    utilities = t.utility_targets()
    assert (t.Q_hot, t.Q_cold, utilities) == (0., 0., [])
    assert t.labels == ['C1', 'H1']
    # 100 kW, 10 K apart: U = 0.5 kW/m2/K by default, 1 / (1/2 + 1/0.5) else
    assert t.area_target(utilities) == pytest.approx(20., rel=1e-12)
    forms = [{0: .5, 1: 2.}, {'H1': 2., 'C1': .5}, {('H1', 'H1'): 2., ('C1', 'C1'): .5},
             {t.units[1]: 2., t.units[0]: .5}, [.5, 2.], np.array([.5, 2.]),
             {'H1': 1., 1: 2., 'C1': .5}] # the stream index is nearer
    for h in forms:
        assert t.area_target(utilities, h=h) == pytest.approx(25., rel=1e-12), h
    assert t.area_target(h=2.) == pytest.approx(10., rel=1e-12)
    assert t.area_target(h={'H1': 2.}) == pytest.approx(15., rel=1e-12)
    for h in ({'H9': 1.}, {2: 1.}, {-1: 1.}, {('D0', 'H1'): 1.}):
        with pytest.raises(ValueError, match='h keys that name no stream'):
            t.area_target(h=h)
    for h, message in (({0: True}, 'h of key 0 must be'), (0., 'h must be'),
                       (math.inf, 'h must be'), ([1., -1.], r'h\[1\] must be'),
                       ({'C1': math.nan}, "h of key 'C1' must be"),
                       ([1.], '1 film coefficients h given for 2')):
        with pytest.raises(ValueError, match=message):
            t.area_target(h=h)
    with pytest.raises(ValueError, match='different values at the same level'):
        t.area_target(h={'H1': 2., ('H1', 'H1'): 3.})
    with pytest.raises(TypeError, match='a heat utility cannot be a key of h'):
        t.area_target(h={t.heat_utilities[0]: 2.})
    for key in (True, 1.5, ('H1',)):
        with pytest.raises(TypeError, match='h keys must be'):
            t.area_target(h={key: 2.})
    # labels are not keys of targets built from streams
    direct = PinchTargets(t.streams_inlet, t.streams_quenched, t.is_hot, 10.,
                          labels=['C1', 'H1'])
    assert direct.area_target(h={0: .5, 1: 2.}) == pytest.approx(25., rel=1e-12)
    with pytest.raises(ValueError, match='name no stream'):
        direct.area_target(h={'H1': 2.})
    # streams left out of a stream index mapping take 1
    assert direct.area_target(h={0: .5}) == direct.area_target(h=[.5, 1.])
    assert direct.area_target(h={}) == direct.area_target() == t.area_target(h={})
    assert direct.area_target(h={1: 2.}) == t.area_target(h={1: 2.})
    area = direct.area_target(h=[1., 2.])
    assert direct.summary(h={1: 2.})['area'] == area
    sweep = supertarget(direct, [5., 15.], refine=0, h={1: 2.})
    assert_allclose(sweep['area'], supertarget(direct, [5., 15.], refine=0,
                                               h=[1., 2.])['area'], rtol=0)
    assert direct.capital_cost_target(h={1: 2.}) == direct.capital_cost_target(h=[1., 2.])
    # utilities: reference A, keyed by agent ID or agent
    a = targets('test_targeting_pair_utilities', REF_A, 10.)
    utilities = a.utility_targets()
    LP = agent('low_pressure_steam')
    by_ID_ = a.area_target(utilities, h_utilities={'low_pressure_steam': 2.})
    assert by_ID_ < a.area_target(utilities)
    assert a.area_target(utilities, h_utilities={LP: 2.}) == by_ID_
    assert a.area_target(utilities, h_utilities=2.) < by_ID_
    with pytest.raises(ValueError, match='h_utilities keys that name no agent'):
        a.area_target(utilities, h_utilities={'steam': 2.})
    with pytest.raises(ValueError, match='different values'):
        a.area_target(utilities, h_utilities={LP: 2., 'low_pressure_steam': 3.})
    with pytest.raises(TypeError, match='h_utilities keys must be'):
        a.area_target(utilities, h_utilities={1: 2.})
    with pytest.raises(ValueError, match='h_utilities must be'):
        a.area_target(utilities, h_utilities=-1.)
    # auxiliary units: the owner's key reaches both, a key naming the unit
    # (owner.ID, unit.ID) is nearer
    labels = quickstart.labels
    reboiler, condenser = labels.index('D0 - reboiler'), labels.index('D0 - condenser')
    utilities = quickstart.utility_targets()
    both = quickstart.area_target(utilities, h={'D0': 2.})
    assert both == quickstart.area_target(utilities, h={reboiler: 2., condenser: 2.})
    assert both != quickstart.area_target(utilities)
    assert quickstart.area_target(utilities, h={'D0': 2., ('D0', 'reboiler'): 1.}) == (
        quickstart.area_target(utilities, h={condenser: 2.}))
    with pytest.raises(ValueError, match='name no stream'):
        quickstart.area_target(utilities, h={'reboiler': 2.})

def test_utilities_must_be_of_the_targets(quickstart):
    # utilities that do not add up to the targets' own utility targets (of
    # another T_min_app, none, or a part) raise wherever they are balanced;
    # the targets' own, with any agents, are accepted; the grand composite
    # plot draws any
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = quickstart
    t20 = t.at(20.)
    own = t20.utility_targets()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning) # unserved cooling
        partial = t20.utility_targets(cooling_agents=['cooling_water'])
    assert any(u.agent is None for u in partial)
    mismatched = t.utility_targets()
    assert t.Q_hot != t20.Q_hot
    calls = [t20.area_target, t20.units_target, t20.capital_cost_target,
             t20.balanced_composite_curves, t20.balanced_grand_composite_curve,
             lambda u: plot_composite_curves(t20, kind='balanced', utilities=u)]
    for utilities in (mismatched, [], own[:1], own[1:], own + own[:1]):
        for call in calls:
            with pytest.raises(ValueError, match='duties of utilities add up to'):
                call(utilities)
    # they must add up to rounding: a heating or a cooling duty off by 1e-6
    # (far above the remainders of at most _tol that utility_targets leaves
    # out) raises, one off by 1e-12 does not
    for i in (0, -1):
        for f, raises in ((1e-6, True), (-1e-6, True), (1e-12, False)):
            off = list(own)
            off[i] = own[i]._replace(duty=own[i].duty * (1. + f))
            if raises:
                with pytest.raises(ValueError, match='duties of utilities add up to'):
                    t20.balanced_grand_composite_curve(off)
            else:
                t20.balanced_grand_composite_curve(off)
    for utilities in (own, partial):
        assert t20.units_target(utilities)['total'] > 0
        t20.balanced_composite_curves(utilities)
        t20.balanced_grand_composite_curve(utilities)
    assert t20.area_target(own) > 0. and math.isnan(t20.area_target(partial))
    fig, ax = plot_grand_composite_curve(t20, utilities=mismatched[:1])
    plt.close(fig)

def test_utilities_of_another_shift():
    # the utility targets of streams of one kind, or of a threshold problem
    # below its threshold, do not depend on T_min_app, but the levels of
    # cooling utilities do (they are on the shifted temperatures): the
    # utilities of another shift raise wherever they are balanced even
    # though their duties add up, so that the balanced grand composite
    # curve stays non-negative and the units are those of these targets.
    # Those of targets with the same shifts are the targets' own; one
    # built by hand (shift None) is checked by its duties only
    hot_only = [('H1', 400., 320., 1.), ('H2', 500., 290., 1.)]
    threshold = [('H1', 450., 300., 2.), ('C1', 290., 380., 1.)]
    for n, rows in enumerate((hot_only, threshold)):
        t = targets(f'test_targeting_shift_{n}', rows, 10.)
        own = t.utility_targets()
        assert t.Q_hot == 0. and t.Q_cold > 0.
        assert all(u.shift == tuple(t.shift.tolist()) for u in own)
        calls = [t.area_target, t.units_target, t.capital_cost_target,
                 t.balanced_composite_curves, t.balanced_grand_composite_curve]
        for T_min_app in (0., 5., 20.):
            other = t.at(T_min_app)
            assert other.Q_cold == pytest.approx(t.Q_cold, rel=1e-12)
            utilities = other.utility_targets()
            for call in calls:
                with pytest.raises(ValueError, match='shifted temperatures of other targets'):
                    call(utilities)
        for utilities in (t.at(10.).utility_targets(),
                          [u._replace(shift=None) for u in own]):
            assert t.units_target(utilities) == t.units_target(own)
            assert t.area_target(utilities) == t.area_target(own)
            T, B = t.balanced_grand_composite_curve(utilities)
            assert_allclose(B, t.balanced_grand_composite_curve(own)[1], rtol=0, atol=0)
            assert B.min() >= 0.
    # streams that are all cold have the same shifts (0) at every T_min_app
    rows = [('C1', 300., 420., 1.), ('C2', 310., 380., 2.)]
    t = targets('test_targeting_shift_cold', rows, 10.)
    utilities = t.at(0.).utility_targets()
    assert t.units_target(utilities) == t.units_target(t.utility_targets())

def test_h_utilities_keys_of_agents_serving_nothing():
    # a custom agent serves 10 kW at T_min_app = 20 K and nothing at 5 K
    # (the curves are 10 K apart): its ID keys h_utilities of area_target
    # and capital_cost_target at both once the agents the utilities were
    # priced with are passed in agents, as summary takes them from its
    # heating_agents and cooling_agents; without them, only where it serves
    t = targets('test_targeting_key_agents', [('H1', 450., 300., 1.),
                                             ('C1', 290., 440., 1.)], 10.)
    LP = agent('low_pressure_steam')
    oil = bst.UtilityAgent('test_targeting_key_oil', Water=1, T=600., P=1e7,
                           phase='g', thermo=bst.HeatUtility.thermo_water,
                           regeneration_price=.5)
    by_ID_ = {'test_targeting_key_oil': .3}
    by_agent = {oil: .3}
    served, idle = t.at(20.), t.at(5.)
    for at in (served, idle):
        utilities = at.utility_targets([LP, oil])
        area = at.area_target(utilities, h_utilities=by_agent)
        capital = at.capital_cost_target(utilities, h_utilities=by_agent)
        for agents in ([LP, oil], ['low_pressure_steam', oil], (oil,)):
            assert at.area_target(utilities, h_utilities=by_ID_,
                                  agents=agents) == area
            assert at.capital_cost_target(utilities, h_utilities=by_ID_,
                                          agents=agents) == capital
            # they change nothing else
            assert (at.area_target(utilities, agents=agents)
                    == at.area_target(utilities))
        summary = at.summary(heating_agents=[LP, oil], h_utilities=by_ID_)
        assert (summary['area'], summary['installed_cost']) == (
            area, capital['installed_cost'])
    utilities = served.utility_targets([LP, oil])
    assert 'test_targeting_key_oil' in [u.ID for u in utilities]
    assert (served.area_target(utilities, h_utilities=by_ID_)
            == served.area_target(utilities, h_utilities=by_agent)
            > served.area_target(utilities))
    assert idle.utility_targets([LP, oil]) == []
    message = ("h_utilities keys that name no agent of the utilities, of "
               "agents, or of biosteam's lists: 'test_targeting_key_oil' "
               r'\(key another agent by the UtilityAgent itself\)')
    for call in (idle.area_target, idle.capital_cost_target):
        with pytest.raises(ValueError, match=message):
            call([], h_utilities=by_ID_)
        with pytest.raises(ValueError, match=message):
            call([], h_utilities=by_ID_, agents=[LP])
    with pytest.raises(ValueError, match='of heating_agents or cooling_agents, or'):
        idle.summary(heating_agents=[LP], h_utilities=by_ID_)
    for agents, error, match in (
            ('low_pressure_steam', TypeError, 'agents must be a sequence'),
            (oil, TypeError, 'agents must be a sequence'),
            (['steam'], ValueError, "no agent 'steam' in bst.HeatUtility"),
            ([1], TypeError, 'agents must be UtilityAgent objects or their IDs')):
        for call in (idle.area_target, idle.capital_cost_target):
            with pytest.raises(error, match=match):
                call([], agents=agents)

def test_bath_independent_integration(quickstart):
    # reference A: the streams plus the four utilities
    t = targets('test_targeting_integration_A', REF_A, 10.)
    utilities = t.utility_targets()
    hot, cold = rows_members(REF_A)
    u_hot, u_cold = utility_members(utilities)
    expected = integrated_area(hot + u_hot, cold + u_cold)
    A = t.area_target(utilities)
    assert A == pytest.approx(expected, rel=1e-6)
    assert A == pytest.approx(24.144381021937, rel=1e-9)
    # KEMP with film coefficients per stream
    units = cp_units('test_targeting_integration_kemp', KEMP, K)
    t = targets_of(units, 10.)
    utilities = t.utility_targets()
    hot, cold = rows_members(KEMP, K, KEMP_H)
    u_hot, u_cold = utility_members(utilities)
    expected = integrated_area(hot + u_hot, cold + u_cold)
    A = t.area_target(utilities, h=KEMP_H)
    assert A == pytest.approx(expected, rel=1e-5)
    assert A == pytest.approx(56.139, rel=1e-5)
    assert t.area_target(utilities) == pytest.approx(59.6813, rel=1e-6)
    # KEMP with approach contributions: Bath on real temperatures with the
    # utilities allocated on the shifted ones
    t = targets_of(units, 10., approach_contributions=KEMP_C)
    utilities = t.utility_targets()
    hot, cold = rows_members(KEMP, K)
    u_hot, u_cold = utility_members(utilities)
    expected = integrated_area(hot + u_hot, cold + u_cold)
    A = t.area_target(utilities)
    assert A == pytest.approx(expected, rel=1e-6)
    assert A == pytest.approx(64.2819, rel=1e-6)
    # the quickstart at 5 K
    assert quickstart.area_target() == pytest.approx(6092.9, rel=1e-5)

def test_units_targets(quickstart):
    cases = [
        ('kemp', [(ID, T_in + K, T_out + K, CP) for ID, T_in, T_out, CP in KEMP], (4, 3)),
        ('ref_A', REF_A, (2, 3)),
        ('pair', PAIR, (0, 1)),
        ('threshold', [('H1', 400., 320., 1.), ('C1', 310., 350., 1.)], (0, 2)),
        ('cold_only', [('C1', 330., 440., 1.), ('C2', 300., 350., 2.)], (3, 0)),
        # low pressure steam is pinched at 407.189 K and touches both cold
        # streams on either side
        ('utility_pinch', [('H1', 400., 300., 2.), ('C1', 330., 440., 1.),
                           ('C2', 330., 440., 1.)], (4, 4)),
        # H2 and C2 balance: the network needs fewer units than the estimate
        ('balanced_subset', [('H2', 400., 350., 1.), ('C2', 340., 390., 1.),
                             ('H1', 325., 315., 1.)], (0, 2)),
    ]
    for name, rows, (above, below) in cases:
        t = targets('test_targeting_units_' + name, rows, 10.)
        assert t.units_target() == {'above': above, 'below': below,
                                    'total': above + below}, name
    t = targets('test_targeting_units_pinched', cases[5][1], 10.)
    LP = by_ID(t.utility_targets())['low_pressure_steam']
    assert (LP.duty / kW, LP.level) == (pytest.approx(34.378, abs=1e-9), 407.189)
    assert quickstart.units_target() == {'above': 5, 'below': 1, 'total': 6}
    # where the balanced curve stays zero, a stream across several pieces
    # counts once: a zero-duty stream given directly (a grid temperature in
    # the zero stretch) counts nowhere
    zero = cp_units('test_targeting_units_zero', [('Z', 350., 350., 1.)])[0]
    for name, rows in (('ref_A', REF_A), ('pair', PAIR)):
        t = targets('test_targeting_units_zero_' + name, rows, 10.)
        direct = PinchTargets(t.streams_inlet + zero.ins, t.streams_quenched + zero.outs,
                              [*t.is_hot, True], 10.)
        assert direct.table.Ts.size == t.table.Ts.size + 1
        assert direct.units_target() == t.units_target(), name
    # and two balanced pairs in one zero stretch are two units
    rows = [('H1', 400., 350., 1.), ('C1', 340., 390., 1.),
            ('H2', 340., 300., 1.), ('C2', 290., 330., 1.)]
    t = targets('test_targeting_units_two_pairs', rows, 10.)
    assert (t.Q_hot, t.Q_cold) == (0., 0.)
    assert t.units_target() == {'above': 0, 'below': 2, 'total': 2}

def test_exchanger_costs_match_biosteam(kemp_hxn):
    units, HXN = kemp_hxn
    seen = set()
    for hx in HXN.new_HXs + HXN.new_HX_utils:
        design = hx.design_results
        if 'Area' not in design: continue
        purchase, installed, kind = _exchanger_costs(
            design['Area'], design['Operating pressure'] * 101325 / 14.7)
        assert list(hx.purchase_costs) == [kind]
        assert purchase == pytest.approx(hx.purchase_cost, rel=1e-12)
        assert installed == pytest.approx(hx.installed_cost, rel=1e-12)
        seen.add(kind)
    assert seen == {'Double pipe', 'Floating head'}
    assert _exchanger_costs(math.inf)[:2] == (math.inf, math.inf)
    assert _exchanger_costs(1e300) == (math.inf, math.inf, None) # overflow
    assert all(math.isnan(x) for x in _exchanger_costs(math.nan)[:2])
    # a type and a material of biosteam's lists
    p, i, kind = _exchanger_costs(500., heat_exchanger_type='U tube',
                                  material='Stainless steel/stainless steel')
    assert kind == 'U tube' and p < _exchanger_costs(500., material='Stainless steel/stainless steel')[0]
    with pytest.raises(ValueError, match='heat_exchanger_type must be one of'):
        _exchanger_costs(500., heat_exchanger_type='Furnace')
    with pytest.raises(ValueError, match='material must be one of'):
        _exchanger_costs(500., material='steel')

@pytest.mark.parametrize('A, P_psi, kind, material', [
    (1., 14.7, 'Floating head', 'Carbon steel/carbon steel'), # F_l < 1
    (2.1718, 150., 'Fixed head', 'Carbon steel/carbon steel'),
    (149.999, 600., 'Floating head', 'Stainless steel/stainless steel'),
    (150., 600., 'U tube', 'Stainless steel/stainless steel'),
    (150., 14.7, 'Floating head', 'Carbon steel/carbon steel'),
    (2000., 150., 'Fixed head', 'Carbon steel/brass'),
    (5000., 600., 'Kettle vaporizer', 'Monel/Monel'),
    (1e4, 14.7, 'Double pipe', 'Titanium/titanium')])
def test_exchanger_costs_match_biosteam_design(A, P_psi, kind, material):
    # biosteam's own costing of an exchanger with these design results
    with bst.Flowsheet('test_targeting_costs'):
        hx = bst.HXprocess('test_targeting_costs_hx', thermo=bst.HeatUtility.thermo_water,
                           heat_exchanger_type=kind, material=material)
        hx.isfurnace = False
        hx.design_results.update({'Area': A, 'Total tube length': 20,
                                  'Operating pressure': P_psi})
        hx._cost()
        hx._load_costs()
    purchase, installed, kind = _exchanger_costs(A, P_psi * 101325 / 14.7, kind, material)
    assert list(hx.purchase_costs) == [kind]
    assert purchase == pytest.approx(hx.purchase_cost, rel=1e-12)
    assert installed == pytest.approx(hx.installed_cost, rel=1e-12)

def test_lmtd_nearly_equal():
    from decimal import Decimal, localcontext
    d2 = np.array([10., 10., 10., 10., 10., 10., 10., 1e-3, 7.])
    d1 = d2 * np.array([1., 1. + 3e-12, 1. + 1e-10, 1. - 1e-7, 1. + 1e-3, 1.4, .6,
                        1e6, 1e-6])
    with localcontext() as context:
        context.prec = 60
        exact = [float(a) if a == b else float((a - b) / (a / b).ln())
                 for a, b in zip(map(Decimal, d1), map(Decimal, d2))]
    assert_allclose(_lmtd(d1, d2), exact, rtol=4e-16, atol=0)
    assert_allclose(_lmtd(d2, d1), exact, rtol=4e-16, atol=0)

def test_capital_target_formula():
    from biosteam.units.heat_exchange import compute_furnace_purchase_cost
    t = targets('test_targeting_capital', REF_A, 10.)
    utilities = t.utility_targets()
    capital = t.capital_cost_target(utilities)
    N = t.units_target(utilities)['total']
    A = t.area_target(utilities)
    assert capital['area'] == A and capital['N_shells'] == N == 5
    # five equal double pipes of 52 ft2 cost less to install than the one
    # floating head that the 260 ft2 fill, with four shells of no area
    p, i, kind = _exchanger_costs(A * 10.763 / N)
    assert kind == 'Double pipe' and A * 10.763 == pytest.approx(259.866, abs=1e-3)
    p1, i1, kind1 = _exchanger_costs(A * 10.763)
    p0, i0, _ = _exchanger_costs(0.)
    assert p0 == 0. and i0 == pytest.approx(1304.568, abs=1e-3)
    assert N * i < i1 + 4 * i0
    assert capital['N_area_shells'] == 1 and capital['shell_area'] == A
    assert (capital['purchase_cost'], capital['installed_cost'], capital['type']) == (
        p1 + 4 * p0, i1 + 4 * i0, 'Floating head')
    assert capital['furnace_duty'] == 0.
    # a higher pressure costs more
    assert t.capital_cost_target(utilities, P=20e5)['installed_cost'] > capital['installed_cost']
    assert t.capital_cost_target(utilities, P=np.float64(101325))['installed_cost'] == (
        capital['installed_cost'])
    finite = 'P must be a finite number'
    for P, message in ((math.nan, finite), (math.inf, finite), (True, finite),
                       ('2 bar', finite), (0., 'P must be > 0'), (-1e6, 'P must be > 0')):
        with pytest.raises(ValueError, match=message):
            t.capital_cost_target(utilities, P=P)
        with pytest.raises(ValueError, match=message):
            t.summary(P=P)
        with pytest.raises(ValueError, match=message):
            _exchanger_costs(500., P)
    # the furnace: one for all fuel, costed on the utility duty
    t = targets('test_targeting_capital_furnace', FURNACE, 10.)
    utilities = t.utility_targets()
    assert_allclose([u.duty / kW for u in utilities[:4]], [17.189, 42.581, 54.221, 16.009],
                    atol=1e-9)
    fuel = utilities[3]
    cost, _, T_flue = fresh_price(fuel.duty, fuel.T_in, fuel.T_out, fuel.agent)
    assert fuel.ID == 'natural_gas' and fuel.T_in == pytest.approx(503.991, abs=1e-9)
    assert fuel.T_utility_out == pytest.approx(T_flue, rel=1e-12)
    assert fuel.cost == pytest.approx(cost, rel=1e-12)
    capital = t.capital_cost_target(utilities)
    N = t.units_target(utilities)['total']
    assert capital['furnace_duty'] == fuel.utility_duty
    assert capital['N_shells'] == N - 1 == 6
    A = t.area_target(utilities)
    # 336 ft2: six equal double pipes, or the two floating heads they fill
    # and four shells of no area, which cost more
    assert int(A * 10.763 // 150) == 2 == capital['N_area_shells']
    assert capital['shell_area'] == A / 2 and capital['type'] == 'Floating head'
    p, i, _ = _exchanger_costs(A * 10.763 / 2)
    assert 2 * i + 4 * i0 > 6 * _exchanger_costs(A * 10.763 / 6)[1]
    C_b = compute_furnace_purchase_cost(fuel.utility_duty * 0.947817, bst.CE)
    assert capital['installed_cost'] == pytest.approx(2 * i + 4 * i0 + C_b * 2.19, rel=1e-12)
    assert capital['purchase_cost'] == pytest.approx(2 * p + C_b, rel=1e-12)
    summary = t.summary()
    assert summary['utility_cost'] == pytest.approx(sum(u.cost for u in utilities), rel=1e-12)
    assert summary['installed_cost'] == capital['installed_cost']
    # a zero minimum approach temperature: no driving force at the pinch
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        zero = t.at(0.).summary()
    assert any('non-positive driving force' in str(w.message) for w in caught)
    assert zero['area'] == zero['installed_cost'] == zero['TAC'] == math.inf
    assert zero['Q_hot'] < t.Q_hot
    with pytest.raises(ValueError, match='heat_exchanger_type must be one of'):
        t.capital_cost_target(utilities, heat_exchanger_type='shell')

def test_capital_target_split():
    # the equal division, unless it puts the shells below 150 ft2 where the
    # area fills k = A // 150 ft2 shell and tubes, which with the other
    # shells of no area cost more: so a unit added always adds cost
    from hensmith.targeting import _shell_split
    p0, i0, _ = _exchanger_costs(0.)
    for M in range(1, 12):
        for A_ft2 in np.geomspace(1., 5000., 157):
            A = A_ft2 / 10.763
            p, i, k, kind = _shell_split(A, M)
            pe, ie, kinde = _exchanger_costs(A_ft2 / M)
            if A_ft2 / M >= 150. or A_ft2 < 150.:
                assert k == M and kind == kinde
                assert (p, i) == pytest.approx((M * pe, M * ie), rel=1e-12)
            else:
                ks = int(A_ft2 // 150.)
                pk, ik, kindk = _exchanger_costs(A_ft2 / ks)
                filled = ks * ik + (M - ks) * i0
                assert i == pytest.approx(max(M * ie, filled), rel=1e-12)
                if filled > M * ie:
                    assert (k, kind) == (ks, kindk) and kind != 'Double pipe'
                    assert p == pytest.approx(ks * pk + (M - ks) * p0, rel=1e-12)
                else:
                    assert (k, kind) == (M, 'Double pipe')
            assert _shell_split(A, M + 1)[1] > i
            assert _shell_split(A * 1.001, M)[1] >= i
    assert _shell_split(math.inf, 3)[1:] == (math.inf, 3, None)
    nan = _shell_split(math.nan, 3)
    assert math.isnan(nan[1]) and nan[2:] == (3, None)

def test_capital_target_keeps_shells():
    # KEMP: with no hot utility up to 5.554 K, four floating heads of 202
    # ft2; a few watts of steam at 5.560 K add three units, and an equal
    # division would put the same area in seven double pipes for a fifth of
    # the cost. The target keeps the shell and tubes the area fills
    t = targets_of(cp_units('test_targeting_keeps_shells', KEMP, K), 10.)
    before, after = t.at(5.554).summary(), t.at(5.56).summary()
    assert (before['N_units'], after['N_units']) == (4, 7)
    assert before['Q_hot'] == 0. < after['Q_hot'] < 0.1 * 3600
    assert after['area'] == pytest.approx(before['area'], rel=1e-3)
    assert 7 * _exchanger_costs(after['area'] * 10.763 / 7)[1] < 0.25 * before['installed_cost']
    assert (before['N_area_shells'], before['shell_type']) == (4, 'Floating head')
    assert (after['N_area_shells'], after['shell_type']) == (5, 'Floating head')
    assert after['installed_cost'] > before['installed_cost']
    assert after['TAC'] > before['TAC']
    # so the least TAC is not where the steam appears: past a step of one
    # shell, not of a factor of five
    sweep = supertarget(t)
    assert sweep.T_min_app > 10. and not sweep.at_bound
    i = sweep.records.index(sweep.optimum)
    below = sweep.records[i - 1]
    assert below['N_area_shells'] == sweep.optimum['N_area_shells'] + 1
    assert below['TAC'] < 1.3 * sweep.optimum['TAC']
    # the pair of supertarget's example: one floating head of 215 ft2 at
    # 9.9 K, kept with the two utility units of 10.05 K
    t = targets('test_targeting_keeps_shells_pair', PAIR, 10.)
    before, after = t.at(9.9).summary(), t.at(10.05).summary()
    assert (before['N_units'], after['N_units']) == (1, 3)
    assert before['installed_cost'] == _exchanger_costs(20. * 10.763)[1]
    assert (after['N_area_shells'], after['shell_type']) == (1, 'Floating head')
    assert after['installed_cost'] == pytest.approx(
        _exchanger_costs(after['area'] * 10.763)[1] + 2 * _exchanger_costs(0.)[1], rel=1e-12)
    assert after['installed_cost'] > before['installed_cost']

def test_crf_and_tea():
    from biosteam._tea import solve_payment
    assert _economics(.1, 10)[0] == solve_payment(1., .1, 10)
    assert _economics() == (pytest.approx(0.16275, abs=1e-5), 8000.)
    assert _economics(0., 10) == (0.1, 8000.)
    tea = types.SimpleNamespace(IRR=.08, duration=(2020, 2040), operating_hours=7920)
    assert _economics(tea=tea) == (solve_payment(1., .08, 20), 7920.)
    assert _economics(.05, 5, 100., tea) == (solve_payment(1., .05, 5), 100.)
    tea.operating_hours = None
    assert _economics(tea=tea)[1] == 8000.
    for kwargs, message in ((dict(years=0), 'years must be > 0'),
                            (dict(operating_hours=-1.), 'operating_hours must be >= 0'),
                            (dict(interest=-1.), 'interest must be > -1'),
                            (dict(interest=math.nan), 'interest must be a finite number'),
                            (dict(years=True), 'years must be a finite number')):
        with pytest.raises(ValueError, match=message):
            _economics(**kwargs)
    # the total annualized cost of the summary
    t = targets('test_targeting_tea', REF_A, 10.)
    tea.operating_hours = 7920
    summary = t.summary(tea=tea, interest=.12)
    crf = solve_payment(1., .12, 20)
    assert summary['annualized_capital_cost'] == crf * summary['installed_cost']
    assert summary['operating_cost'] == 7920 * summary['utility_cost']
    assert summary['TAC'] == summary['annualized_capital_cost'] + summary['operating_cost']
    with pytest.raises(TypeError, match="unexpected options: 'dT'"):
        t.summary(dT=5.)
    with pytest.raises(ValueError, match='years must be > 0'):
        t.summary(years=-1)

def test_T_min_app_validated(kemp_hxn):
    # supertarget's rule everywhere: finite and >= 0 (> 0 with approach
    # contributions), before any target is computed
    t = targets('test_targeting_T_min_app', REF_A, 10.)
    units, HXN = kemp_hxn
    for x, message in ((math.nan, 'a finite number'), (math.inf, 'a finite number'),
                       (-10., '>= 0 K'), ('5', 'a finite number'),
                       (True, 'a finite number')):
        for build in (lambda: PinchTargets(t.streams_inlet, t.streams_quenched,
                                           t.is_hot, x, curves=t.curves),
                      lambda: PinchTargets.from_heat_utilities(t.heat_utilities, x),
                      lambda: t.at(x), lambda: HXN.targets(x)):
            with pytest.raises(ValueError, match=f'T_min_app must be {message}'):
                build()
    # 0 K is the limit (an infinite area); with contributions it is not allowed
    assert t.at(0.).Q_hot == pytest.approx(40. * 3600., rel=1e-9)
    with pytest.raises(ValueError, match='T_min_app must be finite and > 0'):
        PinchTargets(t.streams_inlet, t.streams_quenched, t.is_hot, 0., [1., None])
    # the system's sums by agent belong to no exchanger
    with pytest.raises(ValueError, match=r'must belong to a heat exchanger \(hu.unit\)'
                                         r'.*heat_exchanger_utilities_from_units'):
        PinchTargets.from_heat_utilities(HXN.system.heat_utilities, 10.)

class HeatedMixer(bst.Unit):
    """Two feeds mixed and heated to 360 K by a heat utility of its own
    (``add_heat_utility``, so ``hxn_ok`` False): its first inlet and outlet
    are not the stream it heats."""
    _N_ins = 2
    _N_outs = 1

    def _run(self):
        self.outs[0].mix_from(self.ins)
        self.outs[0].T = 360.

    def _design(self):
        self.add_heat_utility(self.outs[0].H - sum([i.H for i in self.ins]),
                              min([i.T for i in self.ins]), self.outs[0].T)

def test_from_heat_utilities_takes_exchangers():
    # a heat utility that is not a heat exchanger's (hxn_ok False) is
    # refused, whatever its unit's first inlet and outlet: here they would
    # be one feed of two and the mix, 30 % off the duty. biosteam's
    # selection leaves it out, as the facility does, and gives the facility's
    # targets.
    test_hxn_targets.setup('test_targeting_non_exchanger')
    M = HeatedMixer('M', ins=[bst.Stream('M_water', Water=500., T=300.),
                              bst.Stream('M_ethanol', Ethanol=200., T=340.)])
    H = bst.HXutility('H', ins=M-0, T=310., rigorous=False)
    M.simulate(); H.simulate()
    C = test_hxn_targets.utility_hx('C', 300., 101325., 'l', 340., Water=200.)
    units = [M, H, C]
    hus = [hu for u in units for hu in u.heat_utilities]
    assert [(hu.unit, hu.hxn_ok) for hu in hus] == [(M, False), (H, True), (C, True)]
    mixer = hus[0].unit_duty
    assert abs(M.outs[0].H - M.ins[0].H - mixer) > 0.3 * mixer
    message = (r"must be a heat exchanger's \(hu.hxn_ok\), not those of 'M',"
               r".*heat_exchanger_utilities_from_units\(sys.units\)")
    for given in (hus, hus[::-1]):
        with pytest.raises(ValueError, match=message):
            PinchTargets.from_heat_utilities(given, 10.)
    selected = bst.process_tools.heat_exchanger_utilities_from_units(units)
    assert [hu.unit for hu in selected] == [H, C]
    t = PinchTargets.from_heat_utilities(sorted(selected, key=lambda hu: hu.duty), 10.)
    # a heat utility given twice (more often than its unit lists it) would
    # count its stream twice
    for given in (selected + selected[:1], selected[:1] + selected):
        with pytest.raises(ValueError, match=r"the heat utilities of 'H' \(2 given, 1 "
                                             r"listed\) are given more often than "
                                             r"their units.*heat_exchanger_utilities"):
            PinchTargets.from_heat_utilities(given, 10.)
    HXN = HeatExchangerNetwork('HXN', T_min_app=10., units=units)
    facility = HXN.targets()
    assert facility.labels == t.labels == ['C', 'H']
    assert (facility.Q_hot, facility.Q_cold) == (t.Q_hot, t.Q_cold)
    # a non-exchanger heat utility without duty is dropped, as any is, once
    # its unit holds it (one that it does not hold raises, see
    # test_from_heat_utilities_of_a_former_selection)
    idle = bst.HeatUtility(unit=M)
    assert not idle.hxn_ok and idle.duty == 0.
    with pytest.raises(ValueError, match=r"the heat utilities of 'M' are not \(or no "
                                         r"longer\) among their units' heat_utilities"):
        PinchTargets.from_heat_utilities([idle, *selected], 10.)
    M.heat_utilities.append(idle)
    same = PinchTargets.from_heat_utilities(
        [idle, *sorted(selected, key=lambda hu: hu.duty)], 10.)
    assert same.labels == t.labels and (same.Q_hot, same.Q_cold) == (t.Q_hot, t.Q_cold)

class Fermentation(bst.AbstractStirredTankReactor):
    """biosteam's own example of a stirred-tank reactor (the
    ContinuousFermentation of its docstring): in parallel, ``parallel['self']``
    reactors, each with a recirculation cooler (its auxiliary
    ``heat_exchanger``, hxn_ok) at 1/N of the duty. Its temperature,
    pressure and residence time are given at construction
    (`FERMENTATION`): biosteam replaced the ``T_default`` class attributes
    of that example with design inputs, and both take them as arguments."""
    _N_ins = 1
    _N_outs = 2

    def _run(self):
        vent, effluent = self.outs
        effluent.mix_from(self.ins, energy_balance=False)
        self.reactions(effluent)
        effluent.T = vent.T = self.T
        effluent.P = vent.P = self.P
        vent.phase = 'g'
        vent.empty()
        vent.receive_vent(effluent, energy_balance=False)

#: T [K], P [Pa] and tau [hr] of `Fermentation` (those of biosteam's example).
FERMENTATION = dict(T=32. + 273.15, P=101325., tau=8.)

def test_from_heat_utilities_of_units_in_parallel():
    # biosteam lists the heat utility of a unit in parallel once per unit in
    # its owner's heat_utilities, and so in its selection: the synthesis
    # takes it as a stream per reactor, and so do the targets of the
    # selection and those of a facility before any simulation (which take
    # the selection), equal to the facility's after its simulation
    import thermosteam as tmo
    glucose = tmo.Chemical('Glucose', phase='l', default=True)
    test_hxn_targets.setup('test_targeting_parallel', ['Water', 'Ethanol', 'CO2', glucose])
    feed = bst.Stream('feed', Water=6000., Glucose=300., T=340.)
    C0 = bst.HXutility('C0', ins=feed, T=305.15)
    R1 = Fermentation('R1', ins=C0-0, outs=('vent', 'beer'),
                      reactions=bst.ReactionSystem(
                          bst.Reaction('Glucose -> 2Ethanol + 2CO2', 'Glucose', 0.9),
                          basis='mol'),
                      **FERMENTATION)
    H1 = bst.HXutility('H1', ins=R1-1, T=360.)
    units = [C0, R1, H1]
    plain = bst.System.from_units('plain', units=units)
    plain.simulate()
    N = R1.parallel['self']
    hu = R1.heat_exchanger.heat_utilities[0]
    assert N > 1 and hu.hxn_ok and hu.duty < 0.
    assert [h is hu for h in R1.heat_utilities] == [True] * N
    selected = bst.process_tools.heat_exchanger_utilities_from_units(units)
    assert sum(h is hu for h in selected) == N
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        t = PinchTargets.from_heat_utilities(sorted(selected, key=lambda h: h.duty), 10.,
                                             key_units=units)
        preview = HeatExchangerNetwork('preview', T_min_app=10., units=units).targets()
    assert t.labels.count('R1 - heat_exchanger') == N
    assert preview.labels == t.labels
    assert (preview.Q_hot, preview.Q_cold) == (t.Q_hot, t.Q_cold)
    # each reactor's cooling counts: the reactor's whole duty, N times one
    # recirculation cooler's
    dH = R1.heat_exchanger.outs[0].H - R1.heat_exchanger.ins[0].H
    alone = PinchTargets.from_heat_utilities([h for h in selected if h is not hu], 10.)
    assert t.Q_cold - alone.Q_cold == pytest.approx(-N * dH, rel=1e-6)
    # the heat utility given more often than the reactor lists it: a unit
    # and its auxiliary unit both selected
    overlapping = bst.process_tools.heat_exchanger_utilities_from_units(
        [*units, R1.heat_exchanger])
    with pytest.raises(ValueError, match=r"the heat utilities of 'R1 - heat_exchanger' "
                                         rf"\({N + 1} given, {N} listed\)"):
        PinchTargets.from_heat_utilities(overlapping, 10., key_units=units)
    # the auxiliary unit alone: its own single heat utility, one stream
    single = PinchTargets.from_heat_utilities(R1.heat_exchanger.heat_utilities, 10.)
    assert single.labels == ['R1 - heat_exchanger']
    # the facility's synthesis takes them alike
    sys, HXN = simulate_HXN(units, 10., name='sys_parallel')
    facility = HXN.targets()
    assert facility.labels == preview.labels
    assert (facility.Q_hot, facility.Q_cold) == (preview.Q_hot, preview.Q_cold)
    info = HXN.synthesis_info
    assert (info['Q_hot_target'], info['Q_cold_target']) == (t.Q_hot, t.Q_cold)

def test_facility_units_in_parallel_whose_number_changes():
    # a fermentor sets its number of reactors in parallel by its volume, so
    # a feed change changes the number of streams of its recirculation
    # cooler. With cache_network, the network is reused while that number
    # stays (on the cooler of the process now: biosteam builds a stirred
    # tank's auxiliaries anew at every simulation) and synthesized again for
    # a new number (it was reused for the former one, its loads those of the
    # former number of reactors, while only the set of exchangers was
    # compared)
    import thermosteam as tmo
    glucose = tmo.Chemical('Glucose', phase='l', default=True)
    test_hxn_targets.setup('test_targeting_parallel_changed',
                           ['Water', 'Ethanol', 'CO2', glucose])
    feed = bst.Stream('feed', Water=6000., Glucose=300., T=340.)
    C0 = bst.HXutility('C0', ins=feed, T=305.15)
    R1 = Fermentation('R1', ins=C0-0, outs=('vent', 'beer'),
                      reactions=bst.ReactionSystem(
                          bst.Reaction('Glucose -> 2Ethanol + 2CO2', 'Glucose', 0.9),
                          basis='mol'),
                      **FERMENTATION)
    H1 = bst.HXutility('H1', ins=R1-1, T=360.)
    C2 = bst.HXutility('C2', ins=bst.Stream('cold', Water=3000., T=290.), T=320.)
    units = [C0, R1, H1, C2]
    # thermosteam warns that CO2 has no groups in its activity model once
    # per set of chemicals: here, not wherever the order of the tests has
    # these chemicals flashed first
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning,
                                message='.*CO2 has no defined .* groups')
        for unit in units: unit.simulate()
    sys, HXN = simulate_HXN(units, 5., name='sys_parallel_changed',
                            cache_network=True)
    # of the cooler R1 holds now
    count = lambda: HXN.original_heat_exchangers.count(R1.heat_exchanger)
    N = R1.parallel['self']
    assert N > 2 and count() == N
    # the same number of reactors: the cached network is reused, and the
    # targets and the report are of the process now
    network = HXN.HXN_sys
    feed.F_mol *= 1.000001
    simulate_strictly(sys)
    assert R1.parallel['self'] == N and HXN.HXN_sys is network
    assert count() == N
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        assert HXN.targets().labels.count('R1 - heat_exchanger') == N
        network_report(HXN)
    # fewer reactors: synthesized again, as a facility without the cache
    feed.F_mol *= 0.4
    simulate_strictly(sys)
    N = R1.parallel['self']
    assert HXN.HXN_sys is not network and count() == N
    cached = (HXN.actual_heat_util_load, HXN.actual_cool_util_load,
              HXN.installed_costs['Heat exchangers'])
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        targets = HXN.targets()
        network_report(HXN)
    assert targets.labels.count('R1 - heat_exchanger') == N
    HXN.cache_network = False
    simulate_strictly(sys)
    assert (HXN.actual_heat_util_load, HXN.actual_cool_util_load,
            HXN.installed_costs['Heat exchangers']) == cached
    assert HXN.targets().summary() == targets.summary()

class CooledTrains(bst.Unit):
    """A feed cooled to `T` [K] in ``parallel['self']`` trains, one per
    `capacity` [kmol/hr] of feed, each with a cooler at 1/N of the flow: its
    auxiliary ``heat_exchanger`` (hxn_ok), built once and kept (a stirred
    tank builds its own anew at every simulation)."""
    _N_ins = 1
    _N_outs = 1
    auxiliary_unit_names = ('heat_exchanger',)

    def _init(self, T, capacity):
        self.T = T
        self.capacity = capacity
        self.auxiliary('heat_exchanger', bst.HXutility, rigorous=False).T = T

    def _run(self):
        self.outs[0].copy_like(self.ins[0])
        self.outs[0].T = self.T

    def _design(self):
        self.parallel['self'] = N = math.ceil(self.ins[0].F_mol / self.capacity)
        cooler = self.heat_exchanger
        cooler.ins[0].copy_like(self.ins[0])
        cooler.ins[0].scale(1. / N)
        cooler.simulate()

    def _cost(self): pass

def test_facility_units_in_parallel_simulated_alone():
    # a unit in parallel that keeps its exchanger, simulated alone after a
    # change of its number: the facility's streams stay one per unit of its
    # last simulation, which its targets warn of and its report refuses
    # until the system is simulated (with cache_network, a new network: the
    # exchanger is the same, the number of its streams is not)
    test_hxn_targets.setup('test_targeting_parallel_alone')
    feed = bst.Stream('feed', Water=500., units='kmol/hr', T=360.)
    T1 = CooledTrains('T1', ins=feed, T=310., capacity=120.)
    cold = bst.Stream('cold', Water=300., units='kmol/hr', T=290.)
    H1 = bst.HXutility('H1', ins=cold, T=340., rigorous=False)
    units = [T1, H1]
    sys, HXN = simulate_HXN(units, 5., name='sys_parallel_alone',
                            cache_network=True)
    cooler = T1.heat_exchanger
    count = lambda: HXN.original_heat_exchangers.count(cooler)
    N = T1.parallel['self']
    assert N == 5 and count() == N
    network = HXN.HXN_sys
    feed.F_mol *= 1.6
    for unit in units: unit.simulate()
    assert T1.heat_exchanger is cooler and T1.parallel['self'] == 7
    message = (rf"'T1 - heat_exchanger' {N} times, listed 7 times now "
               r"\(Unit.parallel changed since, its unit simulated alone\?\): "
               "simulate the system")
    with pytest.warns(RuntimeWarning, match='the targets of HXN take a stream '
                      'per heat utility .*: ' + message):
        targets = HXN.targets()
    assert targets.labels.count('T1 - heat_exchanger') == N
    for args in ((HXN,), (HXN, targets)):
        with pytest.raises(ValueError, match='the network of HXN has a stream '
                           'per heat utility .*: ' + message):
            network_report(*args)
    # simulated again: one stream per unit now, and no warning
    simulate_strictly(sys)
    assert T1.heat_exchanger is cooler and count() == 7
    assert HXN.HXN_sys is not network
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        assert HXN.targets().labels.count('T1 - heat_exchanger') == 7
        network_report(HXN)

@pytest.mark.parametrize('contributions', [
    None, {'K1': 2., ('U', 'heat_exchangers[0]'): 3.}])
def test_cache_reuses_the_network_on_rebuilt_auxiliaries(contributions):
    # biosteam.HXutilities builds its exchangers anew at every simulation
    # and a MultistageCompressor its stages whenever pr changes: with
    # cache_network, the exchanger of the same ID under owners of the same
    # IDs takes the place of the one it replaced, the network is reused,
    # and the facility's exchangers (so its targets and report) are those
    # of the process now
    name = f'test_targeting_cache_rebuilt_{contributions is not None:d}'
    test_hxn_targets.setup(name, ['Water', 'Methane'])
    water = bst.Stream('water', Water=100., units='kmol/hr', T=300., P=5e6)
    U = hx_utilities('U', water, 500.)
    gas = bst.Stream('gas', Methane=100., units='kmol/hr', T=300.,
                     P=101325., phase='g')
    K1 = bst.MultistageCompressor('K1', ins=gas, pr=2., n_stages=3, eta=0.7)
    hot = bst.Stream('hot', Water=150., units='kmol/hr', T=450., P=5e6)
    C1 = bst.HXutility('C1', ins=hot, T=320., rigorous=False)
    sys, HXN = simulate_HXN([U, K1, C1], 5., name=name, cache_network=True,
                            approach_contributions=contributions)
    network = HXN.HXN_sys
    assert HXN.new_HXs # observed: a network with process exchangers
    former = list(HXN.original_heat_exchangers)
    IDs = [hx.ID for hx in former]
    assert sorted(IDs) == ['C1', 'K1_H1', 'K1_H2', 'K1_H3',
                           'heat_exchangers[0]', 'heat_exchangers[1]',
                           'heat_exchangers[2]']
    labels = HXN.targets().labels
    water.F_mol *= 1.01
    K1.pr = 2.05
    simulate_strictly(sys)
    now = HXN.original_heat_exchangers
    assert set(now) == {*U.heat_exchangers, *K1.hxs, C1}
    assert [hx for hx in now if hx in former] == [C1] # the others are new
    assert HXN.HXN_sys is network, 'cached network was not used'
    assert [hx.ID for hx in now] == IDs # each in its stream's place
    assert [hu.unit for hu in HXN.original_heat_utils] == now
    assert abs(HXN.energy_balance_percent_error) < 1e-6
    assert HXN.actual_heat_util_load < HXN.original_heat_util_load
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        assert HXN.targets().labels == labels
        network_report(HXN)
    # the new stages are K1's for the facility, as the former were: rebuilt
    # again by K1 alone, they are still labeled by it
    K1.pr = 2.1
    K1.simulate()
    with pytest.warns(RuntimeWarning, match='the targets of HXN are of the '
                      r'former state of K1 - K1_H\d'):
        HXN.targets()
    simulate_strictly(sys)
    assert HXN.HXN_sys is network
    assert set(HXN.original_heat_exchangers) == {*U.heat_exchangers, *K1.hxs, C1}
    if contributions is not None:
        # in the same places, with another contribution: a new network
        HXN.approach_contributions = {**contributions, 'K1': 3.}
        simulate_strictly(sys)
        assert HXN.HXN_sys is not network
        network = HXN.HXN_sys
        simulate_strictly(sys)
        assert HXN.HXN_sys is network
    # another number of exchangers (U needs fewer agents): a new network
    U.T = 400.
    simulate_strictly(sys)
    assert len(U.heat_exchangers) < 3 and HXN.HXN_sys is not network
    assert set(HXN.original_heat_exchangers) == {*U.heat_exchangers, *K1.hxs, C1}

class TwinHeaters(bst.Unit):
    """A feed heated to `T` [K] in two steps by heaters built anew at every
    simulation, both with the ID '' (as `biosteam.EnzymeTreatment` names its
    heater) and without an owner: nothing tells which took the place of
    which."""
    _N_ins = 1
    _N_outs = 1
    auxiliary_unit_names = ('first', 'second')

    def _init(self, T):
        self.T = T

    def _run(self):
        self.outs[0].copy_like(self.ins[0])
        self.outs[0].T = self.T

    def _design(self):
        feed = self.ins[0]
        self.first = first = bst.HXutility(
            None, ins=feed.copy(), T=0.5 * (feed.T + self.T), rigorous=False,
            thermo=self.thermo)
        first.simulate()
        self.second = second = bst.HXutility(
            None, ins=first.outs[0].copy(), T=self.T, rigorous=False,
            thermo=self.thermo)
        second.simulate()

    def _cost(self): pass

def test_cache_synthesizes_again_where_rebuilt_auxiliaries_share_a_place():
    # two exchangers of the same ID under the same owner, rebuilt at every
    # simulation: none can be taken for the one it replaced, so the network
    # is synthesized again (without a warning), as without the cache
    test_hxn_targets.setup('test_targeting_cache_twins')
    feed = bst.Stream('feed', Water=100., units='kmol/hr', T=300.)
    W1 = TwinHeaters('W1', ins=feed, T=360.)
    hot = bst.Stream('hot', Water=150., units='kmol/hr', T=365.)
    C1 = bst.HXutility('C1', ins=hot, T=320., rigorous=False)
    sys, HXN = simulate_HXN([W1, C1], 5., name='sys_cache_twins',
                            cache_network=True)
    twins = [W1.first, W1.second]
    assert [hx.ID for hx in twins] == ['', '']
    assert set(HXN.original_heat_exchangers) == {*twins, C1}
    assert HXN.new_HXs
    network = HXN.HXN_sys
    cached = (HXN.actual_heat_util_load, HXN.actual_cool_util_load)
    simulate_strictly(sys)
    assert not {W1.first, W1.second} & set(twins)
    assert HXN.HXN_sys is not network
    assert set(HXN.original_heat_exchangers) == {W1.first, W1.second, C1}
    assert (HXN.actual_heat_util_load, HXN.actual_cool_util_load) == cached

def test_from_heat_utilities_reversed_stream():
    # a feed set hotter than its heater's outlet since the heater was
    # simulated: the stream from the inlet now to the outlet as last
    # simulated is cooled, against its heat utility, which heats. The error
    # says so in terms of the heat utility (not of is_hot, which the caller
    # never gave); the warning of a changed flow comes before it
    test_hxn_targets.setup('test_targeting_reversed')
    a = bst.Stream('a', Water=100., T=300.)
    H1 = bst.HXutility('H1', ins=a, T=350.)
    C1 = test_hxn_targets.utility_hx('C1', 370., 101325., 'l', 310., Water=100.)
    H1.simulate()
    hus = [H1.heat_utilities[0], C1.heat_utilities[0]]
    a.T = 360.
    message = (r"the heat utility of 'H1' heats \(hu.duty = \+\d+ kJ/hr\), but its "
               r"stream, from its unit's inlet now to its outlet as last simulated, "
               r"is cooled \(-\d+(\.\d+)? kJ/hr\): its inlet has changed since its "
               r"unit was simulated")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match=message) as error:
            PinchTargets.from_heat_utilities(hus, 10.)
    assert 'is_hot' not in str(error.value)
    assert str(error.value).endswith('simulate the system (or its units) first, '
                                     'converging any recycle more tightly, then '
                                     'select the heat utilities again')
    assert not [x for x in w if 'differ in flow' in str(x.message)]
    a.imol['Water'] = 120.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match=message):
            PinchTargets.from_heat_utilities(hus, 10.)
    assert [str(x.message)[:43] for x in w if 'differ in flow' in str(x.message)] == [
        "the inlet and outlet of 'H1' differ in flow"]
    # simulated again: a cooler now
    H1.simulate()
    t = PinchTargets.from_heat_utilities([H1.heat_utilities[0], hus[1]], 10.)
    assert t.labels == ['H1', 'C1'] and list(t.is_hot) == [True, True]

def test_from_heat_utilities_of_a_former_selection():
    # biosteam gives a unit new heat utilities each time it is simulated,
    # emptying the former ones (no duty): a selection kept from before is
    # refused, naming the units simulated since, rather than leaving their
    # streams out as zero-duty ones (the cold utility target 60 % off here)
    # or, once the whole system is simulated, finding no stream at all. The
    # warning of a changed inlet, which comes first, says to select them
    # again after simulating; a selection made after a simulation is right
    name = 'test_targeting_former_selection'
    units = cp_units(name, [('H1', 400., 300., 1.), ('C1', 330., 440., 1.),
                            ('H3', 420., 340., .5)])
    H1, C1, H3 = units
    sys = bst.System.from_units(name, units)
    sys.simulate()
    select = lambda: bst.process_tools.heat_exchanger_utilities_from_units(sys.units)
    hus = select()
    assert [hu.unit for hu in hus] == units
    assert PinchTargets.from_heat_utilities(hus, 10.).labels == ['C1', 'H1', 'H3']
    H3.ins[0].F_mol *= 2.
    with pytest.warns(RuntimeWarning, match=r"the inlet and outlet of 'H3' differ in "
                                            r"flow .*simulate the system \(or its "
                                            r"units\) first, then select the heat "
                                            r"utilities again$"):
        PinchTargets.from_heat_utilities(hus, 10.)
    H3.simulate() # as the warning says
    assert hus[2].duty == 0. and not any(hu is hus[2] for hu in H3.heat_utilities)
    message = (r"the heat utilities of {} are not \(or no longer\) among their "
               r"units' heat_utilities: biosteam gives a unit new heat utilities "
               r"each time it is simulated, emptying the former ones, so a "
               r"selection is valid until its units are simulated again; select "
               r"them again after any simulation, e\.g\. bst\.process_tools\."
               r"heat_exchanger_utilities_from_units\(sys\.units\)$")
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(ValueError, match=message.format("'H3'")):
            PinchTargets.from_heat_utilities(hus, 10.)
    now = PinchTargets.from_heat_utilities(select(), 10.)
    assert now.labels == ['C1', 'H1', 'H3']
    assert (now.Q_hot, now.Q_cold) == (pytest.approx(1.08e5, rel=1e-9),
                                       pytest.approx(3.6e5, rel=1e-9))
    # the whole system simulated: every heat utility of the former selection
    # is empty, and each unit is named
    sys.simulate()
    with pytest.raises(ValueError, match=message.format("'H1', 'C1', 'H3'")):
        PinchTargets.from_heat_utilities(hus, 10.)
    again = PinchTargets.from_heat_utilities(select(), 10.)
    assert (again.Q_hot, again.Q_cold) == (now.Q_hot, now.Q_cold)

def test_from_heat_utilities_after_replaced_heat_utilities(kemp_hxn, kemp_hxn_replaced):
    # biosteam's selection after a simulation with
    # replace_unit_heat_utilities=True holds the network's utilities: C1
    # and H4 keep 20 and 60 kW of their 230 and 180 kW, and H2 and C3,
    # served by the process exchangers alone, are empty and left out. A
    # RuntimeWarning says so (the targets would be those of C1 and H4
    # alone); the facility's targets are the process's.
    def select(sys):
        hus = bst.process_tools.heat_exchanger_utilities_from_units(sys.units)
        return sorted(hus, key=lambda hu: hu.unit.ID)
    units, HXN = kemp_hxn_replaced
    hus = select(HXN.system)
    assert [hu.unit for hu in hus] == [units[0], units[3]]
    assert_allclose([hu.unit_duty / kW for hu in hus], [20., -60.], rtol=1e-9)
    message = (r"heat utilities of 'C1', 'H4' have duties \(hu.unit_duty\) other "
               r"than their process streams' .*they hold the utilities of "
               r"HeatExchangerNetwork 'HXN', simulated with "
               r"replace_unit_heat_utilities=True.*take HXN.targets\(\) instead")
    with pytest.warns(RuntimeWarning, match=message) as record:
        t = PinchTargets.from_heat_utilities(hus, 10.)
    assert [w.filename for w in record] == [__file__] # the caller's line
    assert t.labels == ['C1', 'H4']
    facility = HXN.targets()
    assert facility.labels == ['C1', 'C3', 'H2', 'H4']
    # the curves are named by the labels (in their warnings), not by the
    # IDs of the targets' private stream copies
    assert [c.label for c in facility.curves] == facility.labels
    assert (facility.Q_hot, facility.Q_cold) == (pytest.approx(20. * kW, rel=1e-9),
                                                 pytest.approx(60. * kW, rel=1e-9))
    # every unit's own heat utility: the empty ones are named too
    with pytest.warns(RuntimeWarning, match="of 'C1', 'H2', 'C3', 'H4' have duties"):
        PinchTargets.from_heat_utilities([u.heat_utilities[0] for u in units], 10.)
    # without replace_unit_heat_utilities the selection is the process's, and
    # no warning is raised
    units, HXN = kemp_hxn
    hus = select(HXN.system)
    assert [hu.unit for hu in hus] == [units[0], units[2], units[1], units[3]]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        t = PinchTargets.from_heat_utilities(hus, 10.)
    facility = HXN.targets()
    assert t.labels == facility.labels
    assert (t.Q_hot, t.Q_cold) == (pytest.approx(facility.Q_hot, rel=1e-12),
                                   pytest.approx(facility.Q_cold, rel=1e-12))
    # a written-over duty off by 1e-4 of its stream's is another than the
    # stream's; one off by 1e-9 is the stream's up to rounding
    units, HXN = kemp_hxn_replaced
    hu = units[0].heat_utilities[0]
    dH = units[0].outs[0].H - units[0].ins[0].H
    replaced = hu.unit_duty
    try:
        for f, off in ((1e-4, True), (-1e-4, True), (1e-9, False)):
            hu.unit_duty = dH * (1. + f)
            assert _duty_off_stream(hu) == off
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                PinchTargets.from_heat_utilities([hu], 10.)
            messages = [str(x.message) for x in w
                        if 'other than their process' in str(x.message)]
            assert len(messages) == off
            if off: assert messages[0].startswith("the heat utilities of 'C1' have duties")
    finally:
        hu.unit_duty = replaced
    # a duty off its stream's that no network has written over warns of
    # nothing: the targets are the streams'
    units = cp_units('test_targeting_duty_off', REF_A)
    hus = [u.heat_utilities[0] for u in units]
    dH = units[0].outs[0].H - units[0].ins[0].H
    hus[0].unit_duty = dH * (1. + 1e-4)
    assert _duty_off_stream(hus[0])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        t = PinchTargets.from_heat_utilities(hus, 10.)
    assert t.labels == ['C1', 'H1']

def test_from_heat_utilities_of_a_total_condenser():
    # the heat utility of the total condenser of biosteam's MESHDistillation
    # reports a duty 0.1 % off the enthalpy change of the condenser's own
    # streams (no network about): neither the selection nor the facility's
    # targets before a simulation warn of a network that wrote it over
    bst.main_flowsheet.set_flowsheet('test_targeting_total_condenser')
    bst.settings.set_thermo(['Water', 'Ethanol'], cache=True)
    feed = bst.Stream('feed', Water=800., Ethanol=100., units='kmol/hr', T=350.)
    D1 = bst.MESHDistillation('D1', ins=feed, outs=('dist', 'bott'), N_stages=12,
                              feed_stages=(6,), reflux=2., boilup=1.5,
                              LHK=('Ethanol', 'Water'), full_condenser=True)
    C1 = bst.HXutility('C1', ins=D1-0, T=310.)
    C2 = bst.HXutility('C2', ins=D1-1, T=320.)
    sys = bst.System.from_units('sys', units=[D1, C1, C2])
    sys.simulate()
    hu = D1.condenser.heat_utilities[0]
    dH = D1.condenser.outs[0].H - D1.condenser.ins[0].H
    assert _duty_off_stream(hu) and abs(hu.unit_duty / dH - 1.) > 1e-4
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        hus = bst.process_tools.heat_exchanger_utilities_from_units(sys.units)
        t = PinchTargets.from_heat_utilities(sorted(hus, key=lambda hu: hu.duty))
        facility = HeatExchangerNetwork('HXN', units=sys.units).targets()
    assert 'D1 - condenser' in t.labels and facility.labels == t.labels
    assert (facility.Q_hot, facility.Q_cold) == (t.Q_hot, t.Q_cold)

def test_is_hot_validated():
    # is_hot must agree with each stream's direction (a stream without duty
    # may be either)
    t = targets('test_targeting_is_hot', REF_A, 10.)
    assert t.labels == ['C1', 'H1'] and list(t.is_hot) == [False, True]
    for is_hot, message in (
            ([True, True], r"stream 'C1' is heated \(\+396000 kJ/hr\) but marked hot"),
            ([False, False], r"stream 'H1' is cooled \(-360000 kJ/hr\) but marked cold"),
            ([True, False], r"stream 'C1' is heated")):
        for curves in (None, t.curves):
            with pytest.raises(ValueError, match=message + '.*is_hot must be True '
                                                 'for a cooled stream'):
                PinchTargets(t.streams_inlet, t.streams_quenched, is_hot, 10.,
                             labels=t.labels, curves=curves)
    zero = cp_units('test_targeting_is_hot_zero', [('Z', 350., 350., 1.)])[0]
    for flag in (True, False):
        direct = PinchTargets(t.streams_inlet + zero.ins, t.streams_quenched + zero.outs,
                              [*t.is_hot, flag], 10.)
        assert (direct.Q_hot, direct.Q_cold) == (t.Q_hot, t.Q_cold)

def test_agents_by_ID():
    # the agents of utility_targets, summary and supertarget may be the IDs
    # of biosteam's agents
    t = targets('test_targeting_agent_IDs', REF_A, 10.)
    heating = ['low_pressure_steam', 'high_pressure_steam']
    cooling = ['cooling_water', 'chilled_water']
    by_ID = dict(heating_agents=heating, cooling_agents=cooling)
    agents = dict(heating_agents=[agent(i) for i in heating],
                  cooling_agents=[agent(i) for i in cooling])
    utilities = t.utility_targets(**by_ID)
    assert [u.ID for u in utilities] == heating + cooling
    assert utilities == t.utility_targets(**agents)
    assert t.summary(**by_ID) == t.summary(**agents)
    sweep = supertarget(t, [10.], refine=0, **by_ID)
    assert sweep.options['heating_agents'] == agents['heating_agents']
    with pytest.raises(ValueError, match="no heating agent 'cooling_water'"):
        t.utility_targets(['cooling_water'])
    with pytest.raises(ValueError, match="no cooling agent 'steam'"):
        t.summary(cooling_agents=['steam'])
    with pytest.raises(TypeError, match='heating_agents must be a sequence'):
        t.utility_targets('low_pressure_steam')
    # an agent of the other kind (steam as a coolant would be priced as a
    # negative cost), or a fuel as a coolant
    LP, CW, gas = agent('low_pressure_steam'), agent('cooling_water'), agent('natural_gas')
    with pytest.raises(ValueError, match="'low_pressure_steam' is not a cooling agent; "
                                         'pass it in heating_agents'):
        t.utility_targets(None, [LP, CW])
    with pytest.raises(ValueError, match="'cooling_water' is not a heating agent"):
        t.summary(heating_agents=[CW])
    with pytest.raises(ValueError, match="'natural_gas' is not a cooling agent"):
        t.utility_targets(None, [gas])
    assert [u.ID for u in t.utility_targets([LP, gas], [CW, 'chilled_water'])] == [
        'low_pressure_steam', 'natural_gas', 'cooling_water', 'chilled_water']

def test_optimum_T_min_app_closed_form():
    from biosteam.units.heat_exchange import (compute_double_pipe_purchase_cost,
                                              compute_floating_head_purchase_cost, p2)
    from biosteam.units.design_tools.specification_factors import (
        compute_shell_and_tube_material_factor, shell_and_tube_material_factor_coefficients)
    CP = 100.
    rows = [('H1', 400., 320., CP), ('C1', 310., 390., CP)]
    t = targets('test_targeting_closed_form', rows, 20.)
    thermo = agent('low_pressure_steam').thermo
    with bst.Flowsheet('test_targeting_closed_form_agents'):
        steam = bst.UtilityAgent('test_steam', Water=1, T=450, P=1e6, phase='g',
                                 heat_transfer_price=4e-7, thermo=thermo)
        refrigerant = bst.UtilityAgent('test_refrigerant', Water=1, T=280, P=1e3,
                                       phase='l', heat_transfer_price=2e-7, thermo=thermo)
    options = dict(heating_agents=[steam], cooling_agents=[refrigerant])
    def LMTD(a, b): return a if a == b else (a - b) / math.log(a / b)
    def installed(A): # [ft2], biosteam's correlations at 1 atm
        if A < 150:
            F_l = min(A / 2.1718, 1.)
            C_b = compute_double_pipe_purchase_cost(max(A, 2.1718), bst.CE)
            p = 14.7 / 600
            return C_b * (1.8 + F_l * (0.8510 + 0.1292 * p + 0.0198 * p**2) * 2 - 1.)
        p = 14.7 / 100
        F_m = compute_shell_and_tube_material_factor(
            A, *shell_and_tube_material_factor_coefficients['Carbon steel/carbon steel'])
        F = np.polyval(p2, 20) * (0.9803 + 0.018 * p + 0.0017 * p**2) * F_m
        return compute_floating_head_purchase_cost(A, bst.CE) * (3.17 + F - 1.)
    def TAC(T):
        Q = CP * (T - 10.) # each utility [kW]: C1 is above the shifted top of H1
        A = 2 * (Q / LMTD(40., 40. + Q / CP) + (80 * CP - Q) / T
                 + Q / LMTD(60. + Q / CP, 60.))
        crf = 0.1 * 1.1**10 / (1.1**10 - 1.)
        return crf * 3 * installed(A * 10.763 / 3) + 8000 * 3600 * (4e-7 * Q + 2e-7 * Q)
    for T in (12., 20., 35.):
        summary = t.at(T).summary(**options)
        assert summary['N_units'] == 3
        assert summary['TAC'] == pytest.approx(TAC(T), rel=1e-9)
    fine = np.arange(11., 60., 0.001)
    values = np.array([TAC(T) for T in fine])
    T_opt = fine[np.argmin(values)]
    assert T_opt == pytest.approx(21.595, abs=1e-6)
    assert np.all(np.diff(values[fine < T_opt]) < 0) and np.all(np.diff(values[fine > T_opt]) > 0)
    sweep = supertarget(t, np.arange(11., 61.), **options)
    assert abs(sweep.T_min_app - T_opt) <= 0.02
    assert sweep.optimum['TAC'] == pytest.approx(TAC(sweep.T_min_app), rel=1e-9)
    assert not sweep.at_bound
    assert sweep.options == options
    assert repr(sweep) == ('<Supertargets: 74 points, T_min_app 11-60 K, optimum '
                           '21.59 K (TAC 9.164e+04 USD/yr)>')

def test_sweep(monkeypatch):
    import hensmith.hxn_synthesis
    t = targets('test_targeting_sweep', REF_A, 10.)
    def flash(*args, **kwargs): raise AssertionError('the curves are rebuilt')
    monkeypatch.setattr(hensmith.hxn_synthesis, 'stream_curves', flash)
    sweep = supertarget(t, [20., 5., 10., 5.], refine=1, n_refine=3)
    assert isinstance(sweep, Supertargets) and sweep.targets is t
    T = sweep['T_min_app']
    assert np.all(np.diff(T) > 0) and T.size == 3 + 3
    assert_allclose(sweep['TAC'], [r['TAC'] for r in sweep.records], rtol=0, atol=0)
    frame = sweep.to_frame()
    assert frame.index.name == 'T_min_app' and list(frame.index) == list(T)
    assert list(frame.columns) == ['Q_hot', 'Q_cold', 'utility_cost', 'area', 'N_units',
                                   'N_shells', 'N_area_shells', 'shell_area', 'shell_type',
                                   'purchase_cost', 'installed_cost',
                                   'annualized_capital_cost', 'operating_cost', 'TAC']
    capital = t.at(T[0]).capital_cost_target()
    assert [sweep.records[0][key] for key in ('N_area_shells', 'shell_area', 'shell_type')] == [
        capital[key] for key in ('N_area_shells', 'shell_area', 'type')]
    assert sweep.optimum['TAC'] == frame['TAC'].min()
    assert sweep.T_min_app == sweep.optimum['T_min_app']
    assert sweep.at_bound == (sweep.T_min_app in (T[0], T[-1]))
    single = supertarget(t, [10.], refine=2)
    assert len(single.records) == 1 and single.at_bound and 'at the bound' in repr(single)
    assert not single.constant and not sweep.constant
    assert single.optimum == t.summary()
    # the options reach every evaluation
    hours = supertarget(t, [5., 10.], refine=0, operating_hours=0.)
    assert np.all(hours['operating_cost'] == 0.)
    LP, MP = agent('low_pressure_steam'), agent('medium_pressure_steam')
    assert supertarget(t, (x for x in [10., np.float64(5.), 5]), refine=0).records == (
        supertarget(t, [5., 10.], refine=0).records)
    listed = supertarget(t, [5., 10.], refine=0, heating_agents=[MP, LP])
    assert listed.records == supertarget(t, [5., 10.], refine=0,
                                         heating_agents=iter([MP, LP])).records
    assert listed.records != supertarget(t, [5., 10.], refine=0).records
    # validation, before sweeping
    for kwargs, error, message in (
            (dict(T_min_apps=[]), ValueError, 'non-empty'),
            (dict(T_min_apps=[[5.]]), ValueError, 'non-empty'),
            (dict(T_min_apps=[5., math.nan]), ValueError, 'finite'),
            (dict(T_min_apps=5.), ValueError, 'non-empty'),
            # the rule of PinchTargets.at: no bools, no strings
            (dict(T_min_apps=[True, 5.]), ValueError,
             'each of T_min_apps must be a finite number, not True'),
            (dict(T_min_apps=['10']), ValueError, "finite number, not '10'"),
            (dict(T_min_apps=[None]), ValueError, 'finite number, not None'),
            (dict(T_min_apps=[-1., 5.]), ValueError, '>= 0 K'),
            (dict(refine=-1), ValueError, 'refine must be an int >= 0'),
            (dict(refine=1.), ValueError, 'refine must be an int >= 0'),
            (dict(n_refine=0), ValueError, 'n_refine must be an int >= 1'),
            (dict(n_refine=True), ValueError, 'n_refine must be an int >= 1'),
            (dict(dT=5.), TypeError, 'unexpected options'),
            (dict(h={'H9': 1.}), ValueError, 'name no stream'),
            (dict(h_utilities={'steam': 1.}), ValueError, 'name no agent'),
            (dict(material='steel'), ValueError, 'material must be'),
            (dict(P=math.nan), ValueError, 'P must be a finite number'),
            (dict(P='2 bar'), ValueError, 'P must be a finite number'),
            (dict(P=True), ValueError, 'P must be a finite number'),
            (dict(P=0.), ValueError, 'P must be > 0'),
            (dict(P=-1e6), ValueError, 'P must be > 0')):
        with pytest.raises(error, match=message):
            supertarget(t, **kwargs)
    # no finite TAC anywhere (the cooling is unserved): the optimum is
    # meaningless, and the sweep says so
    # (the unserved points are counted in one warning, not one per point)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        unserved = supertarget(t, [5., 10.], refine=1, cooling_agents=[])
    assert [str(w.message) for w in caught] == [
        '2 of the 2 minimum approach temperatures evaluated leave part of a '
        'utility target unserved (no agent given can serve it), so their TAC '
        'is nan',
        'no minimum approach temperature of the sweep has a finite TAC (each '
        'has an unserved utility or an infinite area), so it is not refined '
        'and its optimum, the smallest, is meaningless']
    assert all(w.category is RuntimeWarning for w in caught)
    assert np.all(np.isnan(unserved['TAC'])) and unserved.T_min_app == 5.
    assert len(unserved.records) == 2 # not refined around nan
    # outside a sweep, each evaluation warns as before
    with pytest.warns(RuntimeWarning, match='no cooling agent can serve'):
        t.at(5.).summary(cooling_agents=[])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        supertarget(t, [5., 10.], refine=0)
    assert not [w for w in caught if 'finite TAC' in str(w.message)]
    # every stream with an approach contribution: T_min_app changes nothing
    # unless the contributions scale with it
    monkeypatch.undo()
    units = cp_units('test_targeting_sweep_kemp', KEMP, K)
    tc = targets_of(units, 10., approach_contributions=KEMP_C)
    with pytest.raises(ValueError, match='scale_contributions=True'):
        supertarget(tc)
    start = time.perf_counter()
    sweep = supertarget(tc, scale_contributions=True)
    assert time.perf_counter() - start < 20.
    assert len(sweep.records) > 60 and sweep.scale_contributions
    assert np.ptp(sweep['TAC']) > 0. and np.ptp(sweep['Q_hot']) > 0.
    record = sweep.records[0]
    assert record == tc.at(record['T_min_app'], scale_contributions=True).summary()
    partial = targets_of(units, 10., approach_contributions={'C1': 1.})
    with pytest.raises(ValueError, match='> 0 K with approach contributions'):
        supertarget(partial, [0., 5.])
    assert np.ptp(supertarget(partial, [5., 20.], refine=0)['Q_hot']) > 0.

def test_sweep_constant():
    # streams that recover no heat (only heaters): every target is the same
    # at every T_min_app, so the sweep is not refined, and says so instead
    # of flagging its optimum, the first record, at the bound
    t = targets('test_targeting_sweep_constant', [('C1', 330., 380., 1.),
                                                  ('C2', 300., 350., 2.)], 10.)
    sweep = supertarget(t)
    assert len(sweep.records) == 40 and np.ptp(sweep['TAC']) == 0.
    assert sweep.constant and sweep.at_bound and sweep.T_min_app == 1.
    assert repr(sweep) == ('<Supertargets: 40 points, T_min_app 1-40 K, optimum 1 K '
                           f'(TAC {sweep.optimum["TAC"]:.3e} USD/yr), TAC constant '
                           'over the sweep>')
    # a balanced pair below its threshold (10 K): no utility, and the same
    # exchanger whatever the T_min_app
    pair = targets('test_targeting_sweep_constant_pair', PAIR, 10.)
    below = supertarget(pair, [2., 4., 6., 8.])
    assert len(below.records) == 4 and below.constant
    assert np.ptp(below['TAC']) <= 1e-12 * below['TAC'].max()
    # past the threshold the TAC changes: refined as before
    across = supertarget(pair, [5., 10., 15., 20.], refine=1, n_refine=2)
    assert len(across.records) == 6 and not across.constant
    # a nan TAC is not constant (nor are the TACs of a single temperature)
    with pytest.warns(RuntimeWarning, match='leave part of a utility target unserved'):
        unserved = supertarget(pair, [12., 14.], refine=0, cooling_agents=[])
    assert np.isnan(unserved['TAC']).all() and not unserved.constant
    # the same finite TACs, the others nan (the cooling past the threshold
    # unserved): not refined either, and its optimum, the smallest
    # temperature of that flat stretch, is not said to be at the bound
    with pytest.warns(RuntimeWarning, match='leave part of a utility target unserved'):
        partly = supertarget(pair, [2., 4., 6., 8., 12., 14.], cooling_agents=[])
    assert len(partly.records) == 6 and not partly.constant and partly.at_bound
    assert list(np.isfinite(partly['TAC'])) == [True] * 4 + [False] * 2
    assert repr(partly) == ('<Supertargets: 6 points, T_min_app 2-14 K, optimum 2 K '
                            f'(TAC {partly.optimum["TAC"]:.3e} USD/yr), TAC constant '
                            'where finite>')
    # but one finite TAC among nan ones is no flat stretch: at the bound
    with pytest.warns(RuntimeWarning, match='leave part of a utility target unserved'):
        one = supertarget(pair, [8., 12., 14.], refine=0, cooling_agents=[])
    assert repr(one).endswith(', at the bound>')

def test_sweep_refinement():
    # each round evaluates n_refine new temperatures, on both sides of the
    # least TAC and never on it: on an evenly spaced grid the bracket is
    # symmetric, and an odd n_refine once put one on the optimum itself, so
    # n_refine=1 refined nothing
    t = targets('test_targeting_sweep_refinement', REF_A, 10.)
    grid = np.arange(1., 41.)
    coarse = supertarget(t, grid, refine=0)
    x = coarse.T_min_app
    assert x == 8. and not coarse.at_bound
    for n in (1, 2, 3, 8, 9):
        new = np.setdiff1d(supertarget(t, grid, refine=1, n_refine=n)['T_min_app'], grid)
        assert new.size == n and x not in new
        below, above = new[new < x], new[new > x]
        # the n + 2 gaps of the bracket shared by its sides (the odd one below)
        assert below.size == n - n // 2 and above.size == n // 2
        assert_allclose(np.diff([x - 1., *below, x]), 1. / (below.size + 1), rtol=1e-12)
        assert_allclose(np.diff([x, *above, x + 1.]), 1. / (above.size + 1), rtol=1e-12)
        assert len(supertarget(t, grid, refine=3, n_refine=n).records) == grid.size + 3 * n
    one = supertarget(t, grid, refine=1, n_refine=1)
    assert len(one.records) == grid.size + 1 and 7.5 in one['T_min_app']
    # a lopsided bracket: the gaps in proportion to the widths of its sides
    assert_allclose(np.setdiff1d(supertarget(t, [5., 10., 20.], refine=1, n_refine=3)['T_min_app'],
                                 [5., 10., 20.]), [7.5, 40. / 3., 50. / 3.], rtol=1e-12)
    # at a bound of the sweep, all on its one side, as evenly spaced as before
    assert supertarget(t, [10., 20., 30.], refine=0).at_bound
    at_bound = supertarget(t, [10., 20., 30.], refine=1, n_refine=3)
    assert list(at_bound['T_min_app']) == [10., 12.5, 15., 17.5, 20., 30.]

# %% Facility and report

def terminal_area(hx):
    """Area [m2] of an exchanger of constant heat capacity streams from its
    terminal temperatures, with U = 0.5 kW/m2/K and the process duty."""
    if isinstance(hx, bst.HXprocess):
        hot = 0 if hx.ins[0].H > hx.outs[0].H else 1
        hi, ho = hx.ins[hot], hx.outs[hot]
        ci, co = hx.ins[1 - hot], hx.outs[1 - hot]
        Q = hi.H - ho.H
        d1, d2 = hi.T - co.T, ho.T - ci.T
    else:
        hu = hx.heat_utilities[0]
        pi, po = hx.ins[0], hx.outs[0]
        ui, uo = hu.inlet_utility_stream.T, hu.outlet_utility_stream.T
        Q = abs(po.H - pi.H)
        if po.H > pi.H: d1, d2 = ui - po.T, uo - pi.T
        else: d1, d2 = po.T - ui, pi.T - uo
    LMTD = d1 if abs(d1 - d2) < 1e-9 else (d1 - d2) / math.log(d1 / d2)
    return Q / kW / (0.5 * LMTD)

def test_facility_targets_bitwise(kemp_hxn, kemp_hxn_replaced):
    def assert_synthesis_targets(t, HXN):
        info = HXN.synthesis_info
        assert (t.Q_hot, t.Q_cold) == (info['Q_hot_target'], info['Q_cold_target'])
    for k, contributions in enumerate((None, {'C1': 2.})):
        units = cp_units(f'test_targeting_facility_{k}', KEMP, K)
        HXN = HeatExchangerNetwork('HXN', T_min_app=10., units=units,
                                   approach_contributions=contributions)
        before = HXN.targets() # from the units' heat utilities
        sys = bst.System.from_units('sys', units=[*units, HXN])
        simulate_strictly(sys)
        after = HXN.targets() # from the network's process streams
        for t in (before, after):
            assert_synthesis_targets(t, HXN)
            assert t.labels == ['C1', 'C3', 'H2', 'H4']
            assert t.T_min_app == 10. and t.force_ideal_thermo is False
            assert t.approach_contributions == (None if contributions is None
                                                else (2., None, None, None))
        assert all(u is hx for u, hx in zip(after.units, HXN.original_heat_exchangers))
        assert all(a is b for a, b in zip(after.heat_utilities, HXN.original_heat_utils))
        # another minimum approach temperature (the facility's is unchanged)
        assert HXN.targets(20.).Q_hot == after.at(20.).Q_hot != after.Q_hot
        assert HXN.T_min_app == 10.
    assert_synthesis_targets(kemp_hxn[1].targets(), kemp_hxn[1])
    # the units' heat utilities now carry the network's (H2 and C3 are served
    # by process exchangers alone), but the targets are those of the
    # original streams
    units, HXN = kemp_hxn_replaced
    assert sorted(u.ID for u in units if not u.heat_utilities[0].duty) == ['C3', 'H2']
    t = HXN.targets()
    assert_synthesis_targets(t, HXN)
    assert t.labels == ['C1', 'C3', 'H2', 'H4']
    with pytest.raises(RuntimeError, match='before targeting'):
        HeatExchangerNetwork('test_targeting_alone').targets()

def test_facility_targets_reversed_stream():
    # C1 made a cooler after the synthesis, simulated alone or with the
    # cached network reused: the targets take it as a hot stream at its
    # current state, as those of the units' heat utilities do
    for k, cache_network in enumerate((False, True)):
        units = cp_units(f'test_targeting_reversed_{k}', KEMP, K)
        sys, HXN = simulate_HXN(units, 10., cache_network=cache_network)
        assert list(HXN.targets().is_hot) == [False, False, True, True]
        C1 = units[0]
        C1.T = C1.ins[0].T - 20.
        if cache_network:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                sys.simulate()
            assert HXN.original_heat_exchangers[0] is C1 # not synthesized again
        else:
            C1.simulate()
        t = HXN.targets()
        assert t.labels == ['C1', 'C3', 'H2', 'H4']
        assert list(t.is_hot) == [True, False, True, True]
        fresh = PinchTargets.from_heat_utilities([u.heat_utilities[0] for u in units], 10.)
        assert t.Q_hot == pytest.approx(fresh.Q_hot, abs=1e-6)
        assert t.Q_cold == pytest.approx(fresh.Q_cold, rel=1e-12)
        assert t.Q_cold > 1e6 > HXN.synthesis_info['Q_cold_target']

def test_facility_targets_changed_inlet():
    # A feed changed in flow since its unit was simulated: each stream runs
    # from its exchanger's inlet now to its outlet as last simulated, so the
    # targets mix a new inlet with a former outlet (a state of no process),
    # with a RuntimeWarning at the caller's line; the report raises instead
    def stale_warnings(f, *args):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            result = f(*args)
        return result, [x for x in w if 'differ in flow' in str(x.message)]
    units = cp_units('test_targeting_changed_inlet', KEMP, K)
    sys, HXN = simulate_HXN(units, 10.)
    C1, C3 = units[0], units[2]
    assert (C1.ID, C3.ID) == ('C1', 'C3')
    hus = [u.heat_utilities[0] for u in units]
    simulated, w = stale_warnings(HXN.targets)
    assert not w
    C1.ins[0].F_mass *= 2.
    t, w = stale_warnings(HXN.targets)
    assert [str(x.message) for x in w] == [
        "the inlet and outlet of 'C1' differ in flow (its inlet changed since "
        'its unit was simulated?): the targets of HXN take its stream from '
        'its inlet now to its former outlet, a state of no process; simulate '
        'the system (or its units) first']
    assert [x.filename for x in w] == [__file__]
    # (the stale targets are of neither state)
    assert t.Q_hot != simulated.Q_hot
    selection, w = stale_warnings(PinchTargets.from_heat_utilities, hus, 10.)
    assert [str(x.message) for x in w] == [
        "the inlet and outlet of 'C1' differ in flow (its inlet changed since "
        'its unit was simulated?): the targets take its stream from its inlet '
        'now to its former outlet, a state of no process; simulate the system '
        '(or its units) first, then select the heat utilities again']
    assert [x.filename for x in w] == [__file__]
    assert (selection.Q_hot, selection.Q_cold) == (t.Q_hot, t.Q_cold)
    # the report raises, without the warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match='not of the current states of C1.*simulate the system'):
            network_report(HXN)
    assert not [x for x in w if 'differ in flow' in str(x.message)]
    # two streams: both named
    C3.ins[0].F_mass *= 0.5
    stale, w = stale_warnings(HXN.targets)
    assert len(w) == 1 and str(w[0].message).startswith(
        "the inlets and outlets of 'C1', 'C3' differ in flow (their inlets "
        'changed since their units were simulated?): the targets of HXN take '
        'their streams')
    # the units simulated alone: the targets of the process now, which the
    # system's simulation synthesizes to
    C1.simulate(); C3.simulate()
    now, w = stale_warnings(HXN.targets)
    assert not w and now.Q_hot != stale.Q_hot
    simulate_strictly(sys)
    info = HXN.synthesis_info
    assert (now.Q_hot, now.Q_cold) == (pytest.approx(info['Q_hot_target'], rel=1e-12),
                                       pytest.approx(info['Q_cold_target'], rel=1e-12))
    # a change of temperature alone keeps the flows equal: no warning, and
    # the targets of a unit that sets its outlet by temperature are right
    C1.ins[0].T -= 5.
    t, w = stale_warnings(HXN.targets)
    assert not w
    C1.simulate()
    assert HXN.targets().Q_hot == t.Q_hot
    # before any simulation of the facility: the targets of the units' heat
    # utilities warn (once)
    units = cp_units('test_targeting_changed_inlet_alone', KEMP, K)
    for u in units: u.simulate()
    HXN = HeatExchangerNetwork('HXN', T_min_app=10., units=units)
    units[3].ins[0].F_mass *= 1.5
    _, w = stale_warnings(HXN.targets)
    assert len(w) == 1 and str(w[0].message).startswith(
        "the inlet and outlet of 'H4' differ in flow (its inlet changed")
    assert w[0].filename == __file__

def test_facility_targets_replaced_callable():
    # replace_unit_heat_utilities overwrites the heat utilities a callable
    # reads (the network's utility, or none for H2 and C3, which the process
    # exchangers serve): after a simulation the targets take the values that
    # simulation resolved, without calling it again
    # (H4 ends on chilled water)
    cases = [(lambda hu: hu.duty < 0, (None, None, 2., 2.)),
             (lambda hu: hu.agent.ID == 'cooling_water', (None, None, 2., None))]
    for k, (read, expected) in enumerate(cases):
        calls = []
        def f(hu):
            calls.append(hu)
            return 2. if read(hu) else None
        units = cp_units(f'test_targeting_replaced_callable_{k}', KEMP, K)
        sys, HXN = simulate_HXN(units, 10., replace_unit_heat_utilities=True,
                                approach_contributions=f)
        assert sorted(u.ID for u in units if not u.heat_utilities[0].duty) == ['C3', 'H2']
        info = HXN.synthesis_info
        assert info['status'] == 'mer'
        N_calls = len(calls)
        t = HXN.targets()
        assert len(calls) == N_calls
        assert t.approach_contributions == HXN._resolved_contributions == expected
        assert (t.Q_hot, t.Q_cold) == (info['Q_hot_target'], info['Q_cold_target'])
        assert HXN.targets(20.).Q_hot == t.at(20.).Q_hot
        report = network_report(HXN)
        assert report['targets']['Q_hot'] == report['Q_hot'] == info['Q_hot_target']
    # a callable set since applies from the next simulation; a mapping
    # (resolved by unit) at once
    HXN.approach_contributions = lambda hu: 3.
    assert HXN.targets().approach_contributions == (None, None, 2., None)
    HXN.approach_contributions = {'H2': 3.}
    assert HXN.targets().approach_contributions == (None, None, 3., None)

def test_facility_targets_operating_hours(kemp_hxn):
    # the facility's targets price over its system's operating hours (read
    # at call time), as the report does, unless operating_hours or tea is
    # given
    units, HXN = kemp_hxn
    sys = HXN.system
    previous = sys.operating_hours
    try:
        sys.operating_hours = None
        t = HXN.targets()
        assert t.system is sys and t.at(20.).system is sys
        s = t.summary()
        assert s['operating_cost'] == 8000. * s['utility_cost']
        sys.operating_hours = 8760.
        s = t.summary()
        assert s['operating_cost'] == 8760. * s['utility_cost']
        # pytest.approx with a tolerance refuses the record's string field
        # (the exchanger type), so that one is compared exactly
        report = network_report(HXN)['targets']
        assert report.keys() == s.keys()
        for key, value in s.items():
            if isinstance(value, str): assert report[key] == value, key
            else: assert report[key] == pytest.approx(value, rel=1e-12), key
        for r in supertarget(t, [5., 10.], refine=0).records:
            assert r['operating_cost'] == 8760. * r['utility_cost']
        assert t.summary(operating_hours=100.)['operating_cost'] == 100. * s['utility_cost']
        tea = types.SimpleNamespace(IRR=.1, duration=(0, 10), operating_hours=7920.)
        assert t.summary(tea=tea)['operating_cost'] == 7920. * s['utility_cost']
        t.system = None # settable: the default 8000 h again
        assert t.summary()['operating_cost'] == 8000. * s['utility_cost']
    finally:
        sys.operating_hours = previous

def test_facility_targets_keys_of_idle_units():
    # film coefficient keys of a unit without a stream in a simulation (no
    # duty, as in a Monte Carlo sample, or ignored) have no effect, as the
    # facility's approach contribution keys have none; unknown keys still
    # raise, and targets made from heat utilities know no other units
    sys, HXN, (H1, H2, C1, H3) = liquids('test_targeting_idle_keys')
    h, busy_h = {'H3': .5, 'H1': 2.}, {'H1': 2.}
    HXN.approach_contributions = {'H3': 2.}
    simulate_strictly(sys)
    t = HXN.targets()
    assert H3 in t.units and t.area_target(h=h) != t.area_target(h=busy_h)
    H3.T = H3.ins[0].T # no duty
    for ignored in (None, [H2]):
        HXN.ignored = ignored
        simulate_strictly(sys)
        assert HXN._resolved_contributions is None # the key of H3 is idle
        t = HXN.targets()
        assert H3 not in t.units and H3 in t.key_units
        assert t.at(20.).key_units is t.key_units
        for keys in (h, h | {'H2': 3.}):
            assert t.area_target(h=keys) == t.area_target(h=busy_h | {
                k: v for k, v in keys.items() if k == 'H2' and not ignored})
        assert t.summary(h=h) == t.summary(h=busy_h)
        assert network_report(HXN, h=h) == network_report(HXN, h=busy_h)
        assert supertarget(t, [5., 10.], refine=0, h=h).records == (
            supertarget(t, [5., 10.], refine=0, h=busy_h).records)
        for keys in ({'H9': 1.}, {('H3', 'heat_exchanger'): 1.}):
            with pytest.raises(ValueError, match='h keys that name no stream'):
                t.area_target(h=keys)
        with pytest.raises(ValueError, match='different values at the same level'):
            t.area_target(h={'H3': 2., H3: 3.})
        direct = PinchTargets.from_heat_utilities(t.heat_utilities)
        assert direct.key_units is None
        with pytest.raises(ValueError, match="h keys that name no stream: 'H3'"):
            direct.area_target(h=h)
        # unless given them, as the facility's
        given = PinchTargets.from_heat_utilities(t.heat_utilities,
                                                 key_units=sys.units)
        assert H3 in given.key_units and H3 not in given.units
        assert given.area_target(h=h) == given.area_target(h=busy_h)
        with pytest.raises(ValueError, match='h keys that name no stream'):
            given.area_target(h={'H9': 1.})

#: Keys of `network_report`.
REPORT_KEYS = ['T_min_app', 'targets_T_min_app', 'status', 'applied', 'Q_hot', 'Q_cold',
               'utilities', 'utility_cost', 'N_units', 'N_process_units', 'N_utility_units',
               'area', 'area_biosteam', 'exchanger_areas', 'purchase_cost', 'installed_cost',
               'annualized_capital_cost', 'operating_cost', 'TAC', 'targets']

def test_network_report(kemp_hxn):
    units, HXN = kemp_hxn
    report = network_report(HXN)
    assert list(report) == REPORT_KEYS
    assert report['applied'] is True and report['status'] == 'mer'
    assert report['T_min_app'] == report['targets_T_min_app'] == 10.
    exchangers = HXN.new_HXs + HXN.new_HX_utils
    assert report['installed_cost'] == pytest.approx(
        sum(hx.installed_cost for hx in exchangers), rel=1e-12)
    assert report['purchase_cost'] == pytest.approx(
        sum(hx.purchase_cost for hx in exchangers), rel=1e-12)
    sized = [hx for hx in exchangers if 'Area' in hx.design_results]
    assert report['area_biosteam'] == pytest.approx(
        sum(hx.design_results['Area'] for hx in sized) / 10.763, rel=1e-12)
    # like-for-like areas: the medium pressure steam heater (efficiency 0.9)
    # is sized on the process duty
    areas = report['exchanger_areas']
    assert sorted(areas) == sorted(hx.ID for hx in sized)
    for hx in sized:
        assert areas[hx.ID][0] == pytest.approx(terminal_area(hx), rel=1e-9), hx.ID
    MP = [hx for hx in HXN.new_HX_utils if hx.ID in areas
          and hx.heat_utilities[0].agent.ID == 'medium_pressure_steam']
    assert len(MP) == 1 and MP[0].heat_utilities[0].duty == pytest.approx(72000. / 0.9)
    assert round(report['area'], 2) == 54.06
    assert report['area'] < report['targets']['area']
    # the network has fewer units than the estimate (H2 and C3 balance)
    assert (report['N_units'], report['N_process_units'], report['N_utility_units']) == (6, 4, 2)
    assert report['targets']['N_units'] == 7
    assert report['Q_hot'] >= report['targets']['Q_hot'] * (1 - 1e-9)
    assert report['Q_hot'] == pytest.approx(20 * kW, rel=1e-9)
    assert report['Q_cold'] == pytest.approx(60 * kW, rel=1e-9)
    assert sorted(report['utilities']) == ['chilled_water', 'medium_pressure_steam']
    steam = report['utilities']['medium_pressure_steam']
    assert steam['duty'] == pytest.approx(20 * kW) and steam['utility_duty'] == pytest.approx(20 * kW / 0.9)
    assert report['utility_cost'] == pytest.approx(
        sum(u['cost'] for u in report['utilities'].values()), rel=1e-12)
    assert report['utility_cost'] > report['targets']['utility_cost']
    crf = _economics()[0]
    assert report['annualized_capital_cost'] == crf * report['installed_cost']
    assert report['operating_cost'] == 8000. * report['utility_cost']
    assert report['TAC'] == report['annualized_capital_cost'] + report['operating_cost']
    assert report['targets'] == HXN.targets().summary()
    # options: film coefficients and the system's operating hours
    halved = network_report(HXN, h=2., h_utilities=2.)
    assert halved['area'] == pytest.approx(report['area'] / 2, rel=1e-12)
    assert halved['targets']['area'] == pytest.approx(report['targets']['area'] / 2, rel=1e-12)
    HXN.system.operating_hours = 4000.
    try:
        hours = network_report(HXN)
        assert hours['operating_cost'] == 4000. * report['utility_cost']
        assert hours['targets']['operating_cost'] == 4000. * report['targets']['utility_cost']
        assert network_report(HXN, operating_hours=100.)['operating_cost'] == (
            100. * report['utility_cost'])
    finally:
        HXN.system.operating_hours = None
    with pytest.raises(TypeError, match='unexpected options'):
        network_report(HXN, hours=1.)
    with pytest.raises(RuntimeError, match='simulate the heat exchanger network'):
        network_report(HeatExchangerNetwork('test_targeting_report_alone'))
    # targets of the same streams in the facility's stream order (KEMP's own
    # order arranges like the facility's), and of other ones
    hus = [u.heat_utilities[0] for u in units]
    same = PinchTargets.from_heat_utilities(hus, 10.)
    assert network_report(HXN, same)['targets'] == report['targets']
    with pytest.raises(ValueError, match="of the network's process streams"):
        network_report(HXN, PinchTargets.from_heat_utilities(hus[::-1], 10.))
    with pytest.raises(ValueError, match='force_ideal_thermo'):
        network_report(HXN, PinchTargets.from_heat_utilities(hus, 10., force_ideal_thermo=True))
    inlet = HXN.original_heat_exchangers[0].ins[0]
    T = inlet.T
    try: # a stale state
        inlet.T = T + 1.
        with pytest.raises(ValueError, match='current states'):
            network_report(HXN, same)
    finally:
        inlet.T = T
    assert network_report(HXN, same)['targets'] == report['targets']
    # no process match: the report describes the utility exchangers
    rows = [('H1', 320., 300., 1.), ('C1', 330., 340., 1.)]
    _, alone = simulate_HXN(cp_units('test_targeting_report_utilities', rows), 10.)
    report = network_report(alone)
    assert report['applied'] is False and alone.installed_costs['Heat exchangers'] == 0.
    assert (report['N_units'], report['N_process_units']) == (2, 0)
    for hx in alone.new_HX_utils:
        assert report['exchanger_areas'][hx.ID][0] == pytest.approx(terminal_area(hx), rel=1e-9)
    assert report['installed_cost'] == sum(hx.installed_cost for hx in alone.new_HX_utils) > 0.
    # a zero (or crossed) driving force
    with pytest.warns(RuntimeWarning, match='HX transfers heat at a driving force of 0 K'):
        assert _profile_area(np.array([0., 1.]), np.array([5., 0.]), 2., 'HX') == math.inf
    assert _profile_area(np.array([0., kW]), np.array([5., 5.]), 2., 'HX') == 2. / 5.

def flashed_T(stream, H):
    """Temperature [K] of a copy of `stream` at equilibrium at the enthalpy
    `H` [kJ/hr] and its own pressure."""
    s = _copy(stream)
    s.vle(H=H, P=s.P)
    return s.T

def independent_area(hx, n=41):
    """
    Area [m2] of an exchanger of a network with films of 1 kW/m2/K on both
    sides, integrated independently of the targets: the process duty in n -
    1 equal parts, the temperatures of its streams at each boundary from
    flashes of copies of its own outlet and inlet streams (on a branch,
    the branch's flow), log-mean in between; a utility's temperature linear
    in the duty from its inlet (at the process outlet) to its outlet.
    """
    if isinstance(hx, bst.HXprocess):
        hot = 0 if hx.ins[0].H > hx.outs[0].H else 1
        hot_in, cold_out = hx.ins[hot], hx.outs[1 - hot]
        x = np.linspace(0., hot_in.H - hx.outs[hot].H, n)
        dT = np.array([flashed_T(hot_in, hot_in.H - q) - flashed_T(cold_out, cold_out.H - q)
                       for q in x])
    else:
        hu = hx.heat_utilities[0]
        s_in, s_out = hx.ins[0], hx.outs[0]
        heating = s_out.H > s_in.H
        x = np.linspace(0., abs(s_out.H - s_in.H), n)
        T = np.array([flashed_T(s_out, s_out.H - q if heating else s_out.H + q) for q in x])
        T_a, T_b = hu.inlet_utility_stream.T, hu.outlet_utility_stream.T
        T_u = T_a + (T_b - T_a) * x / x[-1]
        dT = T_u - T if heating else T - T_u
    d1, d2 = dT[:-1], dT[1:]
    LMTD = np.where(np.abs(d1 - d2) <= 1e-9 * d1, d1, (d1 - d2) / np.log(d1 / d2))
    return float(np.sum(np.diff(x) / LMTD)) * 2. / kW

def changes_phase(hx):
    """Whether a stream of `hx` leaves it at another vapor fraction."""
    return any(abs(s_in.vapor_fraction - s_out.vapor_fraction) > 1e-6
               for s_in, s_out in zip(hx.ins, hx.outs))

def test_network_report_independent_areas(quickstart_hxn):
    # The report integrates each exchanger along the curves of its streams
    # in the targets; an independent integration on the network's own
    # streams agrees, across the breakpoints of a phase change inside an
    # exchanger and on the branches of a split (a branch stage takes its
    # fraction of the whole stream's curve). The quickstart network boils
    # and condenses streams in process and utility exchangers alike.
    _, split, _ = liquids('test_targeting_report_split', stream_splitting=True)
    branches = {st.unit.ID: st.fraction for lc in split.stream_life_cycles
                for st in lc.life_cycle if st.fraction != 1.}
    assert sorted(branches) == ['HX_0_2_hs', 'HX_0_3_hs']
    assert_allclose(sorted(branches.values()), [0.4799, 0.5201], atol=1e-4)
    for HXN, rtol in ((split, 1e-4), (quickstart_hxn[1], 1e-3)):
        report = network_report(HXN)
        exchangers = {hx.ID: hx for hx in HXN.new_HXs + HXN.new_HX_utils}
        areas = report['exchanger_areas']
        assert len(areas) == report['N_units']
        for ID, (area, _) in areas.items():
            assert area == pytest.approx(independent_area(exchangers[ID]), rel=rtol), ID
        if HXN is not split:
            boiling = [ID for ID in areas if changes_phase(exchangers[ID])]
            assert any(ID.startswith('HX_') for ID in boiling)
            assert any(ID.startswith('Util_') for ID in boiling)

def test_network_report_crossed_utility():
    # A vacuum condenser: steam at 10.6 kPa (dew point 320.10 K) condensed
    # to 317 K. biosteam heats its cooling water to the limit, 324.82 K,
    # since the process inlet less dT is above it: the terminal
    # differences are positive, but the water's line crosses the
    # condensing stretch inside the exchanger. Its area is inf, and so the
    # network's, with a warning giving the cause; biosteam's area, the
    # costs and the targets stay finite.
    bst.main_flowsheet.set_flowsheet('test_targeting_report_crossed')
    bst.settings.set_thermo(['Water', 'Ethanol'], cache=True)
    vapor = bst.Stream('V_in', Water=100., T=345., P=10600., phase='g')
    liquid = bst.Stream('L_in', Water=5., T=300., P=101325., phase='l')
    H1 = bst.HXutility('H1', ins=vapor, T=317., rigorous=True)
    C1 = bst.HXutility('C1', ins=liquid, T=305., rigorous=False)
    dew = vapor.dew_point_at_P().T
    sys, HXN = simulate_HXN([H1, C1], 5.)
    condenser, = [hx for hx in HXN.new_HX_utils if hx.total_heat_transfer > 1e-12]
    hu = condenser.heat_utilities[0]
    water = bst.HeatUtility.get_agent('cooling_water')
    assert hu.agent.ID == 'cooling_water'
    assert hu.outlet_utility_stream.T == water.T_limit
    s_in, s_out = condenser.ins[0], condenser.outs[0]
    assert s_in.T - hu.outlet_utility_stream.T > 0. and s_out.T - hu.inlet_utility_stream.T > 0.
    assert s_out.T < dew < water.T_limit
    # independently: flashes of the outlet put the stream below the water
    # inside the exchanger
    x = np.linspace(0., s_in.H - s_out.H, 41)
    T_u = hu.inlet_utility_stream.T + (water.T_limit - hu.inlet_utility_stream.T) * x / x[-1]
    dT = np.array([flashed_T(s_out, s_out.H + q) for q in x]) - T_u
    assert dT.min() < -1.
    with pytest.warns(RuntimeWarning, match=(
            rf'{condenser.ID} transfers heat at a driving force of -[\d.]+ K: its '
            'cooling_water from 305.37 to 324.82 K, as biosteam specifies it, '
            'meets or crosses the profile of H1')):
        report = network_report(HXN)
    areas = report['exchanger_areas']
    assert sorted(areas) == sorted(hx.ID for hx in HXN.new_HXs + [condenser])
    assert areas[condenser.ID][0] == report['area'] == math.inf
    assert math.isfinite(areas[condenser.ID][1]) and areas[condenser.ID][1] > 0.
    assert all(math.isfinite(a) for ID, (a, _) in areas.items() if ID != condenser.ID)
    assert report['area_biosteam'] == pytest.approx(sum(b for _, b in areas.values()), rel=1e-12)
    assert math.isfinite(report['TAC']) and math.isfinite(report['installed_cost'])
    targets = report['targets']
    assert math.isfinite(targets['area']) and math.isfinite(targets['TAC'])
    # the targets keep the water's line inside the grand composite curve
    (cooling,) = [u for u in HXN.targets().utility_targets() if not u.heating]
    assert cooling.agent.ID == 'cooling_water'
    assert cooling.T_utility_out < dew

def test_network_report_current_states():
    # With cache_network, the network re-simulated at changed states is
    # reported at those states
    units = cp_units('test_targeting_report_cache', KEMP, K)
    sys, HXN = simulate_HXN(units, 10., cache_network=True)
    network = HXN.HXN_sys
    C1 = units[0]
    inlet = C1.ins[0]
    inlet.F_mass *= 1.05
    simulate_strictly(sys)
    assert HXN.HXN_sys is network
    report = network_report(HXN)
    assert report['targets'] == HXN.targets().summary()
    # (the reused structure no longer reaches the energy targets)
    assert report['Q_hot'] > report['targets']['Q_hot'] * (1 + 1e-3)
    exchangers = {hx.ID: hx for hx in HXN.new_HXs + HXN.new_HX_utils}
    for ID, (area, _) in report['exchanger_areas'].items():
        assert area == pytest.approx(terminal_area(exchangers[ID]), rel=1e-9), ID
    # a stream changed since the facility's last simulation (or its unit
    # simulated alone): the network is not of the current states
    T, F = inlet.T, inlet.F_mass
    for change in ('T', 'F', 'unit'):
        if change == 'F': inlet.F_mass = 1.5 * F
        else: inlet.T = T + 15.
        if change == 'unit': C1.simulate()
        with pytest.raises(ValueError, match='not of the current states of C1.*simulate the system'):
            network_report(HXN)
        inlet.T, inlet.F_mass = T, F
        C1.simulate()
        assert network_report(HXN) == report
    # an inlet at the enthalpy reference (298.15 K) has no enthalpy at any
    # flow: the flows are compared too
    rows = [('H1', 400., 320., 1.), ('C1', 298.15, 370., 1.)]
    sys, HXN = simulate_HXN(cp_units('test_targeting_report_reference', rows), 10.)
    inlet = HXN.original_heat_exchangers[0].ins[0]
    assert inlet.ID == 'C1_in' and inlet.H == 0.
    targets = HXN.targets()
    inlet.F_mass *= 2.
    assert inlet.H == 0.
    with pytest.raises(ValueError, match='targets are not of the current states of C1'):
        network_report(HXN, targets)
    with pytest.raises(ValueError, match='simulate the system'):
        network_report(HXN)
    # with ideal thermodynamics, on the curves' basis: stale targets, and a
    # network older than the targets
    sys, HXN, units = liquids('test_targeting_report_ideal', force_ideal_thermo=True)
    stale = HXN.targets()
    inlet = units[0].ins[0]
    inlet.T += 10.
    simulate_strictly(sys)
    with pytest.raises(ValueError, match='targets are not of the current states of H1'):
        network_report(HXN, stale)
    targets = HXN.targets()
    assert network_report(HXN, targets)['targets'] == network_report(HXN)['targets']
    inlet.T -= 10.
    units[0].simulate()
    with pytest.raises(ValueError, match='simulate the system'):
        network_report(HXN)
    with pytest.raises(ValueError, match='targets are not of the current states of H1'):
        network_report(HXN, targets)

def test_network_report_rebuilt_stages():
    # A MultistageCompressor simulated alone after a change of pr rebuilds
    # its intercoolers: the network is of the former ones, no longer in the
    # process, whose states are consistent but stale; the report raises (by
    # default and with explicit targets) until the system is simulated
    bst.main_flowsheet.set_flowsheet('test_targeting_report_rebuilt')
    bst.settings.set_thermo(['Water', 'Methane'], cache=True)
    gas = bst.Stream('gas', Methane=100., units='kmol/hr', T=300.,
                     P=101325., phase='g')
    K1 = bst.MultistageCompressor('K1', ins=gas, pr=2., n_stages=3, eta=0.7)
    cold = bst.Stream('cold', Water=200., units='kmol/hr', T=290., P=5e5)
    C1 = bst.HXutility('C1', ins=cold, T=350., rigorous=False)
    HXN = HeatExchangerNetwork('HXN', T_min_app=5.)
    sys = bst.System.from_units('test_targeting_report_rebuilt',
                                units=[K1, C1, HXN])
    simulate_strictly(sys)
    report = network_report(HXN)
    former = list(K1.hxs)
    assert set(HXN.original_heat_exchangers) == {C1, *former}
    assert report['targets']['Q_hot'] > 0.
    K1.pr = 3.
    K1.simulate()
    assert not set(K1.hxs) & set(former)
    # the facility's targets are still of the former stages (labeled by
    # K1), at their former states, and say so
    rebuilt = (r"the targets of HXN are of the former state of K1 - K1_H\d, "
               r"which is no longer one of the facility's units nor an "
               r"auxiliary of one \(rebuilt .*\): simulate the system")
    with pytest.warns(RuntimeWarning, match=rebuilt):
        targets = HXN.targets()
    assert set(targets.units) == {C1, *former}
    assert targets.summary() == report['targets']
    message = (r"the network of HXN is of K1 - K1_H\d, which is no longer one "
               r"of the facility's units nor an auxiliary of one \(rebuilt "
               r".*\): simulate the system")
    for args in ((HXN,), (HXN, targets)): # it raises, without the warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with pytest.raises(ValueError, match=message):
                network_report(*args)
        assert not [w for w in caught if 'former state' in str(w.message)]
    # simulated again: the network and the report are of the new stages
    # (hotter, whose heat now covers the cold stream's), and the targets
    # warn no more
    simulate_strictly(sys)
    assert set(HXN.original_heat_exchangers) == {C1, *K1.hxs}
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        report = network_report(HXN)
        HXN.targets()
    assert report['targets'] == HXN.targets().summary()
    assert report['targets']['Q_hot'] == 0. and report['targets']['Q_cold'] > 0.

@pytest.mark.parametrize('replace', [False, True])
def test_network_report_of_exchangers_held_through_heat_utilities(replace):
    # a unit that keeps its heater outside its auxiliary_unit_names and
    # takes its heat utilities: right after a simulation, the facility's
    # targets and report are of that heater, still at hand (labeled by the
    # unit), and neither warns nor raises; a unit that builds its heater
    # anew at every simulation, simulated alone, leaves the network of the
    # former heater, and they say so until the system is simulated again
    bst.main_flowsheet.set_flowsheet('test_targeting_report_kept_heater')
    bst.settings.set_thermo(['Water'], cache=True)
    feed = bst.Stream('feed', Water=300., units='kmol/hr', T=300.)
    U = KeptHeater('U', ins=feed, T=360., rebuild=True)
    hot = bst.Stream('hot', Water=200., units='kmol/hr', T=400.)
    H1 = bst.HXutility('H1', ins=hot, T=310., rigorous=False)
    HXN = HeatExchangerNetwork('HXN', T_min_app=5.,
                               replace_unit_heat_utilities=replace)
    sys = bst.System.from_units('test_targeting_report_kept_heater',
                                units=[U, H1, HXN])

    def check_clean():
        simulate_strictly(sys)
        assert set(HXN.original_heat_exchangers) == {U.hx, H1}
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            targets = HXN.targets()
            report = network_report(HXN)
        assert dict(zip(targets.units, targets.labels)) == {
            U.hx: 'U - U_hx', H1: 'H1'}
        assert report['targets'] == targets.summary()
        assert targets.Q_hot == HXN.synthesis_info['Q_hot_target']
        return report

    check_clean()
    report = check_clean() # the same once simulated again
    former = U.hx
    U.simulate()
    assert U.hx is not former
    with pytest.warns(RuntimeWarning,
                      match=r'the targets of HXN are of the former state of '
                            r'U - U_hx, which is no longer'):
        targets = HXN.targets()
    assert targets.summary() == report['targets']
    with pytest.raises(ValueError, match=r'the network of HXN is of U - U_hx, '
                                         r'which is no longer'):
        network_report(HXN)
    check_clean()

@pytest.mark.parametrize('contributions', [None, {'H1': 3., 'C1': 2.}])
def test_network_report_cached_split_network(contributions):
    # A split network the facility reuses (cache_network) with its
    # utilities written over the units' (replace_unit_heat_utilities), with
    # and without approach contributions: the report's targets are the
    # facility's, at the synthesis and at changed feeds after the network
    # is re-simulated, and each area agrees with an independent integration
    name = f'test_targeting_report_cached_split_{contributions is None}'
    sys, HXN, units = liquids(name, stream_splitting=True, cache_network=True,
                              replace_unit_heat_utilities=True,
                              approach_contributions=contributions)
    network = HXN.HXN_sys
    report = network_report(HXN)
    targets = HXN.targets()
    expected = dict.fromkeys(['H1', 'H2', 'C1', 'H3'], None) | (contributions or {})
    assert dict(zip(targets.labels, targets.approach_contributions
                    or [None] * 4)) == expected
    assert report['targets'] == targets.summary()
    for key in ('Q_hot', 'Q_cold'):
        assert report['targets'][key] == pytest.approx(
            HXN.synthesis_info[key + '_target'], rel=1e-6), key
    assert any(st.fraction != 1. for lc in HXN.stream_life_cycles
               for st in lc.life_cycle)
    units[2].ins[0].F_mass *= 1.05
    simulate_strictly(sys)
    assert HXN.HXN_sys is network
    changed = network_report(HXN)
    assert changed['targets'] == HXN.targets().summary()
    assert changed['targets']['Q_hot'] > report['targets']['Q_hot'] * (1 + 1e-3)
    exchangers = {hx.ID: hx for hx in HXN.new_HXs + HXN.new_HX_utils}
    for ID, (area, _) in changed['exchanger_areas'].items():
        assert area == pytest.approx(independent_area(exchangers[ID]), rel=1e-4), ID

def test_network_report_micro_kelvin_stream():
    # A large stream that changes temperature by a micro-kelvin still has
    # duty (above the facility's Qmin); the network's rigorous utility
    # exchanger reaches its outlet only to the flash tolerance, which is
    # more than 1e-6 of that duty: the network is of the current states
    bst.main_flowsheet.set_flowsheet('test_targeting_report_micro_kelvin')
    bst.settings.set_thermo(['Water', 'Ethanol'], cache=True)
    def process_stream(ID, T_in, T_out, P, **kmol_hr):
        inlet = bst.Stream(ID + '_in', T=T_in, P=P, phase='l',
                           units='kmol/hr', **kmol_hr)
        return bst.HXutility(ID, ins=inlet, T=T_out, rigorous=False)
    units = [process_stream('H1', 420., 320., 5e5, Water=60.),
             process_stream('C1', 310., 380., 5e5, Water=50.),
             process_stream('H2', 305.150001, 305.15, 101325., Water=20000.)]
    sys, HXN = simulate_HXN(units, 10.)
    H2 = units[2]
    assert -2. < H2.heat_utilities[0].duty < -1. # (above Qmin)
    report = network_report(HXN)
    assert report['targets'] == HXN.targets().summary()
    # a set point changed by 0.1 mK is a change of states
    H2.T -= 1e-4
    H2.simulate()
    with pytest.raises(ValueError, match='not of the current states of H2.*simulate the system'):
        network_report(HXN)
    H2.T += 1e-4
    simulate_strictly(sys)
    assert network_report(HXN)['targets'] == report['targets']

def test_network_report_cheaper_than_utility_target():
    # The utility cost target is the cost of biosteam's placement of its
    # agents (list order, fuel last), not a minimum: C1 ends above high
    # pressure steam, so the network heats it with natural gas from its
    # match on, which biosteam's default prices make cheaper per kJ than
    # the steam the targets place below the fuel (the case of the Notes of
    # network_report and of concepts.rst)
    _, HXN = simulate_HXN(cp_units('test_targeting_report_cheaper', FURNACE), 10.)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        report = network_report(HXN)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    targets = report['targets']
    assert report['status'] == 'mer'
    assert report['Q_hot'] == pytest.approx(targets['Q_hot'], rel=1e-9)
    assert report['Q_cold'] == pytest.approx(targets['Q_cold'], rel=1e-9)
    [furnace] = [hx for hx in HXN.new_HX_utils if hx.heat_utilities[0].duty > 0.]
    assert furnace.heat_utilities[0].agent.ID == 'natural_gas'
    assert furnace.ins[0].T == pytest.approx(390.) and furnace.outs[0].T == pytest.approx(520.)
    gas = report['utilities']['natural_gas']
    assert gas['duty'] == pytest.approx(report['Q_hot'], rel=1e-9)
    heating = [u for u in HXN.targets().utility_targets() if u.heating]
    assert [u.ID for u in heating] == ['low_pressure_steam', 'medium_pressure_steam',
                                       'high_pressure_steam', 'natural_gas']
    assert heating[-1].T_in == pytest.approx(503.991) # fuel above high pressure steam
    # per kJ of process heat [USD/kJ]
    assert gas['cost'] / gas['duty'] == pytest.approx(4.621e-6, rel=1e-3)
    assert [round(u.cost / u.duty, 8) for u in heating[:3]] == [6.47e-6, 8.46e-6, 1.16e-5]
    assert gas['cost'] < sum(u.cost for u in heating)
    assert (round(report['utility_cost'], 2), round(targets['utility_cost'], 2)) == (2.88, 4.49)
    assert report['TAC'] < targets['TAC']
    # natural gas is cheaper per kJ than any steam wherever a furnace
    # heats: biosteam's furnace preheats its air and fuel with the flue, so
    # the cost of its heat hardly rises with the process temperature (it
    # rose past low pressure steam's at about 565 K while the flue left at
    # the process temperature)
    LP = heating[0].cost / heating[0].duty
    gas_per_kJ = lambda T_in: fresh_price(10 * kW, T_in, T_in + 10.,
                                          agent('natural_gas'))[0] / (10 * kW)
    assert gas_per_kJ(400.) <= gas_per_kJ(560.) <= gas_per_kJ(1000.) < LP

def test_no_side_effects(kemp_hxn):
    units, HXN = kemp_hxn
    # the furnace case of test_capital_target_formula: the network heats C1
    # in a furnace
    _, furnace_HXN = simulate_HXN(cp_units('test_targeting_side_effects', FURNACE), 10.)
    report = network_report(furnace_HXN)
    assert 'natural_gas' in report['utilities']
    furnace = [hx.ID for hx in furnace_HXN.new_HX_utils
               if hx.heat_utilities and hx.heat_utilities[0].agent
               and hx.heat_utilities[0].agent.isfuel]
    assert len(furnace) == 1 and report['exchanger_areas'][furnace[0]] == (0., 0.)
    gas = agent('natural_gas')
    def furnace_cost():
        # priced with the agent's own stream dump (on which it leaves its
        # streams), in a temporary flowsheet
        with bst.Flowsheet('test_targeting_furnace_cost'):
            hu = bst.HeatUtility()
            hu(10 * kW, 450., 500., agent=gas)
            cost = hu.cost
            hu.empty()
        return cost
    furnace_cost()
    before = furnace_cost()
    facilities = (HXN, furnace_HXN)
    Q = [[float(hx.Q).hex() for hx in facility.new_HXs] for facility in facilities]
    agents = bst.HeatUtility.heating_agents + bst.HeatUtility.cooling_agents
    dumps = [(a.utility_stream_dump, list(a.utility_stream_dump)) for a in agents]
    registered = lambda: {ID: id(s) for ID, s in bst.main_flowsheet.stream.data.items()}
    registry = registered()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for facility in facilities:
            facility.targets().summary()
            network_report(facility)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert registered() == registry
    for a, (dump, items) in zip(agents, dumps):
        assert a.utility_stream_dump is dump and a.utility_stream_dump == items
    assert furnace_cost() == before
    for facility in facilities: simulate_strictly(facility.system)
    assert [[float(hx.Q).hex() for hx in facility.new_HXs] for facility in facilities] == Q

# %% Plots

def test_plot_composite_curves_gids(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = targets('test_targeting_plots', REF_A, 10.)
    for kind in ('real', 'shifted', 'balanced'):
        fig, ax = plot_composite_curves(t, kind=kind)
        try:
            lines = {a.get_gid(): a for a in ax.get_lines()}
            if kind == 'balanced':
                hot_T, hot_H, cold_T, cold_H = t.balanced_composite_curves()
                hot_line = lines['Hot balanced composite']
                cold_line = lines['Cold balanced composite']
                labels = _gid_artists(ax, 'Utility:')
                assert len(labels) == 4
                assert not _gid_artists(ax, 'Fuel')
            else:
                hot_T, hot_H, cold_T, cold_H = t.composite_curves(kind == 'shifted')
                hot_line = lines['Hot composite']
                cold_line = lines['Cold composite']
                assert len(_gid_artists(ax, 'Heat recovered')) == 1
                assert len(_gid_artists(ax, 'Hot utility')) == 1
                assert len(_gid_artists(ax, 'Cold utility')) == 1
            assert_allclose(hot_line.get_xdata(), hot_H, rtol=0, atol=0)
            assert_allclose(hot_line.get_ydata(), hot_T - 273.15, rtol=0, atol=0)
            assert_allclose(cold_line.get_xdata(), cold_H, rtol=0, atol=0)
            assert_allclose(cold_line.get_ydata(), cold_T - 273.15, rtol=0, atol=0)
            pinch = _gid_artists(ax, 'Pinch')
            assert len(pinch) == (kind == 'shifted')
            if pinch:
                assert pinch[0].get_xdata()[0] == pytest.approx(100 * kW)
                assert pinch[0].get_ydata()[0] == pytest.approx(390. - 273.15)
        finally:
            plt.close(fig)
    with pytest.raises(ValueError, match="kind must be"):
        plot_composite_curves(t, kind='hot')
    # utilities are those of the balanced curves only, which need them (no
    # figure is made before the error)
    figures = plt.get_fignums()
    for kind in ('real', 'shifted'):
        with pytest.raises(ValueError, match=f'the {kind} composite curves '
                           r"take no utilities \(those of kind='balanced'\)"):
            plot_composite_curves(t, kind=kind, utilities=t.utility_targets())
    with pytest.raises(ValueError, match='the balanced composite curves are '
                       'those of their utilities, not False'):
        plot_composite_curves(t, kind='balanced', utilities=False)
    assert plt.get_fignums() == figures
    # fuel is labeled, not drawn
    furnace = targets('test_targeting_plots_fuel', [('C1', 330., 520., 1.),
                                                    ('H1', 400., 300., 1.)], 10.)
    file = tmp_path / 'balanced.png'
    fig, ax = plot_composite_curves(furnace, kind='balanced', file=str(file))
    try:
        assert file.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
        fuel = _gid_artists(ax, 'Fuel')
        assert len(fuel) == 1 and 'natural_gas (furnace)' in fuel[0].get_text()
        hot = [a for a in ax.get_lines() if a.get_gid() == 'Hot balanced composite'][0]
        assert np.all(np.isfinite(hot.get_ydata()))
    finally:
        plt.close(fig)

def test_plot_gcc_gids():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = targets('test_targeting_plot_gcc', REF_A, 10.)
    utilities = t.utility_targets()
    fig, ax = plot_grand_composite_curve(t, utilities)
    try:
        T, H = t.grand_composite_curve()
        gcc, = _gid_artists(ax, 'GCC')
        assert_allclose(gcc.get_xdata(), H, rtol=0, atol=0)
        assert_allclose(gcc.get_ydata(), T - 273.15, rtol=0, atol=0)
        pinch, = _gid_artists(ax, 'Pinch')
        assert (pinch.get_xdata()[0], pinch.get_ydata()[0]) == (0., 390. - 273.15)
        segments = {a.get_gid(): a for a in _gid_artists(ax, 'Utility:')}
        assert len(segments) == 4
        for u in utilities:
            x, y = segments['Utility:' + u.ID].get_data()
            assert_allclose(y, u.level - 273.15, rtol=1e-12)
            assert x[1] - x[0] == pytest.approx(u.duty, rel=1e-12)
        assert len(_gid_artists(ax, 'Label:')) == 4
    finally:
        plt.close(fig)
    fig, ax = plot_grand_composite_curve(t, utilities=False)
    try:
        assert not _gid_artists(ax, 'Utility:') and not _gid_artists(ax, 'Label:')
    finally:
        plt.close(fig)

def test_plot_readability(quickstart):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def boxes(fig, artists):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        return [a.get_window_extent(renderer) for a in artists]
    # fuel above high pressure steam: the label of the furnace sits above
    # the hot end of the cold curve, whose top its heat closes, and over
    # that of the top flat, which runs into it there
    furnace = targets('test_targeting_plot_readable_fuel', FURNACE, 10.)
    fig, ax = plot_composite_curves(furnace, kind='balanced')
    try:
        fuel, = _gid_artists(ax, 'Fuel')
        steam, = _gid_artists(ax, 'Utility:high_pressure_steam')
        hot_T, hot_H, cold_T, cold_H = furnace.balanced_composite_curves()
        assert fuel.xy == pytest.approx((cold_H[-1], 520. - K), rel=1e-9)
        assert steam.xy[0] < fuel.xy[0] and steam.xy[1] < fuel.xy[1]
        fuel, steam, frame = boxes(fig, [fuel, steam, ax])
        assert fuel.x0 < steam.x1 and steam.x0 < fuel.x1 # stacked
        assert not fuel.overlaps(steam) and fuel.y0 >= steam.y1 - 1.
        assert frame.y1 >= fuel.y1
    finally:
        plt.close(fig)
    # the pinch is marked only where the shifted composites touch: not for a
    # threshold problem whose composites end apart, nor for hot streams
    # only (whose empty cold composite stays out of the legend); a balanced
    # pair touches at the top without any utility
    threshold = targets('test_targeting_plot_threshold', [('H1', 400., 300., 2.),
                                                          ('C1', 330., 380., 1.)], 10.)
    hot = targets('test_targeting_plot_hot', [('H1', 400., 300., 1.),
                                              ('H2', 380., 320., 1.)], 10.)
    pair = targets('test_targeting_plot_pair', PAIR, 10.)
    assert threshold.Q_hot == hot.Q_hot == pair.Q_hot == 0.
    for t, pinch, legend in ((threshold, False, ['heat recovered', 'hot composite', 'cold composite']),
                             (hot, False, ['hot composite']),
                             (pair, True, ['heat recovered', 'hot composite', 'cold composite', 'pinch'])):
        fig, ax = plot_composite_curves(t, kind='shifted')
        try:
            assert len(_gid_artists(ax, 'Pinch')) == pinch
            assert [x.get_text() for x in ax.get_legend().get_texts()] == legend
        finally:
            plt.close(fig)
    # no utility on a threshold problem's other side: a plain 0
    for kind in ('real', 'shifted'):
        fig, ax = plot_composite_curves(threshold, kind=kind)
        try:
            label, = _gid_artists(ax, 'Hot utility')
            assert label.get_text() == 'hot utility 0 kJ/hr'
        finally:
            plt.close(fig)
    # the unserved remainders, without which the balanced curves end apart:
    # the cold one starts at the unserved cooling, the coldest of its
    # members, so the curves drawn do not cross (they keep dT apart at
    # cooling water, as when it is all served)
    t = targets('test_targeting_plot_unserved', REF_A, 10.)
    texts = {True: ('unserved heating 1.18E5 kJ/hr (not drawn)\n'
                    'unserved cooling 4.45E4 kJ/hr (not drawn)'),
             False: 'unserved cooling 4.45E4 kJ/hr (not drawn)'}
    def noted(fig, ax):
        """The note on the unserved remainders inside the figure, under the
        axes and the decorations of the x axis, and clear of the labels and
        of the legend."""
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        note, = _gid_artists(ax, 'Utility:unserved')
        box = note.get_window_extent(renderer)
        page = fig.bbox
        assert (page.x0 <= box.x0 and box.x1 <= page.x1
                and page.y0 <= box.y0 and box.y1 <= page.y1)
        above = [ax, ax.xaxis.label, ax.xaxis.get_offset_text(),
                 *[x for x in ax.get_xticklabels() if x.get_text()]]
        assert all(box.y1 < a.get_window_extent(renderer).y0 for a in above)
        others = [a for a in _gid_artists(ax, 'Utility:') + _gid_artists(ax, 'Fuel')
                  if a is not note] + [ax.get_legend()]
        assert len(others) >= 3
        for a in others:
            assert not box.overlaps(a.get_window_extent(renderer)), a
    for LP_only, size in ((True, None), (False, None), (False, (4.5, 4.2))):
        heating = [agent('low_pressure_steam')] if LP_only else None
        with pytest.warns(RuntimeWarning, match='left unserved'):
            utilities = t.utility_targets(heating, [agent('cooling_water')])
        if size is None:
            fig, ax = plot_composite_curves(t, kind='balanced', utilities=utilities)
        else:
            # of a figure of the user's, where a label of the steam at the
            # top of the curves, moved inside the left edge, reaches the
            # upper left corner
            fig, ax = plt.subplots(figsize=size, layout='constrained')
            plot_composite_curves(t, kind='balanced', utilities=utilities, ax=ax)
        try:
            label, = _gid_artists(ax, 'Utility:unserved')
            assert label.get_text() == texts[LP_only]
            noted(fig, ax)
            hot_curve, = _gid_artists(ax, 'Hot balanced composite')
            cold_curve, = _gid_artists(ax, 'Cold balanced composite')
            (hot_H, hot_T), (cold_H, cold_T) = hot_curve.get_data(), cold_curve.get_data()
            assert hot_H[0] == 0. and cold_H[0] == pytest.approx(12.372 * kW, rel=1e-9)
            assert min_vertical_gap(hot_T, hot_H, cold_T, cold_H) == pytest.approx(
                bst.HeatUtility.dT, abs=1e-6)
        finally:
            plt.close(fig)
    # at the default size, where the labels of both steams, kept off the
    # tall riser of the hot curve under their span, rise to the upper left
    # corner of the axes
    short = targets('test_targeting_plot_unserved_steam',
                    [('H0', 634.16, 621.99, 1.101), ('C1', 401.54, 412.56, 2.498),
                     ('C2', 552.11, 649.10, 1.515)], 10.)
    with pytest.warns(RuntimeWarning, match='left unserved'):
        utilities = short.utility_targets(
            [agent('low_pressure_steam'), agent('high_pressure_steam')],
            [agent('chilled_brine'), agent('propane')])
    fig, ax = plot_composite_curves(short, kind='balanced', utilities=utilities)
    try:
        label, = _gid_artists(ax, 'Utility:unserved')
        assert label.get_text() == 'unserved heating 4.81E5 kJ/hr (not drawn)'
        noted(fig, ax)
    finally:
        plt.close(fig)
    def readable(fig, ax, labels, curves, legend=True):
        """Every one of the `labels` and the legend (if `legend`) inside the
        axes and off the `curves` (and the legend off the labels), and the
        axis labels inside the figure: whether or not it is saved with a
        tight bounding box (or shown in a window)."""
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        within = lambda box, frame: (frame.x0 <= box.x0 and box.x1 <= frame.x1
                                     and frame.y0 <= box.y0 and box.y1 <= frame.y1)
        frame = ax.get_window_extent(renderer)
        points = []
        for line in curves:
            xy = ax.transData.transform(np.column_stack(line.get_data()))
            points += [np.linspace(a, b, 500) for a, b in zip(xy, xy[1:])]
        points = np.concatenate(points)
        assert labels
        named = [(label.get_text(), label) for label in labels]
        artists = list(named)
        if legend:
            legend = ax.get_legend()
            assert legend is not None
            artists.append(('legend', legend))
        for name, artist in artists:
            box = artist.get_window_extent(renderer)
            assert within(box, frame), name
            inside = ((points[:, 0] >= box.x0) & (points[:, 0] <= box.x1)
                      & (points[:, 1] >= box.y0) & (points[:, 1] <= box.y1))
            assert not inside.any(), name
        if legend:
            box = legend.get_window_extent(renderer)
            for name, label in named:
                assert not label.get_window_extent(renderer).overlaps(box), name
        for label in (ax.xaxis.label, ax.yaxis.label, ax.xaxis.get_offset_text()):
            assert within(label.get_window_extent(renderer), fig.bbox), label.get_text()
    # every utility label inside the axes and off both balanced composites:
    # a sensible agent's beside the middle of its line (below right of the
    # rising cold curve for cooling water and chilled water, above left of
    # the hot curve for a hot oil), a latent one's by its flat and the
    # furnace's above the end
    oil = bst.UtilityAgent('test_targeting_plot_hot_oil', Water=1, T=480., P=5e6,
                           phase='l', thermo=bst.HeatUtility.thermo_water,
                           T_limit=420., heat_transfer_price=1e-6)
    oiled = targets('test_targeting_plot_oil', [('C1', 390., 470., 1.),
                                                ('C2', 460., 470., 10.)], 10.)
    liquid = liquids('test_targeting_plot_liquids')[1].targets()
    # and where a label at its anchor would run past the left edge of the
    # axes, moved inside them: the low pressure steam's above a short flat
    # near that edge (pyro), and a furnace's that served only a cold
    # stream far above the short hot curve (fuel_only), whose label at the
    # top of the curves stays clear of that edge and of the cold
    # utilities' labels
    pyro = targets('test_targeting_plot_pyro', [('C1', 300., 773., 1.),
                                                ('H1', 750., 320., 0.6)], 10.)
    fuel_only = targets('test_targeting_plot_fuel_only', [('C1', 600., 700., 1.),
                                                          ('H1', 330., 300., 0.5)], 10.)
    assert [u.ID for u in fuel_only.utility_targets() if u.heating] == ['natural_gas']
    cases = [(threshold, None, True), (furnace, None, True),
             (oiled, oiled.utility_targets([oil], []), True), (liquid, None, True),
             (pyro, None, False), (fuel_only, None, True)]
    for t, utilities, sensible in cases:
        fig, ax = plot_composite_curves(t, kind='balanced', utilities=utilities)
        try:
            labels = _gid_artists(ax, 'Utility:') + _gid_artists(ax, 'Fuel')
            assert sensible == any(not (u.agent.isfuel or u.agent.T_limit is None)
                                   for u in utilities or t.utility_targets())
            curves = [line for line in ax.get_lines()
                      if 'balanced composite' in (line.get_gid() or '')]
            assert len(curves) == 2
            readable(fig, ax, labels, curves)
            label_boxes = boxes(fig, labels)
            assert all(not a.overlaps(b) for i, a in enumerate(label_boxes)
                       for b in label_boxes[i + 1:])
        finally:
            plt.close(fig)
    # the low pressure steam's label of pyro, at its anchor, would start
    # left of the axes: moved right just inside them, over the hot curve
    fig, ax = plot_composite_curves(pyro, kind='balanced')
    try:
        steam, = _gid_artists(ax, 'Utility:low_pressure_steam')
        box, frame = boxes(fig, [steam, ax])
        anchor = ax.transData.transform(steam.xy)
        assert box.x1 > anchor[0] and box.y0 > anchor[1]
        assert box.x0 - frame.x0 == pytest.approx(2. * fig.dpi / 72., abs=0.5)
    finally:
        plt.close(fig)
    def in_order(fig, ax):
        """The utility labels of the balanced curves of each side in the
        order of their anchors (a heating label no lower than that of a
        lower level, a cooling one no higher than that of a higher one),
        and each beside its anchor (within 1.5 times its height) or with a
        leader from its anchor to the nearest point of its box; the number
        of leaders."""
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        pt = fig.dpi / 72.
        leaders = {a.get_gid(): a.get_path().vertices for a in _gid_artists(ax, 'Leader:')}
        labels = sorted(_gid_artists(ax, 'Utility:'), key=lambda label: label.xy[1])
        labels = [label for label in labels if label.get_gid() != 'Utility:unserved']
        heating = [label for label in labels if label.get_ha() == 'right']
        cooling = [label for label in labels if label.get_ha() == 'left']
        for side, up in ((heating, True), (cooling, False)):
            boxes = [label.get_window_extent(renderer) for label in side]
            ends = [box.y0 if up else box.y1 for box in boxes]
            assert all(a <= b + 2. * pt for a, b in zip(ends, ends[1:])), ends
        drawn = 0
        for label in labels:
            box = label.get_window_extent(renderer)
            anchor = ax.transData.transform(label.xy)
            near = np.clip(anchor, (box.x0, box.y0), (box.x1, box.y1))
            ends = leaders['Leader:' + label.get_gid().split(':', 1)[1]]
            if math.dist(anchor, near) <= 1.5 * box.height:
                assert not len(ends), label.get_text()
            else:
                assert len(ends) == 2, label.get_text()
                assert math.dist(ends[0], anchor) <= 2. * pt
                assert math.dist(ends[1], near) <= 2. * pt
                drawn += 1
        return drawn
    # labels crowding one end of the curves (refrigerants at the cold end):
    # stacked in a column below right of their flats, in the room made for
    # it, inside the axes and off the x tick labels
    crowded = [targets('test_targeting_plot_crowded', [('C0', 367., 382., 2.47),
                                                       ('H1', 877., 796., 1.7),
                                                       ('C2', 482., 892., 2.29),
                                                       ('H3', 651., 237., 0.83)], 10.),
               targets('test_targeting_plot_crowded_2', [('C0', 670., 760., 0.41),
                                                         ('H1', 828., 240., 2.72),
                                                         ('C2', 348., 848., 1.4),
                                                         ('H3', 578., 545., 1.2)], 10.)]
    for t in crowded:
        assert sum(not u.heating for u in t.utility_targets()) == 5
        fig, ax = plot_composite_curves(t, kind='balanced')
        try:
            labels = _gid_artists(ax, 'Utility:') + _gid_artists(ax, 'Fuel')
            readable(fig, ax, labels, [line for line in ax.get_lines()
                                       if 'balanced composite' in (line.get_gid() or '')])
            label_boxes = boxes(fig, labels)
            assert all(not a.overlaps(b) for i, a in enumerate(label_boxes)
                       for b in label_boxes[i + 1:])
            ticks = boxes(fig, [x for x in ax.get_xticklabels() if x.get_text()])
            assert all(not a.overlaps(b) for a in label_boxes for b in ticks)
            in_order(fig, ax)
        finally:
            plt.close(fig)
    # on narrower axes (of a figure of the user's, alone or beside another),
    # where the labels of pyro moved inside the left edge rise over the
    # curve: in the order of the levels, each with a leader from its flat
    for size, columns in (((4.5, 4.2), 1), ((5., 4.2), 1), ((10., 4.2), 2)):
        fig, axes = plt.subplots(1, columns, figsize=size, layout='constrained',
                                 squeeze=False)
        try:
            ax = axes[0, 0]
            plot_composite_curves(pyro, kind='balanced', ax=ax)
            if columns > 1: plot_composite_curves(pyro, kind='real', ax=axes[0, 1])
            labels = _gid_artists(ax, 'Utility:') + _gid_artists(ax, 'Fuel')
            readable(fig, ax, labels, [line for line in ax.get_lines()
                                       if 'balanced composite' in (line.get_gid() or '')])
            assert in_order(fig, ax) >= 2
        finally:
            plt.close(fig)
    # at the default size, beside their flats or a step above another
    for t in (pyro, furnace, liquid):
        fig, ax = plot_composite_curves(t, kind='balanced')
        try:
            assert in_order(fig, ax) == 0
        finally:
            plt.close(fig)
    # the utility labels of the real and shifted composites inside the axes
    # and off the curves, also where the hot curve's hot end is the top of
    # the plot, at the right of it (KEMP, hot streams only); the legend off
    # them too, also where the cold composite of a threshold problem that
    # needs only cooling runs into the lower right corner
    kemp = targets_of(cp_units('test_targeting_plot_kemp', KEMP, K), 10.)
    cooling = targets('test_targeting_plot_cooling', [('H1', 420., 330., 3.),
                                                      ('C1', 300., 340., 1.)], 10.)
    assert cooling.Q_hot == 0. and cooling.Q_cold > 0.
    for t in (kemp, hot, threshold, cooling, quickstart):
        for kind in ('real', 'shifted'):
            fig, ax = plot_composite_curves(t, kind=kind)
            try:
                labels = _gid_artists(ax, 'Hot utility') + _gid_artists(ax, 'Cold utility')
                assert len(labels) == 2
                readable(fig, ax, labels, _gid_artists(ax, 'Hot composite')
                         + _gid_artists(ax, 'Cold composite'))
            finally:
                plt.close(fig)
    # the legend of the composite curves of any kind over none of the
    # labels, decided when drawn: at matplotlib's 'best' location where
    # that is clear of them (as at the default size); on smaller axes (of
    # a figure of the user's, alone or the middle one of three in a row),
    # where each spot clear of the curves holds a label, at the spot clear
    # of the labels that covers the least of the curves; and above the axes
    # (and their title) where each spot in the axes covers a text
    def clear_legend(fig, ax):
        """The legend inside the figure and off every text of `ax`: inside
        the axes, or above them (and their title), left-aligned with them;
        whether it is inside them."""
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        box = ax.get_legend().get_window_extent(renderer)
        for text in ax.texts:
            assert not box.overlaps(text.get_window_extent(renderer)), text.get_text()
        frame, page = ax.get_window_extent(renderer), fig.bbox
        assert (page.x0 <= box.x0 and box.x1 <= page.x1
                and page.y0 <= box.y0 and box.y1 <= page.y1)
        if (frame.x0 <= box.x0 and box.x1 <= frame.x1
                and frame.y0 <= box.y0 and box.y1 <= frame.y1):
            return True
        top = ax.title.get_window_extent(renderer).y1 if ax.get_title() else frame.y1
        pad = 0.5 * 8. * fig.dpi / 72. # borderaxespad of the 8 point font
        assert box.x0 == pytest.approx(frame.x0) and box.y0 == pytest.approx(top + pad)
        return False
    for t, kind in ((furnace, 'balanced'), (liquid, 'balanced'), (kemp, 'real'),
                    (liquid, 'shifted')):
        fig, ax = plot_composite_curves(t, kind=kind)
        try:
            assert clear_legend(fig, ax)
            ours, = boxes(fig, [ax.get_legend()])
            mpl_best, = boxes(fig, [ax.legend(loc='best', fontsize=8)])
            assert ours.bounds == pytest.approx(mpl_best.bounds, abs=1e-6)
        finally:
            plt.close(fig)
    for t in (furnace, liquid):
        for size, columns in (((4., 3.), 1), ((10., 4.), 3)):
            fig, axes = plt.subplots(1, columns, figsize=size, layout='constrained')
            try:
                ax = axes[1] if columns > 1 else axes
                plot_composite_curves(t, kind='balanced', ax=ax)
                labels = _gid_artists(ax, 'Utility:') + _gid_artists(ax, 'Fuel')
                readable(fig, ax, labels, [line for line in ax.get_lines()
                                           if 'balanced composite' in (line.get_gid() or '')],
                         legend=False)
                label_boxes = boxes(fig, labels)
                assert all(not a.overlaps(b) for i, a in enumerate(label_boxes)
                           for b in label_boxes[i + 1:])
                assert clear_legend(fig, ax)
            finally:
                plt.close(fig)
    for kind in ('real', 'shifted'):
        fig, ax = plt.subplots(figsize=(3., 3.), layout='constrained')
        try:
            plot_composite_curves(liquid, kind=kind, ax=ax)
            assert clear_legend(fig, ax)
        finally:
            plt.close(fig)
    fig, ax = plt.subplots(figsize=(6., 4.), layout='constrained')
    try:
        plot_composite_curves(liquid, kind='real', ax=ax)
        for x, ha in ((0.02, 'left'), (0.5, 'center'), (0.98, 'right')):
            for y, va in ((0.03, 'bottom'), (0.5, 'center'), (0.97, 'top')):
                ax.text(x, y, 'a note of the user', ha=ha, va=va, transform=ax.transAxes)
        assert not clear_legend(fig, ax)
        ax.set_title('composite curves')
        assert not clear_legend(fig, ax)
    finally:
        plt.close(fig)
    # the grand composite curve at its default size: heats of six digits
    # [kJ/hr] in scientific notation, whose tick labels do not run together
    gcc_A = targets('test_targeting_plot_readable_gcc', REF_A, 10.)
    fig, ax = plot_grand_composite_curve(gcc_A)
    try:
        lo, hi = ax.get_xlim()
        ticks = [x for x in ax.get_xticklabels() if lo <= x.get_position()[0] <= hi]
        assert ax.get_xticks()[-1] > 1e5
        tick_boxes = boxes(fig, ticks)
        assert ax.xaxis.get_offset_text().get_text() == '1e5'
        assert all(not a.overlaps(b) for a, b in zip(tick_boxes, tick_boxes[1:]))
    finally:
        plt.close(fig)
    # a label for each step beside the end of its step (3 points right or
    # left of it, 2 points above or below its level), inside the axes and
    # off the curve: on the side of the end with more room, toward the
    # pinch right of it and beyond the level left of it (the last steps end
    # at the largest heats: left of the end, above a heating level and
    # below a cooling one), as for the first seven (KEMP's cooling water
    # ends short of the curve, which turns back below its level); else
    # where else it is clear, where a pocket of the curve under a heating
    # level (pocket, twin) or a curve that leaves the end of a cooling step
    # rising at a shallow angle (shallow) runs toward the pinch right of
    # the end; else on along its level, where the nose of the curve runs
    # through each place beside the end on the side with room (nose: the
    # low pressure steam's)
    pocket = targets('test_targeting_plot_gcc_pocket',
                     [('C0', 401., 539., 0.49), ('H1', 430., 406., 2.87),
                      ('C2', 358., 508., 2.13), ('H3', 484., 460., 2.92)], 10.)
    shallow = targets('test_targeting_plot_gcc_shallow',
                      [('C0', 300., 429., 1.56), ('H1', 538., 460., 1.69),
                       ('C2', 357., 424., 0.33), ('H3', 477., 342., 0.84)], 10.)
    twin = targets('test_targeting_plot_gcc_twin',
                   [('C1', 300., 700., 1.), ('H1', 650., 320., 0.8),
                    ('C2', 340., 420., 3.), ('H2', 480., 290., 1.5)], 10.)
    nose = targets('test_targeting_plot_gcc_nose',
                   [('C0', 463., 529., 1.84), ('H1', 407., 392., 0.95),
                    ('C2', 300., 527., 1.56), ('H3', 438., 377., 2.33)], 10.)
    # (whether any label is not where the side with room puts it, whether
    # any is on along its level)
    cases = [(t, (False, False)) for t in (gcc_A, furnace, liquid, kemp,
                                           threshold, hot, quickstart)]
    cases += [(pocket, (True, False)), (shallow, (True, False)),
              (twin, (True, False)), (nose, (True, True))]
    for t, expected in cases:
        fig, ax = plot_grand_composite_curve(t)
        try:
            heating = {u.ID: u.heating for u in t.utility_targets()}
            labels = _gid_artists(ax, 'Label:')
            assert len(labels) == len(heating)
            readable(fig, ax, labels, _gid_artists(ax, 'GCC'), legend=False)
            renderer = fig.canvas.get_renderer()
            frame = ax.get_window_extent(renderer)
            pt = fig.dpi / 72.
            moved = slid = False
            for label in labels:
                box = label.get_window_extent(renderer)
                x, y = ax.transData.transform(label.xy)
                right, above = box.x0 > x, box.y0 > y
                assert (box.y0 - y if above else y - box.y1) == pytest.approx(2. * pt, abs=0.5)
                off = box.x0 - x if right else x - box.x1
                if off > 3. * pt + 0.5: slid = True
                else: assert off == pytest.approx(3. * pt, abs=0.5)
                room = frame.x1 - x >= x - frame.x0
                moved |= not (right == room and above == (heating[label.get_text()] != right))
            assert (moved, slid) == expected
        finally:
            plt.close(fig)

def test_plot_labels_placed_once(monkeypatch):
    # the labels of the balanced curves are placed in one pass for each
    # layout of the figure, not again for each label measured (which made
    # a draw exponential in the number of labels): fifteen steam levels
    # take a few passes, kept in the order of their levels, apart, inside
    # the axes and off the curves
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from hensmith import targeting
    t = targets('test_targeting_plot_many', [('C1', 300., 600., 1.),
                                             ('H1', 590., 320., 0.3)], 10.)
    thermo = agent('low_pressure_steam').thermo
    steam = [bst.UtilityAgent(f'test_targeting_plot_steam_{i}', Water=1,
                              T=330. + 230. * i / 14, P=1e5, phase='g', thermo=thermo,
                              heat_transfer_price=1e-7 * (i + 1)) for i in range(15)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        utilities = t.utility_targets(steam)
    assert sum(u.heating and u.agent is not None for u in utilities) == 15
    calls = []
    place = targeting._Stacked._place
    monkeypatch.setattr(targeting._Stacked, '_place', lambda self, *args, **kwargs:
                        calls.append(None) or place(self, *args, **kwargs))
    fig, ax = plot_composite_curves(t, kind='balanced', utilities=utilities)
    try:
        # a few passes at the first draw, one per layout; at most as many at
        # the next (none where the layout is the same to the bit)
        counts = []
        for _ in range(2):
            calls.clear()
            fig.canvas.draw()
            counts.append(len(calls))
        assert 1 <= counts[0] <= 4 and counts[1] <= 4
        renderer = fig.canvas.get_renderer()
        frame = ax.get_window_extent(renderer)
        labels = sorted(_gid_artists(ax, 'Utility:test_targeting_plot_steam'),
                        key=lambda label: label.xy[1])
        assert len(labels) == 15
        boxes = [label.get_window_extent(renderer) for label in labels]
        assert all(frame.y0 <= box.y0 and box.y1 <= frame.y1 for box in boxes)
        assert all(a.y0 <= b.y0 for a, b in zip(boxes, boxes[1:]))
        assert all(not a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
    finally:
        plt.close(fig)

def test_plot_supertargets_gids(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = targets('test_targeting_plot_sweep', REF_A, 10.)
    sweep = supertarget(t, [0., 5., 10., 20.], refine=1, n_refine=2)
    assert sweep['TAC'][0] == math.inf
    file = tmp_path / 'sweep.png'
    fig, ax = plot_supertargets(sweep, file=str(file))
    try:
        assert file.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
        T = sweep['T_min_app']
        for gid, key in (('TAC', 'TAC'), ('Capital', 'annualized_capital_cost'),
                         ('Operating', 'operating_cost')):
            line, = _gid_artists(ax, gid)
            assert_allclose(line.get_xdata(), T, rtol=0, atol=0)
            assert_allclose(line.get_ydata(), sweep[key], rtol=0, atol=0)
        optimum, = _gid_artists(ax, 'Optimum')
        assert (optimum.get_xdata()[0], optimum.get_ydata()[0]) == (
            sweep.T_min_app, sweep.optimum['TAC'])
        assert not sweep.at_bound and optimum.get_label() == 'optimum 10 K'
        # the axis labels inside the figure, without a tight bounding box
        fig.canvas.draw()
        frame = fig.bbox
        for label in (ax.xaxis.label, ax.yaxis.label):
            box = label.get_window_extent(fig.canvas.get_renderer())
            assert (frame.x0 <= box.x0 and box.x1 <= frame.x1
                    and frame.y0 <= box.y0 and box.y1 <= frame.y1), label.get_text()
    finally:
        plt.close(fig)
    # an optimum at an end of the sweep is labeled so; one without a finite
    # TAC (an unserved utility everywhere) is not marked
    at_bound = supertarget(t, [10., 20., 30.], refine=0)
    with pytest.warns(RuntimeWarning):
        unserved = supertarget(t, [5., 10.], heating_agents=[agent('low_pressure_steam')],
                               cooling_agents=[agent('cooling_water')])
    assert at_bound.at_bound and not np.isfinite(unserved['TAC']).any()
    for sweep, labels in ((at_bound, ['optimum 10 K (at the bound)']), (unserved, [])):
        fig, ax = plot_supertargets(sweep)
        try:
            assert [a.get_label() for a in _gid_artists(ax, 'Optimum')] == labels
            assert len(ax.lines) == 3 + 2 * len(labels) # with the dashed line
        finally:
            plt.close(fig)
    # the temperatures without a finite TAC are shaded, halfway to their
    # finite neighbors, so the axis keeps the whole sweep: the infinite area
    # at 0 K, the unserved cooling of a pair past its threshold (10 K), a
    # sweep unserved everywhere; none where every TAC is finite
    pair = targets('test_targeting_plot_sweep_pair', PAIR, 10.)
    with pytest.warns(RuntimeWarning, match='leave part of a utility target unserved'):
        partly = supertarget(pair, [5., 10., 15., 20., 30.], refine=0, cooling_agents=[])
    assert list(np.isfinite(partly['TAC'])) == [True, True, False, False, False]
    # two stretches (one legend entry), on records edited to have them
    records = [dict(r) for r in supertarget(t, [5., 10., 15., 20., 25.], refine=0).records]
    records[0]['TAC'] = math.inf
    records[3]['TAC'] = records[4]['TAC'] = math.nan
    two = Supertargets(t, records)
    for sweep, spans in ((supertarget(t, [0., 5., 10., 20.], refine=0), [(0., 2.5)]),
                         (partly, [(12.5, 30.)]), (unserved, [(5., 10.)]),
                         (two, [(5., 7.5), (17.5, 25.)]), (at_bound, [])):
        fig, ax = plot_supertargets(sweep)
        try:
            shaded = _gid_artists(ax, 'Nonfinite')
            assert [(a.get_x(), a.get_x() + a.get_width()) for a in shaded] == spans
            lo, hi = ax.get_xlim()
            assert lo <= sweep['T_min_app'][0] and sweep['T_min_app'][-1] <= hi
            labels = ax.get_legend_handles_labels()[1]
            assert labels.count('no finite TAC') == (1 if spans else 0)
            assert ax.get_legend().get_texts()[-1].get_text() == (
                'no finite TAC' if spans else labels[-1])
        finally:
            plt.close(fig)
    # a constant TAC is labeled so, and one constant where finite too
    flat = supertarget(targets('test_targeting_plot_sweep_flat', [('C1', 330., 380., 1.)], 10.),
                       [5., 10.])
    with pytest.warns(RuntimeWarning, match='leave part of a utility target unserved'):
        flat_partly = supertarget(pair, [2., 4., 12.], cooling_agents=[])
    for sweep, label in ((flat, 'optimum 5 K (TAC constant)'),
                         (flat_partly, 'optimum 2 K (TAC constant where finite)')):
        fig, ax = plot_supertargets(sweep)
        try:
            assert [a.get_label() for a in _gid_artists(ax, 'Optimum')] == [label]
        finally:
            plt.close(fig)
