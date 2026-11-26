"""Calibrate pair rules with grouped, complete-population PeTTa queries."""
from __future__ import annotations

import json
import hashlib
import math
import re
import uuid
from pathlib import Path

from ..core.ctv_calibration import (
    DEFAULT_EVIDENCE_K, BranchCTV, CoverageAudit, CTVCalibration, RawContingency, WeightedContingency,
)


_GROUP = re.compile(r'\(\(i_(\d+) ([012])\) \((\d+) (\d+)\)\)')
_IDS = re.compile(r'\bp_(\d+)\b')
_NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
_FIELDS = {name: re.compile(r'\(' + name + r'\s+([^()]*)\)')
           for name in ('Raw', 'Weighted', 'Meta', 'Derived')}
_UNAVAILABLE = {'incomparable', 'unknown', 'left_known', 'right_known'}
_DEFINITIONS_LOADED = False


class PairCalibrationWorkspace:
    """One exact pair population; PeTTa owns matching and CTV arithmetic.

    Pair construction assigns the same weight to every orientation in an
    impression. Reject unequal weights rather than silently changing the
    impression-macro calibration contract.
    """

    def __init__(self, petta, population, rules, *, evidence_k, previous=None, selection_context=None):
        global _DEFINITIONS_LOADED
        if not population: raise ValueError('Pair calibration needs a population')
        self.petta = petta
        self.space = '&pair_cal_' + uuid.uuid4().hex
        self.evidence_k = float(evidence_k)
        if not math.isfinite(self.evidence_k) or self.evidence_k <= 0:
            raise ValueError('Pair evidence K must be positive and finite')
        for rule in rules:
            premises = tuple(rule['premises'])
            if (not premises or len({p for p, _ in premises}) != len(premises)
                    or any(not isinstance(value, str) for _, value in premises)):
                raise ValueError('Pair rule premises must have unique predicates and string values')
        self.predicates = sorted({p for rule in rules for p, _ in rule['premises']})
        if any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', p) for p in self.predicates):
            raise ValueError('Invalid pair predicate')
        digest = hashlib.sha256()
        structures = sorted({tuple(rule['premises']) for rule in rules})
        digest.update(json.dumps([self.predicates, structures, self.evidence_k, selection_context],
                                 ensure_ascii=False, separators=(',', ':')).encode())
        for case in population:
            row = [case['impression'], case['temporal_fold'], case['search_weight'],
                   case['positive'], [case['attrs'].get(p) for p in self.predicates]]
            digest.update(json.dumps(row, ensure_ascii=False, allow_nan=False,
                                     separators=(',', ':')).encode())
            digest.update(b'\n')
        self.fingerprint = digest.hexdigest()
        self.cache_hit = previous is not None and previous.get('fingerprint') == self.fingerprint
        self.calibrations = dict(previous['calibrations']) if self.cache_hit else {}
        self.coverages = dict(previous['coverages']) if self.cache_hit else {}
        if self.cache_hit:
            return
        if not _DEFINITIONS_LOADED:
            self.petta.load_metta_file(str(Path(__file__).resolve().parents[1] / 'miner/pairCalibration.metta'))
            _DEFINITIONS_LOADED = True
        self.applicable_cache = {}
        self.impressions = {}
        self.weights = {}
        atoms = []
        for index, case in enumerate(population):
            impression = case['impression']
            fold = case['temporal_fold']
            if fold not in (0, 1, 2): raise ValueError('Unexpected temporal fold')
            weight = float(case['search_weight'])
            if not math.isfinite(weight) or weight <= 0: raise ValueError('Invalid pair weight')
            if impression in self.weights and self.weights[impression] != (fold, weight):
                raise ValueError('Pair calibration requires equal within-impression weights and one fold')
            self.weights[impression] = (fold, weight)
            imp = self.impressions.setdefault(impression, len(self.impressions))
            target = 'yes' if case['positive'] else 'no'
            values = []
            for predicate in self.predicates:
                value = case['attrs'].get(predicate)
                if value is None:
                    values.append('Missing')
                    continue
                if not isinstance(value, str): raise ValueError('Pair features must be categorical strings')
                values.append(f'({json.dumps(value, ensure_ascii=False)} '
                              f'{json.dumps(value.lower(), ensure_ascii=False)})')
            atoms.append(f'(PC p_{index} i_{imp} {fold} {target} {" ".join(values)})')
        self.petta.process_metta_string(f'!(bind! {self.space} (new-space))')
        try:
            for offset in range(0, len(atoms), 1000):
                additions = ' '.join(f'(add-atom {self.space} {atom})' for atom in atoms[offset:offset+1000])
                self.petta.process_metta_string(f'!(superpose ({additions}))')
            self.population_size = len(population)
            self.totals = self._group(self._pattern((), bound=False)[0])
            if sum(p+n for p, n in self.totals.values()) != self.population_size:
                raise RuntimeError('Incomplete pair calibration population')
        except BaseException:
            self.close()
            raise

    def _group(self, pattern, condition=None):
        if condition:
            generator = (f'(let ($imp $fold $target $norms) '
                         f'(match {self.space} {pattern} ($imp $fold $target ({" ".join(condition)}))) '
                         f'(if (pair-cal-all-available $norms) (($imp $fold) $target) (empty)))')
        else:
            generator = f'(match {self.space} {pattern} (($imp $fold) $target))'
        output = self.petta.process_metta_string(f'!(group-foldall pair-cal-count {generator} (0 0))')
        return {(int(i), int(f)): (int(p), int(n)) for i, f, p, n in _GROUP.findall(' '.join(map(str, output)))}

    def _pattern(self, premises, *, bound):
        slots = [f'$unused{i}' for i in range(len(self.predicates))]
        norms = []
        for i, (predicate, value) in enumerate(premises):
            normal = f'$norm{i}'
            actual = json.dumps(value, ensure_ascii=False) if bound else f'$value{i}'
            slots[self.predicates.index(predicate)] = f'({actual} {normal})'
            norms.append(normal)
        return f'(PC $case $imp $fold $target {" ".join(slots)})', norms

    def _applicable(self, premises):
        key = tuple(sorted(p for p, _ in premises))
        if key not in self.applicable_cache:
            pattern, norms = self._pattern([(p, '') for p in key], bound=False)
            self.applicable_cache[key] = self._group(pattern, norms)
        return self.applicable_cache[key]

    def _result(self, rows, k, kind):
        if not rows: return None
        term = ' '.join('(' + ' '.join(map(str, row)) + ')' for row in rows)
        raw = ' '.join(map(str, self.petta.process_metta_string(f'!(pair-cal-result ({term}) {k:.17g})')))
        fields = {}
        for name, regex in _FIELDS.items():
            match = regex.search(raw)
            if match is None: raise RuntimeError(f'Missing PeTTa pair calibration field {name}')
            fields[name] = [float(x) for x in re.findall(_NUMBER, match.group(1))]
        r, w, meta, d = (fields[name] for name in ('Raw', 'Weighted', 'Meta', 'Derived'))
        if (len(r), len(w), len(meta), len(d)) != (6, 6, 5, 11):
            raise RuntimeError('Malformed PeTTa pair calibration')
        rp, rn, up, un, ip, inn = map(int, r)
        wp, wn, wu, wv, wi, wj = w
        n, obs, da, dp, dn = map(int, meta)
        base, abase, ps, pc, pe, ns, nc, ne, af, mf, conditional = d
        pm, nm, am = wp+wn, wu+wv, wp+wn+wu+wv
        return CTVCalibration(
            rule_kind=kind, evidence_k=k, impressions=n, observations=obs,
            target_base_rate=base, applicable_target_base_rate=abase,
            positive=BranchCTV(ps, pc, pm, wp, pe, dp, rp+rn, rp, pm>0),
            negative=BranchCTV(ns, nc, nm, wu, ne, dn, up+un, up, nm>0),
            applicability=CoverageAudit(am, af, rp+rn+up+un, (rp+rn+up+un)/obs, da),
            activation=CoverageAudit(pm, mf, rp+rn, (rp+rn)/obs, dp),
            activation_given_applicable=conditional,
            raw=RawContingency(rp, rn, up, un, ip, inn),
            weighted=WeightedContingency(*w),
        )

    def calibrate(self, rule, k):
        premises = tuple(rule['premises'])
        if float(k) != self.evidence_k: raise ValueError('Pair evidence K changed during calibration')
        if premises in self.calibrations: return self.calibrations[premises]
        if self.cache_hit: raise RuntimeError('Cached population lacks a required calibration')
        applicable = self._applicable(premises)
        pattern, _ = self._pattern(premises, bound=True)
        matched = self._group(pattern)
        # An unavailable premise matches raw coverage, but has no CTV support.
        ctv_matches = {} if any(value.lower() in _UNAVAILABLE for _, value in premises) else matched
        rows = []
        folds = [[], [], []]
        for key, (p, n) in self.totals.items():
            ap, an = applicable.get(key, (0, 0))
            mp, mn = ctv_matches.get(key, (0, 0))
            row = (p, n, ap, an, mp, mn)
            if mp > ap or mn > an: raise RuntimeError('Matched pairs exceed applicable pairs')
            rows.append(row); folds[key[1]].append(row)
        result = self._result(rows, k, 'pair_preference')
        petta_result = self._result(rows, DEFAULT_EVIDENCE_K, 'pair_preference')
        fold_results = [self._result(group, k, 'pair_preference_fold') for group in folds]
        value = (result, petta_result, fold_results, (sum(p for p, _ in matched.values()),
                                                       sum(n for _, n in matched.values())))
        self.calibrations[premises] = value
        return value

    def coverage(self, rule):
        premises = tuple(rule['premises'])
        if premises in self.coverages: return set(self.coverages[premises])
        if self.cache_hit: raise RuntimeError('Cached population lacks required coverage')
        pattern, _ = self._pattern(premises, bound=True)
        output = self.petta.process_metta_string(f'!(collapse (match {self.space} {pattern} $case))')
        result = {int(index) for index in _IDS.findall(' '.join(map(str, output)))}
        self.coverages[premises] = frozenset(result)
        return result

    def snapshot(self):
        return {'fingerprint': self.fingerprint, 'calibrations': dict(self.calibrations),
                'coverages': dict(self.coverages)}

    def close(self):
        if not self.cache_hit:
            pattern, _ = self._pattern((), bound=False)
            self.petta.process_metta_string(f'!(remove-atom {self.space} {pattern})')

    def __enter__(self): return self

    def __exit__(self, *_exc): self.close()
