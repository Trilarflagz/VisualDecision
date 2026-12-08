"""Recompute the VisualDecision R3 statistics from the per-repeat observations."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np


SOURCES = ('gqa', 'textvqa', 'docvqa', 'chartqa', 'ai2d', 'geometry3k', 'plotqa')
DOMAIN_WEIGHTS = {s: 1 / (12 if s in ('chartqa', 'plotqa') else 6) for s in SOURCES}


def ci(samples, estimate):
    """Report a 95% percentile interval over the defined origin-cluster draws."""
    valid = np.sort(samples[np.isfinite(samples)])
    low = high = degenerate = all_zero = None
    if len(valid):
        def percentile(p):
            position = p * (len(valid)-1)
            lo, hi = math.floor(position), math.ceil(position)
            return float(valid[lo] + (valid[hi]-valid[lo])*(position-lo))
        low, high = percentile(.025), percentile(.975)
        degenerate, all_zero = low == high, bool(np.all(valid == 0))
    return dict(estimate=estimate, low=low, high=high, valid_replicates=len(valid),
                requested_replicates=len(samples), undefined_replicates=len(samples)-len(valid),
                degenerate=degenerate, all_zero=all_zero)

AXES = ('base', 'visual', 'language', 'choice_order', 'control')
VERSION_METRICS = (
    'accuracy_all_planned', 'accuracy_valid', 'valid_rate_finished', 'response_rate_planned',
    'probability_coverage_planned', 'W', 'stable_correct', 'stable_same_wrong', 'mixed_correctness',
    'all_wrong_different_answers', 'complete_R3', 'incomplete_R3', 'q_repeat_TV', 'q_gold',
    'Brier', 'NLL', 'NLL_epsilon_clipped')
PAIRED_METRICS = (
    'W_base', 'W_variant', 'W_difference', 'C', 'S', 'CC', 'CE', 'EC', 'EE_same_wrong',
    'EE_different_wrong', 'valid_answer_pairs', 'harmful_flip_conditional', 'rescue_conditional',
    'accuracy_difference_common_pairs', 'q_base_variant_TV', 'delta_q_gold', 'answer_unchanged',
    'answer_unchanged_q_TV')
MAIN = (('base', 'accuracy_all_planned'), ('visual', 'accuracy_all_planned'), ('base', 'W'),
        ('visual', 'W'), ('visual', 'C'), ('visual', 'S'), ('visual', 'CE'),
        ('visual', 'q_base_variant_TV'), ('base', 'Brier'), ('visual', 'Brier'),
        ('base', 'NLL'), ('visual', 'NLL'))
SUPPORT = ('coverage', 'estimable_weight', 'planned_weight', 'conditional_denominator_weight',
           'native_questions', 'origin_proxies', 'versions')
CI_NUMERIC = ('low', 'high', 'valid_replicates', 'requested_replicates', 'undefined_replicates')
MAIN_CI = ('estimate', 'low', 'high', 'valid_replicates', 'undefined_replicates', 'degenerate', 'all_zero')
PAIRS = (('d1','lfm_greedy'), ('clef','qwen35_greedy'), ('d3','qwen35_greedy'),
         ('jev_omni','gemma4_greedy'), ('autotrust','qwen38_greedy'),
         ('pplx_decider','qwen38_greedy'), ('openai_decisions','luna_responses_greedy'))


def ratio(numerator, denominator):
    """Return a ratio on defined support."""
    return numerator / denominator if denominator else None


def mean_or_none(values):
    """Average the available values."""
    values = list(values)
    return ratio(sum(values), len(values))


def total_variation(left, right):
    """Compute total variation between two canonical choice distributions."""
    return .5 * sum(abs(v - right[k]) for k, v in left.items())


def _version(obs, gold):
    answers = [o['choice'] for o in obs if o['answer_valid']]
    qs = [o['q'] for o in obs if o['probability_valid']]
    calibration = [(o['q'][o['choice']], int(o['choice'] == gold)) for o in obs
                   if o['answer_valid'] and o['probability_valid']]
    n, correct = len(answers), answers.count(gold)
    finished = sum(o['status'] == 'finished' for o in obs)
    responses = sum(o['response'] for o in obs)
    stable = len(set(answers)) == 1
    w = 1 - sum(v*(v-1) for v in Counter(answers).values())/(n*(n-1)) if n >= 2 else None
    return dict(planned=3, finished=finished, responses=responses, answer_valid=n,
                probability_valid=len(qs), correct=correct, accuracy_all_planned=correct/3,
                accuracy_valid=ratio(correct, n), valid_rate_finished=ratio(n, finished),
                response_rate_planned=responses/3, probability_coverage_planned=len(qs)/3, W=w,
                stable_correct=int(stable and correct == 3) if n == 3 else None,
                stable_same_wrong=int(stable and not correct) if n == 3 else None,
                mixed_correctness=int(0 < correct < 3) if n == 3 else None,
                all_wrong_different_answers=int(not correct and not stable) if n == 3 else None,
                complete_R3=int(n == 3), incomplete_R3=int(n != 3),
                q_repeat_TV=mean_or_none(total_variation(a, b) for a, b in combinations(qs, 2)),
                q_gold=mean_or_none(q[gold] for q in qs),
                Brier=mean_or_none(sum((v-int(k == gold))**2 for k, v in q.items()) for q in qs),
                NLL=mean_or_none(-math.log(max(q[gold], 1e-12)) for q in qs),
                NLL_epsilon_clipped=sum(q[gold] < 1e-12 for q in qs),
                _answers=answers, _ece=calibration,
                _mean_q={k: mean_or_none(q[k] for q in qs) for k in qs[0]} if qs else None)


def _pair(base, variant, gold):
    left, right = base['_answers'], variant['_answers']
    pairs = list(product(left, right))
    n = len(pairs)
    counts = Counter('CC' if a == b == gold else 'CE' if a == gold else 'EC' if b == gold
                     else 'EE_same_wrong' if a == b else 'EE_different_wrong' for a, b in pairs)
    c = mean_or_none(a != b for a, b in pairs)
    w0, wt = base['W'], variant['W']
    b = (w0 + wt)/2 if w0 is not None and wt is not None else None
    qb, qv = base['_mean_q'], variant['_mean_q']
    q_tv = total_variation(qb, qv) if qb and qv else None
    unchanged = int(len(set(left + right)) == 1) if pairs else None
    return {**{k: ratio(counts[k], n) for k in ('CC', 'CE', 'EC', 'EE_same_wrong', 'EE_different_wrong')},
            'C': c, 'W_base': w0, 'W_variant': wt, 'B': b, 'S': c-b if b is not None else None,
            'W_difference': wt-w0 if b is not None else None, 'valid_answer_pairs': n,
            'harmful_flip_conditional': ratio(counts['CE'], counts['CC']+counts['CE']),
            'rescue_conditional': ratio(counts['EC'], n-counts['CC']-counts['CE']),
            'accuracy_difference_common_pairs': ratio(counts['EC']-counts['CE'], n),
            'q_base_variant_TV': q_tv, 'delta_q_gold': qv[gold]-qb[gold] if qb and qv else None,
            'answer_unchanged': unchanged, 'answer_unchanged_q_TV': q_tv if unchanged else None}


def version_points(rows, weights, observations):
    """Compute repeat and base–variant statistics in the original aggregation order."""
    keys = sorted(rows, key=lambda k: tuple(rows[k][f] for f in ('dataset', 'native_case_group', 'case_id', 'variant_id')))
    points = {k: _version(observations[k], rows[k]['gold_choice_id']) for k in keys}
    base = {(r['case_id'], r['variant_id']): points[k] for k, r in rows.items() if weights[k]['axis'] == 'base'}
    for k, p in points.items():
        row = rows[k]
        if weights[k]['axis'] != 'base':
            p.update(_pair(base[row['case_id'], row['base_variant_id']], p, row['gold_choice_id']))
    return points


def _components(p, metric):
    if metric == 'accuracy_valid':
        return p['accuracy_all_planned'], p['answer_valid']/3
    if metric == 'valid_rate_finished':
        return p['answer_valid']/3, p['finished']/3
    if metric == 'harmful_flip_conditional':
        return p['CE'], p['CC']+p['CE']
    if metric == 'rescue_conditional':
        return p['EC'], p['EC']+p['EE_same_wrong']+p['EE_different_wrong']
    return p[metric], 1.


def aggregate(entries, metric, draws=None):
    """Aggregate frozen masses within sources, then apply the fixed six-domain weights."""
    totals = {s: dict(planned=0., estimable=0., numerator=0., denominator=0.,
                      versions=0, questions=set(), origins=set()) for s in SOURCES}
    clusters = defaultdict(lambda: [0., 0.])
    for weight, point in entries:
        source, origin, mass = weight['source'], weight['origin_proxy'], weight['source_weight']
        total = totals[source]
        total['planned'] += mass
        if point[metric] is None:
            continue
        numerator, denominator = _components(point, metric)
        total['estimable'] += mass
        total['numerator'] += mass * numerator
        total['denominator'] += mass * denominator
        total['versions'] += 1
        total['questions'].add(weight['native_question'])
        total['origins'].add(origin)
        if draws is not None:
            cluster = clusters[source, origin]
            cluster[0] += mass * numerator
            cluster[1] += mass * denominator
    sources = {s: dict(estimate=ratio(t['numerator'], t['denominator']),
                       coverage=ratio(t['estimable'], t['planned']), estimable_weight=t['estimable'],
                       planned_weight=t['planned'], conditional_denominator_weight=t['denominator'],
                       native_questions=len(t['questions']), origin_proxies=len(t['origins']), versions=t['versions'])
               for s, t in totals.items()}
    macro = (sum(DOMAIN_WEIGHTS[s]*sources[s]['estimate'] for s in SOURCES)
             if all(sources[s]['estimate'] is not None for s in SOURCES) else None)
    samples = None
    if draws is not None:
        samples = np.zeros(len(draws[SOURCES[0]][1]))
        for s, (origins, matrix) in draws.items():
            num = matrix @ np.array([clusters[s, g][0] for g in origins])
            den = matrix @ np.array([clusters[s, g][1] for g in origins])
            samples += DOMAIN_WEIGHTS[s]*np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    return macro, sources, samples


def estimate_rows(macro, sources, samples=None):
    """Yield the macro and seven source estimates with coverage and interval fields."""
    interval = ci(samples, macro) if samples is not None else {}
    for scope in ('six_domain_macro', *SOURCES):
        overall = scope == 'six_domain_macro'
        entry = {} if overall else sources[scope]
        yield dict(scope=scope, estimate=macro if overall else entry['estimate'],
                   complete_domain_support=(macro is not None) if overall else None,
                   missing_sources=';'.join(s for s in SOURCES if sources[s]['estimate'] is None) if overall else None,
                   **{k: interval.get(k) if overall else None for k in (*CI_NUMERIC, 'degenerate', 'all_zero')},
                   CI_status='reported' if overall and samples is not None else 'not_computed',
                   **{k: entry.get(k) for k in SUPPORT})


def _calibration(condition, axis, entries, tables):
    bins = {s: [[0, 0., 0., 0.] for _ in range(10)] for s in SOURCES}
    for w, p in entries:
        mass = w['source_weight']/3
        for confidence, correct in p['_ece']:
            b = bins[w['source']][min(9, int(confidence*10))]
            b[0] += 1
            b[1] += mass
            b[2] += mass*confidence
            b[3] += mass*correct
    estimates = {}
    for s, source_bins in bins.items():
        estimates[s] = ratio(sum(abs(c-y) for _, _, c, y in source_bins), sum(b[1] for b in source_bins))
        for i, (n, mass, c, y) in enumerate(source_bins):
            tables['calibration_bins'].append(dict(condition=condition, axis=axis, source=s, lower=i/10,
                upper=(i+1)/10, count=n, weight=mass, mean_confidence=ratio(c,mass), accuracy=ratio(y,mass)))
    macro = sum(DOMAIN_WEIGHTS[s]*v for s, v in estimates.items()) if None not in estimates.values() else None
    for scope, estimate in {'six_domain_macro': macro, **estimates}.items():
        tables['calibration'].append(dict(condition=condition, axis=axis, scope=scope, metric='ECE',
                                          estimate=estimate, CI_status='not_computed'))


def metrics_tables(condition, points, weights, observations, draws, tables):
    """Tabulate condition, source, option-count, repeat-state and calibration results."""
    obs = [o for repeats in observations.values() for o in repeats]
    started = sum(bool(o['attempts_count']) for o in obs) if all(o['attempts_count'] is not None for o in obs) else None
    summary = dict(condition=condition, planned=len(obs), started=started,
                   finished=sum(o['status'] == 'finished' for o in obs), response=sum(o['response'] for o in obs))
    summary.update({f: sum(p[f] for p in points.values()) for f in ('answer_valid', 'probability_valid', 'correct')})
    complete = summary['finished'] == len(obs) and not any(o['model_mismatch'] or o['capability_failure'] for o in obs)
    if complete and any(o['model_mismatch'] is None or o['capability_failure'] is None for o in obs):
        complete = None
    extracted = not any(o['extraction_status'] == 'pending' for o in obs)
    summary.update(complete=complete, extraction_complete=extracted, formal_ranking_eligible=extracted and complete)
    native = not condition.endswith('_greedy')
    entries = defaultdict(list)
    for k, p in points.items():
        entries[weights[k]['axis']].append((weights[k], p))
    for axis in sorted(entries):
        group = entries[axis]
        tables['repeat_group_coverage'].append(dict(condition=condition, axis=axis, planned_version_groups=len(group),
                                                    answer_valid_complete_R3=sum(p['complete_R3'] for _, p in group)))
        if native:
            _calibration(condition, axis, group, tables)
    main = {}
    for axis in AXES:
        for count in (None, 2, 3, 4):
            group = [(w,p) for w,p in entries[axis] if count is None or w['choice_count'] == count]
            if not group:
                continue
            for metric in VERSION_METRICS + (() if axis == 'base' else PAIRED_METRICS):
                if not native and (metric.startswith('q_') or metric in ('Brier','NLL','NLL_epsilon_clipped',
                                                   'delta_q_gold','probability_coverage_planned','answer_unchanged_q_TV')):
                    continue
                sample = draws if axis in ('base','visual') and count is None else None
                macro, sources, samples = aggregate(group, metric, sample)
                exported = list(estimate_rows(macro, sources, samples))
                tables['all_estimates'].extend(dict(condition=condition, axis=axis, choice_count=count, metric=metric,
                                                     **row) for row in exported)
                if count is None and (axis, metric) in MAIN:
                    main[axis, metric] = exported[0], sources
    for axis, metric in MAIN:
        row, sources = main.get((axis, metric), ({}, {}))
        summary.update({f'{axis}_{metric}_{k}': row.get(k) for k in MAIN_CI})
        for s in sorted(sources):
            fields = ('estimate','coverage','estimable_weight','planned_weight','native_questions','origin_proxies','versions')
            tables['source_metrics'].append(dict(condition=condition, source=s, axis=axis, metric=metric,
                                                 **{k: sources[s][k] for k in fields}))
    tables['condition_summary'].append(summary)


def primary_tables(by_condition, weights, draws, tables):
    """Compare native and greedy paths on the same versions and bootstrap draws."""
    eligible = {r['condition']: r['formal_ranking_eligible'] for r in tables['condition_summary']}
    for (left, right), metric in product(PAIRS, ('S', 'accuracy_all_planned', 'CE')):
        keys = [k for k, p in by_condition[left].items() if weights[k]['axis'] == 'visual'
                and p[metric] is not None and by_condition[right][k][metric] is not None]
        def side(condition):
            return aggregate(((weights[k], by_condition[condition][k]) for k in keys), metric, draws)
        a, _, a_draws = side(left)
        b, _, b_draws = side(right)
        interval = ci(a_draws-b_draws, a-b if a is not None and b is not None else None)
        tables['primary_comparisons'].append(dict(native=left, generative=right, axis='visual', metric=metric,
            formal=len(a_draws) == 2000 and eligible[left] and eligible[right], common_versions=len(keys),
            native_six_domain_estimate=a, generative_six_domain_estimate=b, **{k: interval[k] for k in MAIN_CI}))

def scalar_stats(records, metrics, draws):
    """Compute source and six-domain weighted means with paired origin bootstrap draws."""
    estimates, samples, support = {}, {}, {}
    for source in SOURCES:
        subset = [r for r in records if r['source'] == source]
        provided = sum(r['weight'] for r in subset)
        origins, multipliers = draws[source]
        indices = {origin: i for i, origin in enumerate(origins)}
        estimates[source], samples[source], support[source] = {}, {}, {}
        for metric in metrics:
            selected = [r for r in subset if r[metric] is not None]
            mass = sum(r['weight'] for r in selected)
            total = sum(r['weight'] * r[metric] for r in selected)
            estimates[source][metric] = total / mass if mass else None
            support[source][metric] = dict(native_questions=len({r['question'] for r in selected}),
                origin_proxies=len({r['origin'] for r in selected}), records=len(selected),
                estimable_weight=mass, provided_weight=provided)
            numerator, denominator = np.zeros(len(origins)), np.zeros(len(origins))
            for r in selected:
                i = indices[r['origin']]
                numerator[i] += r['weight'] * r[metric]
                denominator[i] += r['weight']
            ns, ds = multipliers @ numerator, multipliers @ denominator
            samples[source][metric] = np.divide(ns, ds, out=np.full_like(ns, np.nan), where=ds > 0)
    macro = 'six_domain_macro'
    estimates[macro], samples[macro], support[macro] = {}, {}, {}
    for metric in metrics:
        by_source = [estimates[s][metric] for s in SOURCES]
        estimates[macro][metric] = (sum(DOMAIN_WEIGHTS[s] * estimates[s][metric] for s in SOURCES)
                                    if None not in by_source else None)
        samples[macro][metric] = np.sum([DOMAIN_WEIGHTS[s] * samples[s][metric] for s in SOURCES], axis=0)
        counts = {k: sum(support[s][metric][k] for s in SOURCES)
                  for k in ('native_questions', 'origin_proxies', 'records')}
        support[macro][metric] = counts | {k: sum(DOMAIN_WEIGHTS[s] * support[s][metric][k] for s in SOURCES)
                                           for k in ('estimable_weight', 'provided_weight')}
    return estimates, samples, support


def scalar_rows(records, metrics, draws):
    """Yield one weighted mean, interval and support row per scope and metric."""
    estimates, samples, support = scalar_stats(records, metrics, draws)
    for scope in ('six_domain_macro', *SOURCES):
        for metric in metrics:
            yield {'scope': scope, 'metric': metric, **ci(samples[scope][metric], estimates[scope][metric]),
                   **support[scope][metric]}


def dataset_inventory(rows, weights, tables):
    """Count versions, questions, origins and distinct images within metadata strata."""
    groups = defaultdict(list)
    for key, w in weights.items():
        source, axis = w['source'], w['axis']
        groups['source_axis', source, axis, None, '', '', ''].append(key)
        groups['source_axis_choice_count', source, axis, w['choice_count'], '', '', ''].append(key)
        if axis == 'visual':
            groups['source_visual_operation_strength', source, axis, None, w['family'], w['operation'], w['strength']].append(key)
    fields = ('grouping', 'source', 'axis', 'choice_count', 'family', 'operation', 'strength')
    for descriptor, keys in sorted(groups.items(), key=lambda item: str(item[0])):
        tables['dataset_inventory'].append(dict(zip(fields, descriptor)) | {
            'versions': len(keys), 'native_questions': len({weights[k]['native_question'] for k in keys}),
            'origin_proxies': len({weights[k]['origin_proxy'] for k in keys}),
            'unique_images': len({h for k in keys for h in rows[k]['image_sha256']})})


def paper_tables(condition, rows, weights, observations, points, first_rq4, draws, tables):
    """Tabulate the common-support disagreement decomposition and first-call baselines."""
    for axis in ('visual', 'language', 'choice_order', 'control'):
        selected = [w for w in weights.values() if w['axis'] == axis]
        records = []
        for w in selected:
            m = points[w['row_key']]
            if m['S'] is not None:
                records.append(dict(source=w['source'], origin=w['origin_proxy'], question=w['native_question'],
                    weight=w['source_weight'], C=m['C'], B=m['B'], S=m['S']))
        planned = {s: sum(w['source_weight'] for w in selected if w['source'] == s) for s in SOURCES}
        for row in scalar_rows(records, ('C', 'B', 'S'), draws):
            if row['scope'] != 'six_domain_macro':
                mass = planned[row['scope']]
                row.update(frozen_axis_planned_weight=mass, common_support_coverage=row['estimable_weight'] / mass if mass else None)
            tables['common_support_cbs'].append(dict(condition=condition, axis=axis, common_versions_all_sources=len(records),
                support='same_versions_C_Wbase_Wvariant_defined', status='supplementary_common_support') | row)
    first_all = []
    for key in points:
        w = weights[key]
        if w['axis'] != 'base':
            continue
        o = observations[key][0]
        correct = int(o['answer_valid'] and o['choice'] == rows[key]['gold_choice_id'])
        first_all.append(dict(source=w['source'], origin=w['origin_proxy'], question=w['native_question'],
            weight=w['source_weight'], accuracy_all_planned=correct, accuracy_valid=correct if o['answer_valid'] else None,
            valid_output=int(o['answer_valid'])))
    for label, records in (('all_frozen_base_versions', first_all), ('rq4_metadata_selected_base', first_rq4)):
        info = dict(condition=condition, baseline_scope=label, repeat_index=0, base_versions_all_sources=len(records),
            native_questions_all_sources=len({(r['source'], r['question']) for r in records}), status='supplementary_single_call')
        tables['base_call_baselines'].extend(info | row for row in scalar_rows(
            records, ('accuracy_all_planned', 'accuracy_valid', 'valid_output'), draws))

RANK_SCORES = ('answer_disagreement', 'q_TV', 'confidence_baseline')
RANK_METRICS = ('AUROC', 'AUPRC', 'AURC', 'error_base_rate')
VOTE_METRICS = ('accuracy_all_planned', 'accuracy_valid', 'valid_output', 'tie_rate', 'valid_votes',
                'planned_logical_calls', 'actual_attempts', 'latency_seconds', 'cost_usd',
                'joint_harm_vs_same', 'joint_rescue_vs_same')
STRATEGIES = ('same_image', 'multi_image')


def _vote(calls, condition, question, strategy):
    counts = Counter(o['choice'] for o in calls if o['answer_valid'])
    if not counts:
        return None, False
    tied = [choice for choice, n in counts.items() if n == max(counts.values())]
    def tiebreak(choice):
        key = [2026103005, 'vote', question, condition, strategy, choice]
        return hashlib.sha256(json.dumps(key, ensure_ascii=False, separators=(',', ':')).encode()).digest()
    return min(tied, key=tiebreak), len(tied) > 1


def _rq4_records(condition, selection, observations, versions):
    eligible = [item for item in selection if item['eligible']]
    origins, questions = defaultdict(set), Counter()
    for item in eligible:
        origins[item['source']].add(item['origin_proxy'])
        questions[item['source'], item['origin_proxy']] += 1
    examples, votes, first = [], [], []
    coverage = Counter(native_questions=len(selection), eligible=len(eligible), ineligible_metadata=len(selection)-len(eligible))
    for item in eligible:
        source, origin, question = item['source'], item['origin_proxy'], item['native_question']
        row = item['base_row_key']
        b0, b1, target = observations[row]
        v1, v2 = [observations[k][0] for k in item['variant_row_keys']]
        gold = versions[row]['gold_choice_id']
        meta = dict(source=source, origin=origin, question=question,
                    weight=1 / len(origins[source]) / questions[source, origin])
        first.append(dict(meta, row_key=row, accuracy_all_planned=int(b0['answer_valid'] and b0['choice'] == gold),
                          accuracy_valid=int(b0['choice'] == gold) if b0['answer_valid'] else None,
                          valid_output=int(b0['answer_valid'])))
        for strategy, probes, calls in zip(STRATEGIES, [(b0, b1), (v1, v2)], [(b0, b1, target), (b0, v1, v2)]):
            a, b = probes
            coverage[strategy+'_target_invalid'] += int(not target['answer_valid'])
            coverage[strategy+'_probe_invalid'] += int(not (a['answer_valid'] and b['answer_valid']))
            if target['answer_valid'] and a['answer_valid'] and b['answer_valid']:
                coverage[strategy+'_semantic_examples'] += 1
                ex = dict(meta, strategy=strategy, error=int(target['choice'] != gold),
                          answer_disagreement=int(a['choice'] != b['choice']))
                if a['probability_valid'] and b['probability_valid']:
                    qa, qb = a['q'], b['q']
                    ex['q_TV'] = total_variation(qa, qb)
                    ex['confidence_baseline'] = 1 - max((v + qb[k]) / 2 for k, v in qa.items())
                examples.append(ex)
            answer, tie = _vote(calls, condition, question, strategy)
            vote = dict(meta, strategy=strategy, accuracy_all_planned=int(answer == gold),
                        accuracy_valid=int(answer == gold) if answer is not None else None,
                        valid_output=int(answer is not None), tie_rate=int(tie),
                        valid_votes=sum(o['answer_valid'] for o in calls), planned_logical_calls=3)
            for field, key in [('actual_attempts', 'attempts_count'), ('latency_seconds', 'latency_seconds'), ('cost_usd', 'cost_usd')]:
                values = [o[key] for o in calls]
                vote[field] = sum(values) if None not in values else None
            votes.append(vote)
        same, multi = (v['accuracy_valid'] for v in votes[-2:])
        for vote in votes[-2:]:
            vote['joint_harm_vs_same'] = int(same > multi) if None not in (same, multi) else None
            vote['joint_rescue_vs_same'] = int(same < multi) if None not in (same, multi) else None
    return examples, votes, first, coverage


def _ranking_point(records, score):
    groups = defaultdict(list)
    for r in records:
        groups[r[score]].append((r['error'], r['weight']))
    positive = sum(r['error'] * r['weight'] for r in records)
    negative = sum((1 - r['error']) * r['weight'] for r in records)
    total = positive + negative
    auc = area = used = errors = below = 0.
    masses = []
    for key, members in sorted(groups.items()):
        pos = sum(e*w for e, w in members)
        neg = sum((1-e)*w for e, w in members)
        mass = sum(w for _, w in members)
        masses.append((pos, neg))
        auc += pos * (below + .5 * neg)
        below += neg
        rate = pos / mass
        # Integrate conditional error as tied members enter continuously.
        integral = rate * mass + ((errors - rate * used) * math.log((used + mass) / used) if used else 0.)
        area += integral / total
        used += mass
        errors += pos
    ap = tp = fp = 0.
    for pos, neg in reversed(masses):
        tp += pos
        fp += neg
        if positive:
            ap += (pos / positive) * tp / (tp + fp)
    return (auc / (positive*negative) if positive and negative else None,
            ap if positive and negative else None, area if total else None, positive / total if total else None)


def _ranking_samples(records, score, origin_index, multipliers):
    scores = {value: i for i, value in enumerate(sorted({r[score] for r in records}))}
    counts = np.zeros((2, len(origin_index), len(scores)))
    for r in records:
        counts[r['error'], origin_index[r['origin']], scores[r[score]]] += r['weight']
    neg, pos = (multipliers @ matrix for matrix in counts)
    p, n = pos.sum(axis=1), neg.sum(axis=1)
    mass = pos + neg
    used, errors = mass.cumsum(axis=1) - mass, pos.cumsum(axis=1) - pos
    with np.errstate(invalid='ignore', divide='ignore'):
        rate = np.divide(pos, mass, out=np.zeros_like(pos), where=mass > 0)
        ratio = np.divide(mass, used, out=np.zeros_like(mass), where=used > 0)
        area = (rate * mass + (errors - rate * used) * np.log1p(ratio)).sum(axis=1) / (p+n)
        auc = (pos * (neg.cumsum(axis=1) - .5 * neg)).sum(axis=1) / (p*n)
        tp = pos[:, ::-1].cumsum(axis=1)
        seen = tp + neg[:, ::-1].cumsum(axis=1)
        precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
        ap = np.where((p > 0) & (n > 0), (pos[:, ::-1] * precision).sum(axis=1) / p, np.nan)
        return auc, ap, area, p / (p+n)


def _rank_statistics(records, score, draws):
    estimates, samples = {}, {}
    for source in SOURCES:
        selected = [r for r in records if r['source'] == source]
        origins, matrix = draws[source]
        index = {key: i for i, key in enumerate(origins)}
        estimates[source] = dict(zip(RANK_METRICS, _ranking_point(selected, score)))
        samples[source] = dict(zip(RANK_METRICS, _ranking_samples(selected, score, index, matrix)))
    estimates['six_domain_macro'] = {
        m: sum(DOMAIN_WEIGHTS[s] * estimates[s][m] for s in SOURCES)
        if all(estimates[s][m] is not None for s in SOURCES) else None for m in RANK_METRICS}
    return estimates, samples


def _rq4_intervals(left, metrics, right=None):
    estimates, samples = left
    result = {'six_domain_macro': {}}
    for metric in metrics:
        values = {s: samples[s][metric] for s in SOURCES}
        if right:
            values = {s: v - right[1][s][metric] for s, v in values.items()}
        values['six_domain_macro'] = np.sum([DOMAIN_WEIGHTS[s] * values[s] for s in SOURCES], axis=0)
        for scope, draws in values.items():
            point = estimates[scope][metric]
            if right:
                other = right[0][scope][metric]
                point = point - other if None not in (point, other) else None
            result.setdefault(scope, {})[metric] = ci(draws, point)
    return result


def _short_ci(interval):
    return {k: interval[k] for k in MAIN_CI}


def _ranking_tables(condition, examples, draws, tables):
    by_strategy = {st: [r for r in examples if r['strategy'] == st] for st in STRATEGIES}
    scores = RANK_SCORES[:1] if condition.endswith('_greedy') else RANK_SCORES
    cache = {}
    def stats(strategy, score, selected):
        key = (strategy, score, tuple((r['source'], r['question']) for r in selected))
        if key not in cache:
            cache[key] = _rank_statistics(selected, score, draws)
        return cache[key]
    for st, records in by_strategy.items():
        for score in scores:
            selected = [r for r in records if score in r]
            intervals = _rq4_intervals(stats(st, score, selected), RANK_METRICS)
            for scope in ('six_domain_macro', *sorted(SOURCES)):
                for metric, interval in intervals[scope].items():
                    tables['rq4_rankings'].append(dict(condition=condition, scope=scope, strategy=st, score=score,
                        metric=metric, global_valid_examples=len(selected), **_short_ci(interval)))
        for left, right in combinations(RANK_SCORES, 2):
            descriptor = dict(condition=condition, strategy=st, left_score=left, right_score=right)
            if len(scores) == 1:
                tables['paired_score_comparisons'].append(dict(descriptor, status='unavailable_no_native_q',
                    common_questions=0, scope='six_domain_macro', metric='AURC', estimate=None))
                continue
            selected = [r for r in records if left in r and right in r]
            lstat, rstat = stats(st, left, selected), stats(st, right, selected)
            intervals = _rq4_intervals(lstat, RANK_METRICS, rstat)
            for scope, values in intervals.items():
                subset = selected if scope == 'six_domain_macro' else [r for r in selected if r['source'] == scope]
                for metric, interval in values.items():
                    tables['paired_score_comparisons'].append(dict(descriptor, status='exploratory_paired',
                        common_questions=len(selected), scope=scope, metric=metric, **interval,
                        left_estimate=lstat[0][scope][metric], right_estimate=rstat[0][scope][metric],
                        native_questions=len(subset), origin_proxies=len({(r['source'], r['origin']) for r in subset})))
    for score in scores:
        left, right = ([r for r in by_strategy[st] if score in r] for st in reversed(STRATEGIES))
        common = {(r['source'], r['question']) for r in left} & {(r['source'], r['question']) for r in right}
        arms = [stats(st, score, [r for r in rows if (r['source'], r['question']) in common])
                for st, rows in zip(reversed(STRATEGIES), (left, right))]
        intervals = _rq4_intervals(arms[0], RANK_METRICS, arms[1])
        for scope in ('six_domain_macro', *sorted(SOURCES)):
            for metric, interval in intervals[scope].items():
                tables['rq4_paired_rank_differences'].append(dict(condition=condition, scope=scope, score=score,
                    metric=metric, global_common_valid_native_questions=len(common), **_short_ci(interval)))


def rq4_tables(condition, selection, observations, versions, draws, tables):
    """Compare independent error probes, equal-call votes, and the first base response."""
    examples, votes, first, coverage = _rq4_records(condition, selection, observations, versions)
    _ranking_tables(condition, examples, draws, tables)
    vote_arms = []
    for st in STRATEGIES:
        selected = [r for r in votes if r['strategy'] == st]
        estimates, samples, _ = scalar_stats(selected, VOTE_METRICS, draws)
        vote_arms.append((estimates, samples))
        intervals = _rq4_intervals(vote_arms[-1], VOTE_METRICS)
        for scope, values in intervals.items():
            for metric, interval in values.items():
                tables['rq4_vote_metrics'].append(dict(condition=condition, strategy=st, scope=scope, metric=metric,
                    eligible_questions_all_sources=len(first), **interval, CI_status='reported'))
        for scope in ('six_domain_macro', *sorted(SOURCES)):
            for metric in (*VOTE_METRICS[:4], *VOTE_METRICS[-2:]):
                tables['rq4_votes'].append(dict(condition=condition, scope=scope, strategy=st, metric=metric,
                    global_eligible_questions=len(first), **_short_ci(intervals[scope][metric])))
        deltas, semantic = [], []
        for vote, baseline in zip(selected, first):
            valid = vote['valid_output'] and baseline['valid_output']
            delta = vote['accuracy_all_planned'] - baseline['accuracy_all_planned']
            deltas.append(dict(vote, accuracy_all_planned_difference=delta,
                               valid_output_difference=vote['valid_output']-baseline['valid_output']))
            if valid:
                semantic.append(dict(vote, accuracy_difference=delta, joint_harm=int(delta == -1), joint_rescue=int(delta == 1)))
        for label, rows, metrics in [('all_metadata_eligible', deltas, ('accuracy_all_planned_difference', 'valid_output_difference')),
                                     ('common_valid_outputs', semantic, ('accuracy_difference', 'joint_harm', 'joint_rescue'))]:
            for row in scalar_rows(rows, metrics, draws):
                tables['vote_vs_first_call'].append(dict(condition=condition, strategy=st, difference_direction='vote_minus_base_first',
                    support=label, common_questions_all_sources=len(rows), status='exploratory_paired', **row))
    paired = _rq4_intervals(vote_arms[1], ('accuracy_all_planned',), vote_arms[0])
    return first, dict(coverage), {'six_domain_macro': paired['six_domain_macro'], 'sources': {s: paired[s] for s in SOURCES}}

def _jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def _bootstrap(bootstrap, count):
    rows = bootstrap['multipliers']
    if not 0 <= count <= len(rows):
        raise ValueError(f'draws must be between 0 and {len(rows)}')
    clusters = bootstrap['clusters']
    matrix = np.asarray(rows[:count], dtype=float).reshape(count, len(clusters))
    result = {}
    for source in SOURCES:
        indices = sorted((i for i, c in enumerate(clusters) if c['source'] == source),
                         key=lambda i: clusters[i]['origin_proxy'])
        result[source] = ([clusters[i]['origin_proxy'] for i in indices], np.ascontiguousarray(matrix[:, indices]))
    return result


def analyze(bundle, out, draws=2000):
    """Write manuscript CSV tables and paired-voting intervals from a statistics bundle."""
    bundle, out = Path(bundle), Path(out)
    bootstrap = _bootstrap(json.loads((bundle / 'bootstrap.json').read_bytes()), draws)
    versions = {r['row_key']: r for r in _jsonl(bundle / 'versions.jsonl')}
    weights = {w['row_key']: w for w in json.loads((bundle / 'weights.json').read_bytes())}
    selection = json.loads((bundle / 'rq4_selection.json').read_bytes())
    paper_order = [r['condition'] for r in json.loads((bundle / 'coverage.json').read_bytes())]
    tables, paired_votes, primary = defaultdict(list), {}, {}
    dataset_inventory(versions, weights, tables)
    for condition in sorted(paper_order):
        observations = {key: [None]*3 for key in versions}
        path = bundle / 'conditions' / condition / 'observations.jsonl'
        for r in _jsonl(path):
            observations[r['row_key']][r['repeat_index']] = r['observation']
        points = version_points(versions, weights, observations)
        metrics_tables(condition, points, weights, observations, bootstrap, tables)
        first, coverage, paired = rq4_tables(condition, selection, observations, versions, bootstrap, tables)
        paired_votes[condition] = {'difference_cluster_bootstrap_CI': paired}
        paper_tables(condition, versions, weights, observations, points, first, bootstrap, tables)
        summary = tables['condition_summary'][-1]
        coverage.update({k: summary[k] for k in ('planned', 'correct', 'answer_valid', 'probability_valid')})
        coverage.update(condition=condition, responses=summary['response'])
        tables['coverage'].append(dict(sorted(coverage.items())))
        primary[condition] = {k: {m: p[m] for m in ('S', 'accuracy_all_planned', 'CE')}
                              for k, p in points.items() if weights[k]['axis'] == 'visual'}
    primary_tables(primary, weights, bootstrap, tables)
    # Retain the published row order for direct CSV comparisons.
    estimates_order = ('d1', 'clef', 'd3', 'jev_omni', 'autotrust', 'pplx_decider', 'lfm_greedy',
                       'gemma4_greedy', 'qwen35_greedy', 'qwen38_greedy', 'openai_decisions',
                       'typesafe_jev', 'luna_responses_greedy')
    tables['all_estimates'].sort(key=lambda r: estimates_order.index(r['condition']))
    for name in ('common_support_cbs', 'paired_score_comparisons', 'base_call_baselines', 'vote_vs_first_call', 'coverage'):
        tables[name].sort(key=lambda r: paper_order.index(r['condition']))
    out.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        fields = list(dict.fromkeys(k for record in records for k in record))
        with (out / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    (out / 'coverage_and_paired_votes.json').write_text(json.dumps(
        {'RQ4_voting_comparison': paired_votes}, indent=2, allow_nan=False) + '\n')
