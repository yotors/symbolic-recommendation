"""Measure one global mine and multiple full-slate proof-scoring jobs.

This local MIND replay does not call the Mindplex knowledge database. Mining is
global across the training population, not a user-specific mining operation.
"""
import argparse
import faulthandler
import gzip
import json
import os
import platform
import threading
import time
from pathlib import Path

os.environ.setdefault('RECOMMENDATION_DISABLE_DEFAULT_LAB', '1')

from ..app.server import Lab
from ..cli.realtime_probe import ProcessTreeSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--config-artifact', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--slate-size', type=int, default=40)
    parser.add_argument('--training-events', type=int, help='retain only this many earliest training exposures')
    parser.add_argument('--stack-interval', type=int, default=0, help='periodically dump stacks to diagnose slow stages')
    parser.add_argument('--serving-model', type=Path, help='measure scoring using this existing frozen model; skip mining')
    args = parser.parse_args()
    if args.output.exists(): raise ValueError('Refusing to overwrite results')
    if args.jobs < 2 or not 2 <= args.slate_size <= 40: raise ValueError('Invalid job count or slate size')
    if args.training_events is not None and args.training_events < 1: raise ValueError('Invalid training event count')
    faulthandler.enable()
    if args.stack_interval: faulthandler.dump_traceback_later(args.stack_interval, repeat=True)
    start = time.monotonic()
    stage = {'name': 'loading local replay', 'start': start}
    stop = threading.Event()
    def heartbeat():
        while not stop.wait(30):
            print(json.dumps({'stage': stage['name'], 'elapsed_seconds':round(time.monotonic()-stage['start'], 1)}), flush=True)
    threading.Thread(target=heartbeat, daemon=True).start()
    sampler = ProcessTreeSampler(os.getpid(), 1.0)
    sampler.start()
    lab = None
    report = {'scope':'Local MIND replay; no Mindplex KB, network, persistence, concurrent users or AWS measurements.',
              'host':{'platform':platform.platform(), 'logical_cpus':os.cpu_count()},
              'data':str(args.data), 'slate_size':args.slate_size, 'jobs':[]}
    def checkpoint():
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2)+'\n')
        temporary.replace(args.output)
    try:
        with gzip.open(args.data, 'rt') as stream: data = json.load(stream)
        if args.training_events is not None:
            data['events'] = data['events'][:args.training_events]
        artifact = json.loads(args.config_artifact.read_text())
        config = artifact['result']['config']
        selected = [c for c in data['tests'] if len(c['candidates']) >= args.slate_size]
        seen = set(); cases = []
        for case in selected:
            if case['user'] not in seen:
                seen.add(case['user']); cases.append(case)
            if len(cases) == args.jobs: break
        if len(cases) != args.jobs: raise ValueError('Not enough distinct full slates')
        report['input_load_seconds'] = time.monotonic()-start
        report['population'] = {'training_exposures':len(data['events']), 'articles':len(data['articles']),
                                'evaluation_impressions':len(data['tests']),
                                'history_sizes':[len(c.get('history',[])) for c in cases]}
        checkpoint()
        stage.update(name=('loading frozen scorer' if args.serving_model else 'cold global mining and worker compilation'), start=time.monotonic())
        print(json.dumps({'stage': stage['name'], 'population':report['population']}), flush=True)
        mine = Lab.mine
        def timed_mine(self):
            t = time.monotonic()
            result = mine(self)
            report['cold_mining_seconds'] = time.monotonic()-t
            return result
        Lab.mine = timed_mine
        try:
            lab = (Lab(data, serving_model=json.loads(args.serving_model.read_text()), serving_only=True)
                   if args.serving_model else Lab(data, config=config))
        finally:
            Lab.mine = mine
        report['lab_startup_seconds'] = time.monotonic()-stage['start']
        report['rules'] = {'point':len(lab.mined_rules), 'pair':len(lab.pair_rules)}
        checkpoint()
        for i, case in enumerate(cases):
            stage.update(name=f'scoring job {i+1}/{len(cases)}', start=time.monotonic())
            candidates = case['candidates'][:args.slate_size]
            contexts = {article:case.get('candidate_context',{}).get(article,{}) for article in candidates}
            rows = lab.score(case['user'], candidates=candidates, contexts=contexts, limit=0, cache_result=False)
            if len(rows) != len(candidates): raise RuntimeError('Full slate was not scored')
            profile = lab._last_live_score_profile
            report['jobs'].append({'seconds':time.monotonic()-stage['start'], 'candidates':len(rows),
                                   'possible_candidate_pairs':len(rows)*(len(rows)-1)//2,
                                   'evaluated_candidate_pairs':profile.get('pair_plan',{}).get('unordered_comparisons',0),
                                   'proof_profile':profile})
            checkpoint()
            print(json.dumps({'stage':stage['name'], 'seconds':round(report['jobs'][-1]['seconds'],3)}), flush=True)
        if not args.serving_model:
            stage.update(name='warm global remine, no new events', start=time.monotonic())
            print(json.dumps({'stage':stage['name']}), flush=True)
            mined = lab.mine()
            report['unchanged_warm_remine_seconds'] = time.monotonic()-stage['start']
            report['warm_mining_result'] = mined
        else:
            report['serving_model'] = str(args.serving_model)
        report['completed'] = True
    finally:
        if args.stack_interval: faulthandler.cancel_dump_traceback_later()
        if lab is not None: lab.close()
        stop.set()
        report['wall_seconds'] = time.monotonic()-start
        report['resources'] = sampler.stop()
        checkpoint()
    print(json.dumps({k:v for k,v in report.items() if k not in ('resources','warm_mining_result')}, indent=2), flush=True)


if __name__ == '__main__': main()
