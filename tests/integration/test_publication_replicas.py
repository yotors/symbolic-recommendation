"""Two actual control-service processes share the same job store."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import socket
import subprocess
import sys
import time
import threading
from pathlib import Path

from recommendation.tests.integration.test_counted_mining import request as mining_request
from recommendation.tests.integration.test_publication_http import call
from recommendation.tests.integration.test_publication_jobs import jobs


class _ResourceSampler:
    """Sample Linux RSS and CPU for both service process trees (shared RSS may repeat)."""
    def __init__(self, roots):
        self.roots=set(roots); self.stop=threading.Event(); self.seen={}; self.cpu=0
        self.peak_rss=0; self.thread=threading.Thread(target=self._run,daemon=True)

    def _sample(self):
        processes={}
        for path in Path('/proc').iterdir():
            if not path.name.isdigit(): continue
            try:
                data=(path/'stat').read_text(); fields=data[data.rfind(')')+2:].split()
                pid=int(path.name); parent=int(fields[1]); ticks=int(fields[11])+int(fields[12])
                start=int(fields[19]); rss=int((path/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                processes[pid]=(parent,ticks,start,rss)
            except (OSError,ValueError,IndexError):
                continue
        selected=set(self.roots)
        while True:
            enlarged=selected|{pid for pid,(parent,_,_,_) in processes.items() if parent in selected}
            if enlarged==selected: break
            selected=enlarged
        rss=0
        for pid in selected & processes.keys():
            _,ticks,start,resident=processes[pid]; rss+=resident; key=(pid,start)
            old=self.seen.get(key, ticks if pid in self.roots else 0)
            self.cpu+=max(0,ticks-old); self.seen[key]=ticks
        self.peak_rss=max(self.peak_rss,rss)

    def _run(self):
        while not self.stop.wait(.2): self._sample()

    def start(self):
        self._sample(); self.thread.start()

    def finish(self):
        self.stop.set(); self.thread.join(timeout=2); self._sample()
        return {'sampled_cpu_seconds':round(self.cpu/os.sysconf('SC_CLK_TCK'),3),
                'peak_summed_rss_mib':round(self.peak_rss/(1024*1024),1)}


def test_two_processes_share_mining_capacity(jobs,tmp_path):
    from recommendation.app.server import Lab, fixture
    lab=Lab(data=fixture())
    try:
        model=lab.serving_model()
    finally:
        lab.close()
    template=tmp_path/'template.json'; template.write_text(json.dumps(model))
    env={**os.environ,'SCORER_DATABASE_URL':jobs.dsn,'SCORER_SERVICE_OWNER':'replica-test',
         'SCORER_SERVICE_TOKEN':'replica-scoring-token-32-bytes-long',
         'SCORER_DELETION_KEY_HEX':'11'*32,'SCORER_MINING_TEMPLATE':str(template),
         'SCORER_PUBLISH_TOKEN':'replica-publishing-token-32-bytes-long',
         'SCORER_BUNDLE_SIGNING_KEY_HEX':'22'*32, 'SCORER_JOB_ADDRESS_SPACE_MB':'4096'}
    processes=[]; clients=[]
    try:
        for index in range(2):
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
            log=open(tmp_path/f'replica-{index}.log','wb')
            process=subprocess.Popen([sys.executable,'-m','recommendation.cli.scoring_control','--port',str(port)],
                env=env,stdout=log,stderr=log)
            processes.append((process,log)); client=(port,env['SCORER_PUBLISH_TOKEN'],jobs,None)
            for _ in range(150):
                try:
                    status,_=call(client,'GET','/v1/recommendation/mining-jobs/not-present')
                    if status==404: break
                except OSError:
                    pass
                assert process.poll() is None, (tmp_path/f'replica-{index}.log').read_text()
                time.sleep(.1)
            else:
                raise AssertionError('replica failed to start')
            clients.append(client)
        first=mining_request(); first['mining_run_id']='replica-one'
        second=mining_request(); second['mining_run_id']='replica-two'
        started=time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            duplicate=list(pool.map(lambda client:call(client,'POST','/v1/recommendation/mining-jobs',
                                                       first,key='replica-one'),clients))
        assert all(status in (200,202) for status,_ in duplicate)
        assert call(clients[1],'POST','/v1/recommendation/mining-jobs',second,key='replica-two')[0] in (200,202)
        maximum=0; saw_running=False
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            with jobs._db() as db:
                active=db.execute("SELECT count(*) FROM recommendation_job_workers WHERE kind='mining'").fetchone()[0]
            maximum=max(maximum,active); saw_running |= active==1
            assert active<=1
            states=[jobs.get(owner='replica-test',kind='mining',job_id=id)['state']
                    for id in ('replica-one','replica-two')]
            assert 'failed' not in states, states
            if states==['succeeded','succeeded']: break
            time.sleep(.2)
        else:
            raise AssertionError(f'two-replica jobs did not complete: {states}')
        assert saw_running and maximum==1
        elapsed=time.monotonic()-started
        print(json.dumps({'replicas':2,'mining_jobs':2,'maximum_concurrent_mining_workers':maximum,
                          'wall_seconds':round(elapsed,3),'completed_jobs_per_second':round(2/elapsed,4)}))
        from recommendation.integrations.rule_artifacts import prepare_source_rows
        from recommendation.integrations.rule_hash import source_facts_hash, scoring_input_hash
        from recommendation.integrations.scoring_response import POLICY, SERIALIZER
        from recommendation.tests.integration.test_scoring_contract import _request
        mined=jobs.get(owner='replica-test',kind='mining',job_id='replica-one')['result']
        bundle=mined['runtime_bundle']; built_model=json.loads(bundle['model_json'])
        selected=next(rule for rule in built_model['point_rules'] if rule['premises']==[['topic','topic:3']])
        row=next(row for row in prepare_source_rows(built_model,version=1) if row['subject']==selected['id'])
        with jobs._db() as db:
            strength,confidence=db.execute('SELECT %s::real::double precision,%s::real::double precision',
                (row['stvStrength'],row['stvConfidence'])).fetchone()
        row={**row,'id':'123','namespace':'rules:global','ruleVersion':7,'ruleStatus':'active',
             'stvStrength':strength,'stvConfidence':confidence}
        build={'contract_version':'mindplex-rule-publication.v1','publication_id':'replica-build',
            'source':{'mining_run_id':'replica-one','dataset_id':first['dataset']['dataset_id'],
                      'dataset_sha256':first['dataset_sha256']},'rule_library':{'namespace':'rules:global','version':7},
            'serializer_version':SERIALIZER,'scoring_policy_version':POLICY,
            'source_facts_hash':source_facts_hash([row],version=7,count=1),'rule_rows':[row],
            'rule_bindings':[{'candidate_id':selected['id'],'source_fact_id':'123','rule_id':selected['id']}],
            'runtime_bundle':bundle,'limits':{'max_duration_ms':120000}}
        assert call(clients[0],'POST','/v1/recommendation/rule-library-builds',build,key='replica-build')[0]==202
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            built=jobs.get(owner='replica-test',kind='build',job_id='replica-build')
            if built['state'] in ('failed','succeeded'): break
            time.sleep(.2)
        assert built['state']=='succeeded', built
        descriptor=built['result']
        from recommendation.tests.integration.test_mindplex_facts import _fact
        score,_=_request()
        score['candidate_post_ids']=[str(index) for index in range(1,11)]
        for index in range(2,11):
            score['candidate_content_facts'].append(_fact(str(index+1),'content','Inheritance',
                f'post:{index}',None,'topic:3' if index%2 else 'topic:2',1,1))
        score['hydration']['candidate_content']['fact_count']=10
        score['serializer_version']=SERIALIZER; score['scoring_policy_version']=POLICY
        score['rule_library']={key:descriptor[key] for key in ('namespace','version','artifact_id','sha256')}
        score['limits']={'execution_timeout_ms':15000,'max_derivations':20000}
        score['input_hash']=scoring_input_hash(score)
        score_clients=[(client[0],env['SCORER_SERVICE_TOKEN'],jobs,None) for client in clients]
        def send_scoring(pair):
            client,run=pair
            body={**score,'score_run_id':run}
            before=time.monotonic()
            status,value=call(client,'POST','/v1/recommendation/score-slates',body,key=run)
            return status,round(time.monotonic()-before,3),value
        sampler=_ResourceSampler([process.pid for process,_ in processes]); sampler.start()
        serial=send_scoring((score_clients[0],'replica-serial'))
        start_parallel=time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            parallel=list(pool.map(send_scoring,[(score_clients[0],'replica-a'),(score_clients[1],'replica-b')]))
        parallel_wall=time.monotonic()-start_parallel
        resources=sampler.finish()
        assert serial[0] in (200,504), serial
        if serial[0]==200: assert any(row['status']=='proved' for row in serial[2]['results'])
        for status,_,value in parallel:
            assert status in (200,504), (status,value)
            if status==200: assert any(row['status']=='proved' for row in value['results'])
        print(json.dumps({'scoring_replicas':2,'slate_candidates':10,'serial_status':serial[0],'serial_seconds':serial[1],
            'parallel_statuses':[item[0] for item in parallel],
            'parallel_request_seconds':[item[1] for item in parallel],
            'parallel_wall_seconds':round(parallel_wall,3),
            'successful_per_second':round(sum(item[0]==200 for item in parallel)/parallel_wall,4),
            'resource_scope':'two scorer process trees during serial and parallel requests; RSS sums shared pages',
            **resources}))
        # Kill the actual replica supervising a running worker. The surviving
        # process may release the job only once that recorded group disappears.
        victim=mining_request(); victim['mining_run_id']='replica-crash'
        assert call(clients[0],'POST','/v1/recommendation/mining-jobs',victim,key='replica-crash')[0]==202
        deadline=time.monotonic()+20
        parent_pid=None
        while time.monotonic()<deadline:
            with jobs._db() as db:
                worker=db.execute("SELECT process_group FROM recommendation_job_workers WHERE job_id='replica-crash'").fetchone()
            if worker and worker[0]:
                try:
                    stat=(__import__('pathlib').Path('/proc')/str(worker[0])/'stat').read_text()
                    parent_pid=int(stat[stat.rfind(')')+2:].split()[1])
                except (FileNotFoundError,ProcessLookupError):
                    pass
                if parent_pid in [process.pid for process,_ in processes]: break
            time.sleep(.1)
        assert parent_pid in [process.pid for process,_ in processes], 'running worker was not recorded'
        victim_index=next(i for i,(process,_) in enumerate(processes) if process.pid==parent_pid)
        processes[victim_index][0].kill(); processes[victim_index][0].wait(timeout=5)
        survivor=clients[1-victim_index]
        following=mining_request(); following['mining_run_id']='replica-after-crash'
        assert call(survivor,'POST','/v1/recommendation/mining-jobs',following,key='replica-after-crash')[0]==202
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            crashed=jobs.get(owner='replica-test',kind='mining',job_id='replica-crash')
            following_state=jobs.get(owner='replica-test',kind='mining',job_id='replica-after-crash')
            with jobs._db() as db:
                active=db.execute("SELECT count(*) FROM recommendation_job_workers WHERE kind='mining'").fetchone()[0]
            assert active<=1
            if crashed['state']=='failed' and following_state['state']=='succeeded': break
            time.sleep(.2)
        else:
            raise AssertionError(f'crash recovery did not finish: {crashed}, {following_state}')
        print(json.dumps({'crashed_replica_recovered':True,'failed_inflight_job':crashed['state'],
                          'next_job':following_state['state']}))
    finally:
        # Only terminate groups whose live leader is still a direct child of
        # one of the test's service processes; never kill a recycled PID.
        live_parents={process.pid for process,_ in processes if process.poll() is None}
        with jobs._db() as db:
            groups=db.execute('SELECT process_group FROM recommendation_job_workers WHERE process_group IS NOT NULL').fetchall()
        for (group,) in groups:
            try:
                stat=(Path('/proc')/str(group)/'stat').read_text()
                fields=stat[stat.rfind(')')+2:].split()
                if int(fields[1]) in live_parents and int(fields[2])==group:
                    os.killpg(group,9)
            except (OSError,ValueError,IndexError):
                pass
        for process,log in processes:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=5)
            log.close()
