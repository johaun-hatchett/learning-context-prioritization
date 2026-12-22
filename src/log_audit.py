"""Audit local logs with the actual parser; no model calls or raw log export.

Records coverage of the released main-study accepted trials, plus logged attempts
whose prompt identifies an analyzed condition. Logs may contain resumed/duplicate
runs. Attempt counts are log-observed, not a complete collection rejection rate.
"""
import gzip,hashlib,json,re
from collections import Counter
import numpy as np
from .paper_analysis import STUDY,MODELS,RELEASE,condition_inventory
from lcv.estimate.trials import parse_ranked_strategies


def audit():
    contexts=list(map(json.loads,(STUDY/'outputs/contexts.jsonl').read_text().splitlines()))
    normal=lambda s:' '.join(s.split())
    profiles={normal(' '.join(c['observation'] for c in row['characteristics'])):k for k,row in enumerate(contexts)}
    with gzip.open(RELEASE,'rt') as f:records={r['path']:r for r in map(json.loads,f)}
    summary={'scope':'Local low-effort solo/pair logs; only aggregate audit is released. No collection-wide rejection rate is inferred.', 'models':{}}
    for model in MODELS:
        root=STUDY/'runs'/model/'reasoning-low'
        support=np.load(root/'solo-policies/targeted.npz')['support'].tolist()
        edges=set(map(tuple,json.loads((root/'pair-policies/design.json').read_text())['indices']))
        main={path:r for path,r in records.items() if path.startswith(str(root.relative_to(STUDY))+'/') and ('baseline-trials/' in path or '/solo-policies/' in path or any(f'targeted-{a:02d}-{b:02d}-trials/' in path for a,b in edges))}
        matched=set(); valid_matched=set();counts=Counter();hashes={}
        # Every prompt retains a full strategy permutation; unique orders can be
        # counted without writing potentially identifying profile text.
        orders=set()
        for role in ['solo','pair']:
            log=root/f'{role}-policies/llm_interactions.log'
            if not log.exists():continue
            raw=log.read_text();hashes[str(log.relative_to(STUDY))]=hashlib.sha256(raw.encode()).hexdigest()
            chunks=re.split(r'^\d\d:\d\d:\d\d\s+INFO\s+lcv\.estimate\.llm trial (\d+)\s*\n',raw,flags=re.M)
            for trial,chunk in zip(chunks[1::2],chunks[2::2]):
                counts['all_logged_attempts']+=1
                if '----- PROMPT -----\n' not in chunk or '\n----- RESPONSE -----\n' not in chunk:
                    counts['malformed_log_records']+=1;continue
                prompt,response=chunk.split('----- PROMPT -----\n',1)[1].split('\n----- RESPONSE -----\n',1)
                blocks=re.findall(r'LEARNER \d+: (.*?)(?=\n\s*LEARNER \d+:|\n\s*Which strategies)',prompt,re.S)
                ids=[profiles.get(normal(block)) for block in blocks]
                if any(v is None for v in ids):counts['unknown_profile_attempts']+=1;continue
                if len(ids)==0:folder=root/'pair-policies/tmp/baseline-trials';limit=500
                elif len(ids)==1:folder=root/f'solo-policies/tmp/targeted-{ids[0]:02d}-trials';limit=50
                elif len(ids)==2 and tuple(ids) in edges:folder=root/f'pair-policies/tmp/targeted-{ids[0]:02d}-{ids[1]:02d}-trials';limit=50
                else:counts['other_condition_attempts']+=1;continue
                if int(trial)>=limit:counts['outside_analyzed_trial_prefix']+=1;continue
                counts['analyzed_condition_logged_attempts']+=1
                parsed=parse_ranked_strategies(response,support);chosen=parsed[:5]
                valid=len(chosen)==5 and len(set(chosen))==5 and set(chosen)<=set(support)
                counts['valid_first_five' if valid else 'invalid_first_five']+=1
                counts['parsed_longer_than_five']+=int(len(parsed)>5)
                key=str((folder/f'trial-{int(trial):03d}.json').relative_to(STUDY))
                if key in main:
                    valid_matched.add(key)
                    if chosen==main[key]['strategies']:matched.add(key)
                order=prompt.rsplit('STRATEGIES: ',1)[-1].strip().split(', ')
                if len(order)==22 and set(order)==set(support):
                    counts['recoverable_strategy_orders']+=1;orders.add(tuple(order))
        summary['models'][model]={**dict(counts),'main_released_records':len(main), 'accepted_records_matching_logged_response':len(matched),
            'accepted_trial_ids_with_any_logged_attempt':len(valid_matched),'distinct_logged_strategy_orders':len(orders),'log_sha256':hashes,
            'coverage_definition':'A match requires analyzed prompt profile identities, trial ID, and the same ordered first-five parsed strategies as the released record. Duplicate log attempts are not separate covered records.'}
    (STUDY/'data/log-audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    # Enumerate each condition, retaining the trial archive's original checksum.
    manifest=json.loads((STUDY/'data/manifest.json').read_text());conditions=Counter(str(__import__('pathlib').Path(path).parent) for path in records)
    manifest['conditions']=condition_inventory(list(conditions.items()))
    manifest['main_analysis_records']=sum(r['main_released_records'] for r in summary['models'].values())
    manifest['other_released_records']=len(records)-manifest['main_analysis_records']
    manifest['inventory_note']='Main = 3 x (64 solos x 50 + 448 groups x 50 + 500 generic). Other conditions include extra cached pairs and reasoning checks; see explicit paths.'
    (STUDY/'data/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':audit()
