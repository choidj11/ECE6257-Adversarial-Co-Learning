"""Collect and format bounded execution feedback without exposing test oracles."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from sandbox_fusion import run_code, RunCodeRequest

PROFILER = Path(__file__).with_name('profile_probe.py').read_text()


def collect_feedback(code, probes, target_function=None):
    started=time.monotonic()
    script=(f'SOURCE={str(code)!r}\nTESTS={list(map(str,probes))!r}\n'
            f'TARGET_FUNCTION={target_function!r}\n'+PROFILER)
    try:
        response=run_code(RunCodeRequest(code=script, language='python', run_timeout=10),
                          max_attempts=1, client_timeout=20)
        lines=(response.run_result.stdout or '').splitlines()
        messages=[line[len('__A1_FEEDBACK__'):] for line in lines if line.startswith('__A1_FEEDBACK__')]
        result=json.loads(messages[-1]) if messages else {'error':str(response.status)}
    except Exception as error:
        result={'error':type(error).__name__}
    result['execution_seconds']=time.monotonic()-started
    return result


def format_feedback(trace, variant, tokenizer, max_tokens=384):
    selected={}
    if variant == 'E6':
        verdicts=trace.get('probe_verdicts',{})
        returns=trace.get('last_returns',{})
        failed=next((int(i) for i in verdicts if i in returns),None)
        if failed is not None:
            record=returns[str(failed)]
            selected['observed_failure']={
                'probe':failed,'verdict':'assertion_failed',
                **{key:record[key] for key in ('function','line','inputs','return') if key in record}}
        else:
            failures=[entry for entry in trace.get('snapshots',[])
                      if entry.get('kind') == 'exception']
            if failures:
                failure=failures[0]
                failed=failure.get('probe')
                selected['exception']={key:failure[key] for key in
                    ('probe','function','line','error','container','length','index','missing_key','inputs')
                    if key in failure}
        changes=[entry for entry in trace.get('changes',[]) if entry.get('changes',0)
                 and (failed is None or entry.get('probe') == failed)]
        if changes:
            change=max(changes,key=lambda entry: entry.get('changes',0))
            selected['value_change']={key:change[key] for key in
                ('probe','line','condition','variable','first','last') if key in change}
        elif failed is None:
            condition=next((entry for entry in trace.get('snapshots',[])
                            if entry.get('kind') == 'condition'),None)
            if condition:
                selected['branch_state']={key:condition[key] for key in
                    ('probe','line','condition','locals') if key in condition}
        if trace.get('error'):
            selected['collection_error']=trace['error']
        prefix='\n\nExecution clue (actual candidate values; expected answers withheld):\n'
        while True:
            content=prefix+json.dumps(selected,separators=(',',':'),ensure_ascii=True)
            tokens=len(tokenizer.encode(content,add_special_tokens=False))
            if tokens <= max_tokens:
                return content,tokens
            if 'branch_state' in selected and 'locals' in selected['branch_state']:
                selected['branch_state'].pop('locals')
            elif 'value_change' in selected and 'condition' in selected['value_change']:
                selected['value_change'].pop('condition')
            elif 'observed_failure' in selected and 'inputs' in selected['observed_failure']:
                selected['observed_failure'].pop('inputs')
            elif 'exception' in selected and 'inputs' in selected['exception']:
                selected['exception'].pop('inputs')
            elif 'branch_state' in selected:
                selected.pop('branch_state')
            elif 'value_change' in selected:
                selected.pop('value_change')
            elif 'observed_failure' in selected or 'exception' in selected:
                selected.pop('observed_failure' if 'observed_failure' in selected else 'exception')
            else:
                return '',0
    if variant == 'E5':
        failures=[entry for entry in trace.get('snapshots',[])
                  if entry.get('kind') == 'exception']
        changes=[entry for entry in trace.get('changes',[]) if entry.get('changes',0)]
        # A failure accompanied by a variable trajectory is more explanatory
        # than an earlier failure with only an exception name.
        failure=(max(enumerate(failures), key=lambda pair: (
            any(change.get('probe') == pair[1].get('probe') for change in changes),
            'index' in pair[1], -pair[0]))[1] if failures else None)
        if failure:
            selected['failure']={key:failure[key] for key in
                ('probe','function','line','error','container','length','index','missing_key','inputs','locals')
                if key in failure}
        if failure:
            changes=[entry for entry in changes if entry.get('probe') == failure.get('probe')]
        if changes:
            changes.sort(key=lambda entry: (
                abs(entry.get('line',0)-failure.get('line',0)) if failure else 0,
                entry.get('argument',False), -entry.get('changes',0)))
            change=changes[0]
            selected['value_change']={key:change[key] for key in
                ('probe','line','condition','variable','first','last') if key in change}
        else:
            conditions=[entry for entry in trace.get('snapshots',[])
                        if entry.get('kind') == 'condition' and
                        (not failure or entry.get('probe') == failure.get('probe'))]
            condition=(min(conditions,key=lambda entry: abs(entry.get('line',0)-failure.get('line',0)))
                       if failure and conditions else conditions[0] if conditions else None)
            if condition:
                selected['branch_state']={key:condition[key] for key in
                    ('probe','line','condition','locals') if key in condition}
        if trace.get('error'):
            selected['collection_error']=trace['error']
        prefix='\n\nExecution clue (candidate values only; no expected answers):\n'
        while True:
            content=prefix+json.dumps(selected,separators=(',',':'),ensure_ascii=True)
            tokens=len(tokenizer.encode(content,add_special_tokens=False))
            if tokens <= max_tokens:
                return content,tokens
            if 'failure' in selected and 'locals' in selected['failure']:
                selected['failure'].pop('locals')
            elif 'failure' in selected and 'inputs' in selected['failure']:
                selected['failure'].pop('inputs')
            elif 'branch_state' in selected and 'locals' in selected['branch_state']:
                selected['branch_state'].pop('locals')
            elif 'value_change' in selected and 'condition' in selected['value_change']:
                selected['value_change'].pop('condition')
            elif 'branch_state' in selected:
                selected.pop('branch_state')
            elif 'value_change' in selected:
                selected.pop('value_change')
            elif 'failure' in selected:
                selected.pop('failure')
            else:
                return '',0
    if variant == 'E4':
        failures=[entry for entry in trace.get('snapshots',[])
                  if entry.get('kind') == 'exception']
        changes=[entry for entry in trace.get('changes',[]) if entry.get('changes',0)]
        changes.sort(key=lambda entry: (entry.get('probe') not in
                     {failure.get('probe') for failure in failures},
                     entry.get('argument',False), -entry.get('changes',0)))
        if failures:
            failure=failures[0]
            selected['failure']={key:failure[key] for key in
                ('probe','function','line','error','container','length','index','missing_key')
                if key in failure}
        if changes:
            change=changes[0]
            selected['value_change']={key:change[key] for key in
                ('probe','line','variable','first','last','changes') if key in change}
        if trace.get('error'):
            selected['collection_error']=trace['error']
        prefix='\n\nExecution clue from fixed probes (no expected answers):\n'
        while True:
            content=prefix+json.dumps(selected,separators=(',',':'),ensure_ascii=True)
            tokens=len(tokenizer.encode(content,add_special_tokens=False))
            if tokens <= max_tokens:
                return content,tokens
            if 'value_change' in selected:
                selected.pop('value_change')
            elif 'failure' in selected:
                selected.pop('failure')
            else:
                return '',0
    if variant in ('E1','E3'):
        selected.update({k:trace.get(k) for k in ('branch_total','branch_covered')})
        selected['covered_arcs']=trace.get('covered_arcs',[])[:12]
        selected['missing_arcs']=trace.get('missing_arcs',[])[:12]
    if variant in ('E2','E3'):
        snapshots=trace.get('snapshots',[])
        failures=[entry for entry in snapshots if entry.get('kind') == 'exception']
        failed_probes={entry.get('probe') for entry in failures}
        changed=sorted(trace.get('changes',[]),
            key=lambda entry: (entry.get('probe') not in failed_probes,
                               -entry.get('changes',0)))
        context=[entry for entry in snapshots if entry.get('kind') != 'exception']
        # Keep space for both the failure and the variable trajectory.
        selected['runtime_values']=(failures[:2]+changed[:2]+context)[:4]
    if trace.get('error'):
        selected['collection_error']=trace['error']
    prefix='\n\nExecution feedback from fixed probes (line numbers refer to Candidate code; expected test answers are withheld):\n'
    while True:
        text=prefix+json.dumps(selected,separators=(',',':'),ensure_ascii=True)
        tokens=len(tokenizer.encode(text,add_special_tokens=False))
        if tokens <= max_tokens:
            return text,tokens
        reducible=[key for key,value in selected.items() if isinstance(value,list) and value]
        if reducible:
            longest=max(reducible,key=lambda k:len(json.dumps(selected[k])))
            selected[longest].pop()
        else:
            return prefix+'{"collection_error":"feedback too long"}',len(tokenizer.encode(prefix))+12


def collect_batch(codes, probes, target_functions=None):
    if target_functions is None:
        target_functions = [None] * len(codes)
    if len(codes) != len(probes) or len(codes) != len(target_functions):
        raise ValueError('codes, probes, and target_functions must have equal length')
    with ThreadPoolExecutor(max_workers=4) as executor:
        return list(executor.map(collect_feedback,codes,probes,target_functions))
