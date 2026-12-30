import sys
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone
import pytest
sys.path.insert(0,str(Path('runs/aiaas-deepseek').resolve()))
from shared_retry import SharedRetry,retry_after

class RateLimit(Exception):
    status_code=429
    def __init__(self,headers=None):
        self.response=SimpleNamespace(headers=headers or {})

class Clock:
    now=0.
    def clock(self):return self.now
    def sleep(self,n):self.now+=n

def wrapper(create):
    c=Clock()
    return SharedRetry(create,clock=c.clock,sleep=c.sleep,wall=lambda:0,log=lambda *a,**k:None),c

def test_retry_after_forms():
    assert retry_after({'Retry-After':'123'},0)==123
    assert retry_after({'retry-after-ms':'2500'},0)==2.5
    assert retry_after({'Retry-After':'Thu, 01 Jan 1970 00:02:00 GMT'},0)==120
    assert retry_after({'Retry-After':'NaN'},0)==0
    assert retry_after({'Retry-After':'invalid secret'},0)==0

def test_rate_limit_does_not_exhaust_document_attempts():
    calls=[]
    def create(**kw):
        calls.append(kw)
        if len(calls)<=8:raise RateLimit({'Retry-After':'120'})
        return 'ok'
    retry,c=wrapper(create)
    assert retry(model='same')=='ok'
    assert len(calls)==9 and c.now>=8*120
    assert all(x=={'model':'same'} for x in calls)

def test_shared_gate_and_no_storm_escalation():
    retry,c=wrapper(lambda **kw:'ok')
    retry.throttle(RateLimit({'Retry-After':'180'}))
    retry.throttle(RateLimit())
    assert retry.epochs==1 and retry.blocked_until==180
    retry.wait();assert c.now==180
    retry.wait();assert c.now>=181

def test_auth_and_other_errors_are_not_retried():
    class Denied(Exception):status_code=401
    def create(**kw):raise Denied('never logged')
    retry,c=wrapper(create)
    with pytest.raises(Denied):retry()
    assert c.now==0

def test_heartbeat_and_stop_after_success():
    retry,c=wrapper(lambda **kw:'ok')
    logs=[];retry.log=lambda *a,**k:logs.append(a[0])
    retry.throttle(RateLimit({'Retry-After':'95'}))
    assert retry()=='ok'
    assert c.now>=95 and any('HEARTBEAT' in x for x in logs)
