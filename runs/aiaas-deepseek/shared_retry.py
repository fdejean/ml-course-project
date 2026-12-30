"""Thread-shared admission and in-process HTTP 429 recovery (no provider bodies)."""
import math
import threading
import time
from email.utils import parsedate_to_datetime


def retry_after(headers, wall_time):
    """Support Retry-After seconds/date and retry-after-ms; ignore invalid values."""
    delays=[]
    for name in ('retry-after','Retry-After'):
        raw=headers.get(name)
        if raw is None: continue
        try: value=float(raw)
        except (TypeError,ValueError):
            try: value=parsedate_to_datetime(raw).timestamp()-wall_time
            except (TypeError,ValueError,OverflowError): continue
        if math.isfinite(value): delays.append(max(0,value))
    raw=headers.get('retry-after-ms')
    try:
        value=float(raw)/1000
        if math.isfinite(value): delays.append(max(0,value))
    except (TypeError,ValueError): pass
    return max(delays,default=0)


class SharedRetry:
    def __init__(self,create,clock=time.monotonic,sleep=time.sleep,wall=time.time,log=print):
        self.create=create;self.clock=clock;self.sleep=sleep;self.wall=wall;self.log=log
        self.lock=threading.Lock()
        self.blocked_until=0.;self.next_start=0.;self.spacing=0.;self.epochs=0
        self.successes=0;self.last_heartbeat=-float('inf')

    def wait(self):
        while True:
            with self.lock:
                now=self.clock();delay=max(self.blocked_until,self.next_start)-now
                if delay<=0:
                    self.next_start=now+self.spacing
                    return
                heartbeat=now-self.last_heartbeat>=30
                if heartbeat:self.last_heartbeat=now
            if heartbeat:self.log(f'HEARTBEAT shared request cooldown remaining={delay:.0f}s',flush=True)
            self.sleep(min(delay,30))

    def throttle(self,exc):
        response=getattr(exc,'response',None)
        headers=getattr(response,'headers',{}) or {}
        delay_from_server=retry_after(headers,self.wall())
        with self.lock:
            now=self.clock()
            # Concurrent rejected in-flight requests belong to one throttle epoch.
            new_epoch=now>=self.blocked_until
            if new_epoch:
                self.epochs+=1
                self.spacing=min(10,max(1,self.spacing*1.5))
                self.successes=0
            delay=max(delay_from_server,min(900,60*2**min(self.epochs-1,4)))
            self.blocked_until=max(self.blocked_until,now+delay)
        if new_epoch:self.log(f'THROTTLE HTTP 429 shared_cooldown={delay:.0f}s dispatch_spacing={self.spacing:.2f}s',flush=True)

    def __call__(self,**kwargs):
        while True:
            self.wait()
            try: response=self.create(**kwargs)
            except Exception as exc:
                if getattr(exc,'status_code',None)!=429: raise
                self.throttle(exc)
                continue  # 429 does not consume a document-generation retry.
            with self.lock:
                if self.clock()>=self.blocked_until:
                    self.successes+=1
                    if self.successes>=100:
                        self.successes=0;self.epochs=max(0,self.epochs-1)
                        self.spacing=max(.05,self.spacing*.8) if self.spacing else 0
            return response
