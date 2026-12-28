"""Small public interface to the locked paper profile."""
from .readout import DiagnosticMonitor

def confirmation(z):
    if not z['started']:
        return None
    display=z['display']
    def evidence(key,order,report):
        native=z[key]
        return dict(source=native['reference'],K=native['K'],ranking=order,
                    component=native.get('region'),component_status=native['status'],
                    support=report['status'],supported_features=report['supported'])
    name='current' if display['distinct_reference'] else 'shared'
    result={name:evidence('R',display['recent_order'],z['recent_report'])}
    if display['distinct_reference']:
        result['historical']=evidence('H',display['historical_order'],z['historical_report'])
    if display['dominant_pair'] is not None:
        result['pair_evidence']=display['dominant_pair']
    return result

class PaperMonitor:
    def __init__(self,initial,seed=42,*,fixed=False):
        self._detector=DiagnosticMonitor(initial,seed,fixed=fixed)
    def step(self,chunk):
        event=self._detector.step(chunk)
        r={k:event[k] for k in ('t','K','source','action','screen','candidate','full','active',
                 'started','constant_changes','calibration_flags','historical_constant_changes')}
        r['scorable']=r['full'] is not None
        if not r['scorable']:
            r.update(candidate=None,started=None,active=None)
        r['explanation']=confirmation(event)
        return r
