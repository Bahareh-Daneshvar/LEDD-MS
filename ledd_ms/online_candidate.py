"""Reversible integration. Unchanged H, R, original alarm decisions and component claims.
When R==H the single shared ranking describes this one reference.
"""
from .feature_rule import current_alternative
from .monitor import DmaxMonitor

class AlignedMonitor(DmaxMonitor):
    def step(self,chunk):
        record=super().step(chunk)
        if not record['started']:return record
        d=record['explanation']
        r=d['current'] if 'current' in d else d['shared']
        z=current_alternative(self._detector.base,chunk)
        assert z['native']==r['ranking'] and z['reference']==r['source']
        r['ranking_before']=r['ranking']
        r['ranking']=z['maximum']
        return record
