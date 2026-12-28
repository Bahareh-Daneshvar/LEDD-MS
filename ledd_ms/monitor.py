"""Explicit public entry point for both profiles. No global patch or monitoring data on import."""
from .common import DmaxModel
from .dual_monitor import DualMonitor
from .paper import PaperMonitor
from .readout import DiagnosticMonitor,Explanation
from .online import draw_indices
import numpy as np

class MaxDual(DualMonitor):
    def _fit(self,h,i,f):
        m=DmaxModel(np.vstack(h[:f]),self.seed+i,0.)
        c=np.vstack(h[f:])
        bank=m.describe(c[draw_indices(self.seed+i,len(c),self.m,32)]) if m.k else None
        return (i,f,len(h)-f),m,bank,m.flags(c)

class MaxDiagnostic(DiagnosticMonitor):
    def __init__(self,initial,seed=42):
        initial=np.asarray(initial,float)
        self.base=MaxDual(initial,seed=seed)
        self.H=Explanation(self.base.H[1],np.vstack(initial[4:]),self.base.m,0)
        self.R=self.H

class DmaxMonitor(PaperMonitor):
    """Single change in channel D, applied to the calibration bank, incoming blocks and refits."""
    def __init__(self,initial,seed=42):
        self._detector=MaxDiagnostic(initial,seed=seed)

__all__=['DmaxMonitor','PaperMonitor']
