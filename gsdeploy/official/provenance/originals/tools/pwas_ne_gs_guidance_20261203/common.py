from tools.gs_pwas_20261203.common import ROOT,read,write,sha
from tools.pwas_non_enumerative_20261203.domain import Domain
import numpy as np
import json,hashlib
OUT=ROOT/'experiments/pwas-ne-gs-guidance-20261203'
OLD=ROOT/'experiments/pwas-non-enumerative-20261203'
SEEDS=[26120311,26120312,26120313]
METHODS=['PWAS-NE-R','PWAS-NE-P','PWAS-NE-F','PWAS-NE-PF']
SCENES=['H1','H2']
STEPS=(.04,.08,.10,.16,.20,.25,.40,.50,.60,.80,1.)
def identity(d,x):
    return candidate_identity(d,d.decode(x))
def candidate_identity(d,c):
    data=[tuple(c['replicas'].get(m,0) for m in d.models),tuple(round(c['routing'][t].get(m,0),10) for t,m in d.edges)]
    return hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()
def label(r):return max(r['Vmax']-1.,1. if r['unused_replicas'] else -1.)
def rank(r):return (max(0.,r['Vmax']-1.),len(r['unused_replicas']),-r['U'])
class Meter:
    def __init__(self):self.times={}
    def add(self,key,value):self.times[key]=self.times.get(key,0.)+value

def prior(d,scene):
    from tools.unified_predictor_20261202.registry import load
    from tools.gs_pwas_v5_20261203.quality import Quality
    from tools.workprior_core_ablation_20261203.prior import WorkPrior
    return WorkPrior(d,load()[0],scene,Quality(d,scene),'Full',Meter())
