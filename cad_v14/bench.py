from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from env import RingLegAllTerrainEnv,EnvConfig
from policy import PureNumpyOnnxPolicy
from hold import Park
import numpy as np, math,csv,motors
here=Path(__file__).resolve().parent
def start(detail=False):
    env=RingLegAllTerrainEnv(EnvConfig(episode_steps=6200,resample_commands=False,enable_stall_termination=False),xml_path=here/('visual.xml' if detail else 'allterrain.xml'))
    policy=PureNumpyOnnxPolicy(here/'v9_reference.onnx')
    return env,policy
def trial(case,env,policy,frame=None):
    task,v,x,pitch=case
    d=env.data
    lane='stairs_20' if task in ('stairs','show') else 'flat'
    sit=task in ('show','lift','sit','sit_park')
    h=.07 if sit else .19
    drive=task!='show' and task!='lift'
    obs,_=env.reset(seed=17,options=dict(lane=lane,x=x,y=env.terrain.LANE_Y[lane],pitch=pitch,hip=0. if sit else math.pi,cmd=[v if drive else 0.,0.,h]))
    x0=d.qpos[0]
    park=Park()
    maximum=np.zeros(4)
    rates=np.zeros(4)
    overrides=0
    margin=math.inf
    hits=0
    n=6000 if task in ('sit','sit_park','stand','stand_park') else (1100 if lane!='flat' else 600)
    xs=[];speeds=[];peak=0;top=False;first=False;clear=False
    for k in range(n):
        t=k/100
        if not drive:
            env.cmd[2]=np.clip(.07+.25*(t-.48),.07,.19)
            env.cmd[0]=np.clip(2*(t-1.65),0,v)
        if task.endswith('park'):env.cmd[0]=park.correction(d,True)
        if lane!='flat':
            r=d.xmat[1].reshape(3,3)
            env.cmd[1]=np.clip(-2.5*math.atan2(r[1,0],r[0,0]),-1.8,1.8)
        obs,_,done,trunc,info=env.step(policy(obs))
        diag=info['constraints']
        np.maximum(maximum,diag['peak_Nm'],out=maximum)
        np.maximum(rates,diag['peak_slew_Nm_s'],out=rates)
        overrides+=sum(diag['speed_priority_overrides'])
        margin=min(margin,diag['margin_rad'])
        hits+=sum(diag['hip_soft_hits'])
        xs.append(d.qpos[0]-x0);speeds.append(d.qvel[0])
        peak=max(peak,abs(info['pitch_deg']))
        if lane!='flat':
            w=np.array([d.body('wheel_'+s).xpos for s in 'LR'])
            if max(abs(w[:,1]-10.5))<1.18 and not done:
                first|=bool(min(w[:,0])>.90 and min(w[:,2])>.144)
                top|=bool(min(w[:,0])>2.58 and max(w[:,0])<3.42 and min(w[:,2])>.224)
                clear|=bool(top and min(w[:,0])>5.7)
        if frame:frame(k,info)
        if done or trunc or (clear and task=='stairs'):break
    return dict(task=task,v=v,x=x,pitch=pitch,seconds=len(xs)/100,terminated=done,first=first,top=top,clear=clear,dx=xs[-1],x_peak=max(map(abs,xs)),end_speed=np.mean(speeds[-100:]),final_z_mm=d.qpos[2]*1000,pitch_peak_deg=peak,wheel_max=max(maximum[:2]),hip_max=max(maximum[2:]),wheel_slew=max(rates[:2]),hip_slew=max(rates[2:]),overrides=overrides,soft_hits=hits,margin_deg=math.degrees(margin),reasons='|'.join(info['termination_reasons']))
def evaluate(case):
    env,pol=start()
    row=trial(case,env,pol)
    env.close()
    print(*[round(float(x),4) if type(x)!=str else x for x in row.values()],flush=True)
    return row
if __name__=='__main__':
    from multiprocessing import Pool
    cases=[('show',.8,.2,0.),('lift',0.,.2,0.),('forward',1.,.2,0.),('reverse',-.7,.2,0.)]
    cases+=[('stairs',v,x,0.) for v in [.2,.4,.6,.8,1.] for x in [.2,.725]]
    cases+=[(mode,0.,.2,p) for mode in ['stand','stand_park','sit','sit_park'] for p in [0.,-.08,.08]]
    with Pool(5) as pool: rows=pool.map(evaluate,cases)
    with (here/'bench.csv').open('w') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
