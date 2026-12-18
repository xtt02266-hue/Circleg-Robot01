"""Paired V9 replay. Run .venv/bin/python compare.py from cad_v14."""
import os, sys, csv, subprocess, math
from pathlib import Path
root=Path(__file__).resolve().parent
if len(sys.argv)==1:
    from concurrent.futures import ThreadPoolExecutor
    def run(mode):
        subprocess.run([sys.executable,__file__,mode],cwd=root,env=dict(os.environ,RINGLEG_HIP_MODE=mode),check=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run,["rated","burst9","peak12","scale12"]))
    with (root/'comparison.csv').open('w') as f:
        for i,name in enumerate(["rated","burst9","peak12","scale12"]):
            src=root/f'compare_{name}.csv'
            f.writelines(src.read_text().splitlines(True)[int(i>0):])
            src.unlink()
    sys.exit()
from bench import start, np
import constraints as C
assert sys.argv[1]==C.MODE
env,policy=start()
def trial(test,speed=0.,x=.2,height=0.,push=0.):
    lane="stairs_20" if test=="stairs" else "flat"
    low=test=="rise"
    h=.07 if low else .19
    obs,_=env.reset(seed=17,options=dict(x=x,y=env.terrain.LANE_Y[lane],pitch=0.,lane=lane,hip=0 if low else math.pi,drop_dz=height,cmd=[speed,0,h]))
    d=env.data
    n=1100 if lane!='flat' else 600
    x0=float(d.qpos[0])
    max_t=np.zeros(4);burst=0;overrides=0;hits=0;reserve=1.;minmargin=1e9
    first=top=clear=False;peak=0.;pitch=0.;pre=0.;rest=0.
    for k in range(n):
        if test=='rise':env.cmd[2]=np.clip(.07+.25*(k*.01-.48),.07,.19)
        if test=='brake' and k==300:
            env.cmd[0]=0.;x0=float(d.qpos[0]);pre=d.qvel[0]
        if test=='push' and k==100:d.qvel[0]+=push
        if lane!='flat':
            r=d.xmat[1].reshape(3,3)
            env.cmd[1]=np.clip(-2.5*math.atan2(r[1,0],r[0,0]),-1.8,1.8)
        obs,_,done,trunc,info=env.step(policy(obs))
        diag=info['constraints']
        max_t=np.maximum(max_t,diag['peak_Nm'])
        overrides+=sum(diag['speed_priority_overrides'])
        burst+=sum(diag['burst_steps'])
        hits+=sum(diag['budget_hits'])
        reserve=min(reserve,*diag['budget_fraction'])
        minmargin=min(minmargin,math.degrees(diag['margin_rad']))
        pitch=max(pitch,abs(info["pitch_deg"]))
        if test!='brake' or k>=300:peak=max(peak,abs(d.qpos[0]-x0))
        if lane!='flat':
            w=np.array([d.body('wheel_'+s).xpos for s in 'LR'])
            if max(abs(w[:,1]-10.5))<1.18 and not done:
                first|=bool(min(w[:,0])>.90 and min(w[:,2])>.144)
                top|=bool(min(w[:,0])>2.58 and max(w[:,0])<3.42 and min(w[:,2])>.224)
                clear|=bool(top and min(w[:,0])>5.7)
        if done or trunc or clear:break
    return dict(mode=C.MODE,test=test,v=speed,x=x,drop=height,push=push,seconds=(k+1)*.01,end='|'.join(info['termination_reasons']) or 'normal',first=first,clear=clear,hip_peak=max(max_t[2:]),wheel_peak=max(max_t[:2]),burst_axis_steps=burst,budget_hits=hits,min_budget=reserve,overrides=overrides,peak_dx=peak,brake_from=pre,final_h=d.qpos[2],pitch_peak=pitch,margin_deg=minmargin)
cases=[("rise",)]+[("stairs",v,x) for x in [.2,.725] for v in [.4,.6,.8,1.]]+[("brake",v) for v in [-1.2,1.5,2.]]+[("drop",0.,.2,h) for h in [.08,.16,.24]]+[("push",0.,.2,0.,v) for v in [-1.,1.,1.7]]
rows=[trial(*c) for c in cases]
env.close()
with (root/f'compare_{C.MODE}.csv').open('w') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
