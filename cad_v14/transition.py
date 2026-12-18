"""Controlled paired flat-floor height changes at zero commanded speed."""
from bench import *
def test(case):
    stand,assist,pitch=case
    e,p=start()
    initial=.19 if stand else .07
    obs,_=e.reset(seed=17,options=dict(lane='flat',x=.2,pitch=pitch,hip=math.pi if stand else 0.,cmd=[0.,0.,initial]))
    d=e.data
    x=d.qpos[0]
    xs=[];tilt=[];park=Park()
    for i in range(600):
        e.cmd[0]=park.correction(d,assist)
        e.cmd[2]=np.clip(initial+(-1 if stand else 1)*.25*max(0.,i*.01-.48),.07,.19)
        obs,_,done,trunc,inf=e.step(p(obs))
        xs.append(d.qpos[0]-x);tilt.append(inf["pitch_deg"])
        if done:break
    res=dict(motion='lower' if stand else 'rise',park=assist,initial_pitch=pitch,peak_m=max(map(abs,xs)),dx_m=xs[-1],max_pitch_deg=max(map(abs,tilt)),z_mm=d.qpos[2]*1000,fallen=done)
    e.close()
    return res
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as pool: rows=pool.map(test,[(s,a,t) for s in [False,True] for a in [False,True] for t in [0.,.08,-.08]])
    with (here/'transition.csv').open('w') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
