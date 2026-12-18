"""Diagnostic for training curriculum design only, known obstacle, no auto boost in training."""
from bench import *
import constraints as C
def run(case):
    x,duration=case
    env,policy=start()
    initial=1. if duration else .8
    obs,_=env.reset(seed=17,options=dict(lane='stairs_20',x=x,y=10.5,pitch=0.,hip=math.pi,cmd=[initial,0.,.19]))
    d=env.data; tau=np.zeros(4);first=top=clear=False;peak_v=0.;peak_pitch=0.
    for k in range(1000):
        env.cmd[0]=1. if k<duration else .8
        r=d.xmat[1].reshape(3,3)
        env.cmd[1]=np.clip(-2.5*math.atan2(r[1,0],r[0,0]),-1.8,1.8)
        obs,_,done,trunc,info=env.step(policy(obs))
        w=np.array([d.body('wheel_'+s).xpos for s in 'LR'])
        peak_v=max(peak_v,info['vx']);peak_pitch=max(peak_pitch,abs(info['pitch_deg']))
        tau=np.maximum(tau,info['constraints']['peak_Nm'])
        if max(abs(w[:,1]-10.5))<1.18 and not done:
            first|=bool(min(w[:,0])>.90 and min(w[:,2])>.144)
            top|=bool(min(w[:,0])>2.58 and max(w[:,0])<3.42 and min(w[:,2])>.224)
            clear|=bool(top and min(w[:,0])>5.7)
        if done or trunc or clear:break
    env.close()
    return dict(mode=C.MODE,gap_mm=round((.80-x)*1000),initial_command_s=duration*.01,first=first,clear=clear,time=(k+1)*.01,max_speed=peak_v,max_pitch=peak_pitch,wheel_peak=max(tau[:2]),hip_peak=max(tau[2:]),end='|'.join(info['termination_reasons']))
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(5) as pool:rows=pool.map(run,[(x,t) for x in [.725,.72,.71,.70,.68,.65] for t in [0,10,20,30,40]])
    with (here/'approach.csv').open('w') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
