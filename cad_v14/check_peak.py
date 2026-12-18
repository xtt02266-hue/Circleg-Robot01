"""One zero-speed software check, not a hardware test."""
import constraints as c
from env import RingLegAllTerrainEnv
import numpy as np
assert c.MODE=='peak5s' and c.WHEEL_MODE=='peak3s'
x=np.array([-1.,-.8,-.5,0.,.5,.8,1.])
for fn,inner,peak in [(c.wheel_map,2.048,4.),(c.hip_map,9.,12.5)]:
    np.testing.assert_allclose(fn(x),[-peak,-.8*inner,-.5*inner,0.,.5*inner,.8*inner,peak])
    np.testing.assert_allclose(fn(fn(x),True),x)
env=RingLegAllTerrainEnv()
np.testing.assert_allclose(env.model.actuator_forcerange[:,1],[4.,4.,12.5,12.5])
l=env._output
trace=[]
for i in range(3200):
    if i%5==0:l.begin()
    tau=np.array([-4.,0.,12.5,0.])
    l.apply(tau,np.zeros(10))
    trace.append(np.abs(tau))
for i,peak,seconds,rated in [(0,4.,3.,2.048),(2,12.5,5.,3.5)]:
    axis=np.array(trace)[:,i]
    ticks=np.flatnonzero(axis>=peak-1e-8)
    slew=np.max(abs(np.diff(np.r_[0.,axis])))/c.DT
    assert len(ticks)==round(seconds/c.DT) and ticks[-1]-ticks[0]+1==len(ticks)
    assert abs(axis[-1]-rated)<1e-6 and slew<=c.SLEW[i]+1.e-6
    print(c.CFG['actuator_order'][i],peak,'Nm',len(ticks),'ticks',len(ticks)*c.DT,'s, final',round(axis[-1],6),'Nm, slew',round(slew,6),'Nm/s')
assert l.remaining[1]==c.ENERGY and l.wheel_remaining[1]==c.WHEEL_ENERGY
env.close()
