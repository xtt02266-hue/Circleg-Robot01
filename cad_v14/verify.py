import constraints as C
from bench import *
import mujoco as mj
from imageio_ffmpeg import count_frames_and_secs
a,p=start()
b,_=start(True)
def check(env):
    m=env.model
    assert np.allclose(m.actuator_forcerange[:,1],C.CAP)
    assert np.allclose(m.jnt_range[[1,3],:],np.radians([[-40,220]]*2),atol=5e-5)
    with (here/'parts.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==312+5
    assert abs(sum(float(r['mass_g']) for r in rows if r['assumption']=='added proxy')-1000)<1e-5
    assert abs(m.body_mass.sum()*1000-sum(float(r['mass_g']) for r in rows))<.001
    assert abs(sum(float(r['mass_g']) for r in rows if r['part'].startswith(('4310P','M3508','OutputHub')))-890)<1e-6
    print('Mass kg',m.body_mass.sum(),'including 4 motors 890 g and shared 1000 g electronics reserve')
    for rpm,torque in [(0,9),(168,3.5),(194,2),(222,0)]:
        assert abs(motors.clip(9,rpm*math.pi/30,motors.hip,9)-torque)<1e-5
for env in [a,b]:check(env)
for attr in ['body_mass','body_ipos','body_inertia','body_iquat','jnt_range','dof_armature','actuator_ctrlrange','actuator_forcerange']:
    np.testing.assert_allclose(getattr(a.model,attr),getattr(b.model,attr),atol=1e-12,rtol=0)
for m in (a.model,b.model):
    for i in range(m.ngeom):
        if m.geom(i).name.startswith('paint_'):assert m.geom_contype[i]==m.geom_conaffinity[i]==0
def replay(env):
    frames=[]
    trial(('show',.8,.2,0.),env,p,lambda k,info:frames.append(env.data.qpos.copy()))
    return np.array(frames)
f,g=replay(a),replay(b)
print('11 s trajectory max qpos difference',np.max(abs(f-g)))
np.testing.assert_allclose(f,g,atol=1e-8,rtol=0)
# Derivative of U(theta)/2 from virtual work on the symmetric lift path.
# Pitch fixed, wheel centers and absolute spin fixed. No active wheel torque.
m,d=a.model,a.data
with (here/'gravity.csv').open('w') as stream:
    w=csv.writer(stream);w.writerow(['angle_deg','hip_height_mm','com_x_mm','com_z_mm','equivalent_Nm_per_hip','V9_ff_Nm'])
    for deg in range(181):
        q=math.radians(deg)
        mj.mj_resetData(m,d)
        d.qpos[:3]=[.06*math.sin(q),0,.13-.06*math.cos(q)]
        d.qpos[7:]=q
        mj.mj_forward(m,d)
        tau=(.06*(math.cos(q)*d.qfrc_bias[0]+math.sin(q)*d.qfrc_bias[2])+sum(d.qfrc_bias[6:]))/2
        row=[deg,d.qpos[2]*1000,d.subtree_com[1,0]*1000,d.subtree_com[1,2]*1000,tau,.9*math.sin(q)]
        w.writerow(row)
        if deg%45==0:print('quasistatic',*[round(x,5) for x in row])
a.close();b.close()
count,secs=count_frames_and_secs(str(here/'RingLeg-V14.mp4'))
assert count==240 and abs(secs-9.6)<.05
print('Video decoded',count,secs)
