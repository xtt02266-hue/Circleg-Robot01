"""Run with MuJoCo + NumPy. Does not require CAD."""
from pathlib import Path
import json, numpy as np, mujoco as mj
here=Path(__file__).resolve().parent
for suffix in ['','_front10','_rear10']:
 data=json.loads((here/f'inertia{suffix}.json').read_text())
 for filename in [f'RingLeg16{suffix}.urdf',f'allterrain_pro{suffix}.xml']:
  model=mj.MjModel.from_xml_path(str(here/filename))
  d=mj.MjData(model)
  assert model.nbody==6
  for k,b in data.items():
   t=model.body(k);R=np.zeros(9);mj.mju_quat2Mat(R,t.iquat);R=R.reshape(3,3)
   np.testing.assert_allclose(t.mass,b['mass'],atol=1e-8)
   np.testing.assert_allclose(t.ipos,b['com_m'],atol=1e-8)
   np.testing.assert_allclose(R@np.diag(t.inertia)@R.T,b['tensor_kg_m2'],atol=1e-7)
  for deg in [-40,0,45,90,135,180,220]:
   a=np.deg2rad(deg)
   for s in 'LR':d.joint('hip_'+s).qpos[:]=a
   mj.mj_forward(model,d)
   for side,sign in [('L',1),('R',-1)]:
    xyz=d.body('wheel_'+side).xpos-d.body('base').xpos
    np.testing.assert_allclose(xyz,[-.06*np.sin(a),sign*.1175,.06*np.cos(a)],atol=1e-8)
    np.testing.assert_allclose(model.joint('spin_'+side).axis,[0,1,0])
  mj.mj_resetData(model,d)
  for k in range(500):mj.mj_step(model,d)
  assert np.isfinite(d.qpos).all()
  print(filename,'mass',model.body_mass.sum(),'dofs',model.nv,'joints',model.njnt,'ok')
