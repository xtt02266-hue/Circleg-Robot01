"""Run from cad_v14 with .venv/bin/python -m unittest -v test_constraints."""
import math, unittest
from unittest.mock import patch
import mujoco as mj
import numpy as np
import constraints as C
import motors
from env import EnvConfig,RingLegAllTerrainEnv
from bench import trial,start

class TestLimits(unittest.TestCase):
    def setUp(self):
        self.env=RingLegAllTerrainEnv(EnvConfig(resample_commands=False))
        self.reset()
    def reset(self,**kwargs):
        opts=dict(lane="flat",hip=math.pi,pitch=0.,cmd=[0.,0.,.19])
        opts.update(kwargs)
        return self.env.reset(seed=17,options=opts)
    def tearDown(self):
        self.env.close()
    def test_action_commands_reset(self):
        obs,info=self.reset(cmd=[99,-9,1.])
        np.testing.assert_allclose(self.env.cmd,[2,-3.5,.19])
        self.assertEqual((len(obs),len(info['critic_obs'])),(95,151))
        for x in ([1,2,3],[0,0,0,np.nan],[np.inf]*4):
            with self.assertRaises(ValueError):self.env.step(x)
        self.env.step([10,-10,10,-10])
        np.testing.assert_allclose(self.env._tau_cmd,[.65,-.65,1.6,-1.6])
        self.reset()
        np.testing.assert_allclose(self.env._output.last,0.)
        self.assertFalse(self.env._action_delay_buf)
        for q in C.GUARD:
            with self.assertRaises(ValueError):self.reset(hip=q)
    def test_torque_speed_signed(self):
        for sign in (-1,1):
            for i in (0,2):
                cap,knee,free=motors.curves[i]
                cap=C.CAP[i]
                for speed,target in ((0.,cap),(knee,cap),(free,0.),(free+1,0.)):
                    self.assertAlmostEqual(motors.clip(20*sign,sign*speed,motors.curves[i],C.CAP[i]),sign*target)
                self.assertAlmostEqual(motors.clip(-20*sign,free*sign,motors.curves[i],C.CAP[i]),-sign*(3.5 if i==2 else C.WHEEL_RATED))
            self.assertAlmostEqual(motors.clip(9*sign,194*math.pi/30*sign,motors.hip,3.5),2.*sign)
    def test_speed_override_only_if_infeasible(self):
        l=C.OutputLimiter()
        vel=np.zeros(10)
        for _ in range(40):
            ctrl=np.full(4,13.)
            l.apply(ctrl,vel)
        np.testing.assert_allclose(ctrl,C.CAP)
        vel[list(motors.dofs)]=[80.,-80.,30.,-30.]
        ctrl.fill(9.)
        l.apply(ctrl,vel)
        self.assertEqual(l.overrides,[1,int(C.WHEEL_MAX>C.WHEEL_RATED+C.DELTA[0]),1,int(C.HIP_MAX>3.82)])
        np.testing.assert_allclose(ctrl,[0.,2.048,0.,3.5])
    def test_overload_and_recovery(self):
        lim=C.OutputLimiter()
        velocities=np.zeros(10)
        peak=0.
        for k in range(28000):
            if k%5==0:lim.begin()
            ctrl=np.array([0.,0.,-20.,0.])
            prev=lim.last[2]
            lim.apply(ctrl,velocities)
            peak=max(peak,abs(ctrl[2]))
            self.assertLessEqual(abs(prev-ctrl[2]),.32000001)
            self.assertTrue(0<=lim.remaining[0]<=C.ENERGY)
            self.assertAlmostEqual(lim.remaining[1],C.ENERGY)
            self.assertGreaterEqual(lim.remaining[0]+1e-8,C.reserve(max(0,abs(ctrl[2])-.32)))
        self.assertAlmostEqual(peak,C.HIP_MAX)
        self.assertAlmostEqual(ctrl[2],-3.5)
        for k in range(32000):lim.apply(np.zeros(4),velocities)
        self.assertAlmostEqual(lim.remaining[0],C.ENERGY)
    def test_burst_rate_envelope(self):
        for rpm,expected in [(0,12.5),(38,9.),(85,7.),(135,4.9),(168,3.5),(222,0.)]:
            self.assertAlmostEqual(motors.clip(15,rpm*math.pi/30,motors.hip,12.5),expected)
    def test_soft_and_guard_each_side(self):
        for side in (0,1):
            for sign in (-1,1):
                self.reset()
                q=math.radians(-33 if sign<0 else 213)
                self.assertTrue(sign*C.hip_target(q,sign*9)[0]<0.)
                self.env.data.qpos[7+2*side]=q
                info=self.env.step([0,0,9*sign,9*sign])[-1]
                self.assertGreater(info["constraints"]["hip_soft_hits"][side],0)
                self.assertLessEqual(sign*info["motors"]["applied_Nm"][2+side],0.)
                self.reset()
                self.env.data.qpos[7+2*side]=math.radians(-38.1 if sign<0 else 218.1)
                _,_,term,_,info=self.env.step(np.zeros(4))
                self.assertTrue(term and "hip_guard" in info["termination_reasons"])
    def test_terrain_under_wheel_not_hip(self):
        self.reset(lane='stairs_20',x=.77,y=10.5,hip=math.pi/2)
        self.assertGreater(self.env.data.qpos[0],.80)
        self.assertAlmostEqual(self.env._last_z_ground,0.)
    def test_low_command_stall(self):
        self.reset(lane="stairs_20",x=.2,cmd=[.2,0,.19])
        self.env._stall_steps=179
        _,_,term,_,info=self.env.step(np.zeros(4))
        self.assertTrue(term and "stalled" in info["termination_reasons"])
    def test_mjcf_rejected_if_wrong(self):
        self.env.model.opt.timestep=.001
        with self.assertRaises(ValueError):C.validate(self.env.model)
    def test_independent_force_audit(self):
        env,policy=start()
        original=mj.mj_step
        forces=[np.zeros(4)]
        def audit(model,data):
            original(model,data)
            forces.append(data.actuator_force.copy())
        try:
            with patch.object(mj,'mj_step',audit):
                row=trial(('show',.8,.2,0.),env,policy)
        finally:env.close()
        self.assertTrue(row["clear"] and not row["terminated"])
        self.assertEqual(len(forces),5501)
        rate=np.abs(np.diff(forces,axis=0)).max(axis=0)/C.DT
        self.assertTrue((np.abs(forces)<=np.asarray(C.CAP)+1e-9).all())
        self.assertTrue((rate<=np.asarray(C.SLEW)+1e-9).all())
        self.assertAlmostEqual(max(rate[2:]),row['hip_slew'])
        print("Independent 500 Hz actuator_force audit",rate,"Nm/s")
    def test_reversals_and_saturation(self):
        lim=C.OutputLimiter()
        rng=np.random.default_rng(43)
        for _ in range(3000):
            raw=rng.uniform(-15,15,4)
            vel=rng.uniform(-90,90,10)
            prev=lim.last.copy()
            before=list(lim.overrides)
            lim.apply(raw,vel)
            for i,j in enumerate(motors.dofs):
                self.assertAlmostEqual(raw[i],motors.clip(raw[i],vel[j],motors.curves[i],C.CAP[i]))
                if abs(raw[i]-prev[i])>C.DELTA[i]+1e-9:
                    boundary=motors.clip(prev[i],vel[j],motors.curves[i],C.CAP[i])
                    self.assertGreater(abs(boundary-prev[i]),C.DELTA[i])
                    self.assertEqual(lim.overrides[i],before[i]+1)

if __name__=='__main__':unittest.main()
