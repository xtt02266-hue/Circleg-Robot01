"""Output-side limits shared by MJCF generation, training, and evaluation (SI)."""
from pathlib import Path
import json, os
from math import radians, isfinite, ceil
import numpy as np
if __package__:
    from . import motors
else:
    import motors

CFG=json.loads(Path(__file__).with_name("constraints.json").read_text())
HIP=CFG["hip"]
TERM=CFG["termination"]
SOFT,GUARD,HARD=[tuple(map(radians,HIP[k])) for k in ("soft_deg","episode_deg","xml_deg")]
CMD=np.array([CFG["command"][k] for k in ("vx_m_s","yaw_rad_s","height_m")])
SLEW=(CFG["wheel_slew_Nm_s"],)*2+(CFG["hip_slew_Nm_s"],)*2
DT=1./CFG["physics_hz"]
DECIMATION=CFG["physics_hz"]//CFG["policy_hz"]
DELTA=tuple(v*DT for v in SLEW)
OVERLOAD=HIP["overload"]
MODE=os.environ.get("RINGLEG_HIP_MODE",OVERLOAD["default"])
HIP_MAX,ACTION_SCALE=OVERLOAD["modes"][MODE]
RATED=motors.rated
if not (RATED<=HIP_MAX<=motors.hip_limit and 0<ACTION_SCALE<=motors.hip_limit):
    raise ValueError("Invalid simulation torque mode")
WHEEL=CFG["wheel"]
WHEEL_MODE=os.environ.get("RINGLEG_WHEEL_MODE",WHEEL["default"])
WHEEL_RATED=motors.wheel_rated
WHEEL_MAX={"rated":WHEEL_RATED,"peak3s":motors.wheel_peak}[WHEEL_MODE]
CAP=(WHEEL_MAX,)*2+(HIP_MAX,)*2
XML_CAP=(WHEEL_RATED,)*2+(RATED,)*2
WHEEL_KNEE=WHEEL["action_knee"]
WHEEL_BEND=WHEEL_KNEE*WHEEL_RATED
WHEEL_OUTER=(WHEEL_MAX-WHEEL_BEND)/(1.-WHEEL_KNEE)
def wheel_map(x,inverse=False):
    if inverse:
        return np.sign(x)*np.where(abs(x)<=WHEEL_BEND,abs(x)/WHEEL_RATED,WHEEL_KNEE+(abs(x)-WHEEL_BEND)/WHEEL_OUTER)
    return np.sign(x)*np.where(abs(x)<=WHEEL_KNEE,abs(x)*WHEEL_RATED,WHEEL_BEND+(abs(x)-WHEEL_KNEE)*WHEEL_OUTER)

KNEE=OVERLOAD['action_knee']
INNER=OVERLOAD['inner_gain_Nm']
BEND=INNER*KNEE
OUTER=(ACTION_SCALE-BEND)/(1.-KNEE)
def hip_map(x, inverse=False):
    if MODE!='peak5s':
        return x/ACTION_SCALE if inverse else x*ACTION_SCALE
    if inverse:
        return np.sign(x)*np.where(abs(x)<=BEND,abs(x)/INNER,KNEE+(abs(x)-BEND)/OUTER)
    return np.sign(x)*np.where(abs(x)<=KNEE,INNER*abs(x),BEND+OUTER*(abs(x)-KNEE))

def normalized_request(torque,scales):
    norm=torque/scales
    if WHEEL_MODE=="peak3s":norm[:2]=wheel_map(torque[:2],True)
    if MODE=='peak5s':norm[2:]=hip_map(torque[2:],True)
    return norm

def reserve(torque,rated=RATED,d=DELTA[2]):
    """Torque-squared seconds including a slew-compliant ramp back to rated."""
    if torque<=rated:return 0.
    n=ceil((torque-rated)/d)
    return DT*n*(torque*torque-rated*rated-torque*d*(n-1)+d*d*(n-1)*(2*n-1)/6)

# Allocate a full stationary plateau plus the two nominal 160 Nm/s ramps.
PEAK=motors.hip_limit
PEAK_SECONDS=OVERLOAD['peak_plateau_s']
PLATEAU_BUDGET=(PEAK**2-RATED**2)*PEAK_SECONDS
UP=reserve((ceil(PEAK/DELTA[2])-1)*DELTA[2])
DOWN=reserve(PEAK-DELTA[2])
ENERGY=PLATEAU_BUDGET+UP+DOWN
if not (isfinite(ENERGY) and PEAK_SECONDS>0):raise ValueError('Invalid simulated overload allowance')

WHEEL_SECONDS=WHEEL["peak_plateau_s"]
WHEEL_PLATEAU=(motors.wheel_peak**2-WHEEL_RATED**2)*WHEEL_SECONDS
WHEEL_UP=reserve((ceil(motors.wheel_peak/DELTA[0])-1)*DELTA[0],WHEEL_RATED,DELTA[0])
WHEEL_DOWN=reserve(motors.wheel_peak-DELTA[0],WHEEL_RATED,DELTA[0])
WHEEL_ENERGY=WHEEL_PLATEAU+WHEEL_UP+WHEEL_DOWN
if not (isfinite(WHEEL_ENERGY) and WHEEL_SECONDS>0 and WHEEL_ENERGY>0):
    raise ValueError("Invalid wheel overload allowance")
def affordable(torque,remaining,rated,step):
    if torque<=rated or reserve(torque,rated,step)<=remaining:return torque
    lo,hi=rated,torque
    for _ in range(34):
        mid=(lo+hi)*.5
        if reserve(mid,rated,step)>remaining:hi=mid
        else:lo=mid
    return lo

if not (HARD[0]<GUARD[0]<SOFT[0]<0<np.pi<SOFT[1]<GUARD[1]<HARD[1]):
    raise ValueError("Hip bounds must nest around 0 and pi")
if (CFG["policy_hz"],CFG["physics_hz"])!=(100,500) or not 0<CFG["tau_lpf_alpha"]<=1:
    raise ValueError("V9 policy requires 100/500 Hz and a valid filter coefficient")
if not all(isfinite(v) and v>0 for v in SLEW+CAP) or CMD.shape!=(3,2) or not np.all(np.isfinite(CMD)) or np.any(CMD[:,0]>=CMD[:,1]):
    raise ValueError("Invalid limits")

def command(values):
    x=np.asarray(values,dtype=float)
    if x.shape!=(3,) or not np.isfinite(x).all():
        raise ValueError("Expected finite [vx, yaw_rate, height]")
    return np.clip(x,CMD[:,0],CMD[:,1])

def hip_target(q,request):
    # Beyond soft boundary do not let an outward actor command overpower the spring.
    if q<=SOFT[0]:
        spring=HIP["spring_Nm_rad"]*(SOFT[0]-q)
        return max(request,0.)+spring,spring
    if q>=SOFT[1]:
        spring=HIP["spring_Nm_rad"]*(q-SOFT[1])
        return min(request,0.)-spring,spring
    return request,0.

def validate(model):
    if not np.isclose(model.opt.timestep,DT,rtol=0,atol=1e-12):
        raise ValueError("Wrong timestep")
    if [model.actuator(i).name for i in range(model.nu)]!=CFG["actuator_order"]:
        raise ValueError("Incorrect actuator order")
    indices=model.actuator_trnid[:,0]
    if tuple(model.jnt_dofadr[indices])!=motors.dofs or tuple(model.jnt_qposadr[indices])!=(8,10,7,9):
        raise ValueError("Incorrect joint order")
    if not (model.actuator_forcelimited.all() and model.actuator_ctrllimited.all() and model.jnt_limited[indices[2:]].all()):
        raise ValueError("Required limits disabled")
    np.testing.assert_allclose(model.actuator_gear[:,0],1)
    np.testing.assert_allclose(model.actuator_forcerange,np.outer(XML_CAP,[-1,1]))
    np.testing.assert_allclose(model.actuator_ctrlrange,np.outer(motors.limits,[-1,1]))
    np.testing.assert_allclose(model.jnt_range[indices[2:]],[HARD,HARD],atol=1e-10)
    np.testing.assert_allclose(model.numeric("motor_envelope").data,[*motors.wheel,*motors.hip])
    np.testing.assert_allclose(model.numeric("control_contract").data,[*SLEW,*SOFT,*GUARD])

class OutputLimiter:
    """Maintain torque over policy boundaries, with diagnostics for every 2 ms."""
    def __init__(self):
        self.remaining=[ENERGY,ENERGY]
        self.wheel_remaining=[WHEEL_ENERGY,WHEEL_ENERGY]
        self.last=np.zeros(4)
        self.begin()
    def begin(self):
        self.wheel_burst_steps=[0,0]
        self.wheel_budget_hits=[0,0]
        self.burst_steps=[0,0]
        self.budget_hits=[0,0]
        self.peak=[0.]*4
        self.rate=[0.]*4
        self.speed=[0.]*4
        self.slew_hits=[0]*4
        self.clip_hits=[0]*4
        self.overrides=[0]*4
        self.soft_hits=[0]*2
        self.guard_hit=False
        self.qmin=[float('inf')]*2
        self.qmax=[-float('inf')]*2
        self.energy=[0.]*4
    def angles(self,qpos):
        for i,j in enumerate((7,9)):
            q=float(qpos[j])
            self.qmin[i]=min(q,self.qmin[i])
            self.qmax[i]=max(q,self.qmax[i])
            if q<=GUARD[0] or q>=GUARD[1]:self.guard_hit=True
    def apply(self,ctrl,vel):
        for i,j in enumerate(motors.dofs):
            prev=float(self.last[i])
            omega=float(vel[j])
            raw=float(ctrl[i])
            requested=motors.clip(raw,omega,motors.curves[i],CAP[i])
            step=DELTA[i]
            limited=min(prev+step,max(prev-step,requested))
            # The feasible interval can shrink abruptly during an impact. Never
            # preserve positive drive outside the new speed envelope to meet slew.
            applied=motors.clip(limited,omega,motors.curves[i],CAP[i])
            if i<2:
                rated,capacity,remaining=WHEEL_RATED,WHEEL_ENERGY,self.wheel_remaining
                hits,bursts=self.wheel_budget_hits,self.wheel_burst_steps
            else:
                rated,capacity,remaining=RATED,ENERGY,self.remaining
                hits,bursts=self.budget_hits,self.burst_steps
            side=i%2
            amount=abs(applied)
            if amount>rated:
                safe=max(abs(prev)-step,affordable(amount,remaining[side],rated,step))
                if safe<amount:
                    hits[side]+=1
                    applied=safe if applied>0 else -safe
                bursts[side]+=int(abs(applied)>rated+1e-8)
            left=remaining[side]+(rated**2-applied**2)*DT
            if left < -1.e-7:raise RuntimeError("Overload budget exhausted")
            remaining[side]=min(capacity,max(0.,left))
            change=abs(applied-prev)
            self.clip_hits[i]+=int(abs(requested-raw)>1e-10)
            self.slew_hits[i]+=int(abs(requested-limited)>1e-10)
            self.overrides[i]+=int(change>step+1e-10)
            self.rate[i]=max(self.rate[i],change/DT)
            self.peak[i]=max(self.peak[i],abs(applied))
            self.speed[i]=max(self.speed[i],abs(omega))
            self.energy[i]+=abs(applied*omega)*DT
            ctrl[i]=self.last[i]=applied
    def report(self):
        return dict(wheel_mode=WHEEL_MODE,wheel_burst_steps=self.wheel_burst_steps,
                    wheel_budget_hits=self.wheel_budget_hits,
                    wheel_budget_fraction=[v/WHEEL_ENERGY for v in self.wheel_remaining],
                    hip_mode=MODE,burst_steps=self.burst_steps,budget_hits=self.budget_hits,
                    budget_fraction=[v/ENERGY for v in self.remaining],peak_Nm=self.peak,peak_slew_Nm_s=self.rate,peak_rad_s=self.speed,
                    slew_hits=self.slew_hits,torque_clip_hits=self.clip_hits,
                    speed_priority_overrides=self.overrides,abs_work_J=self.energy,
                    hip_min_rad=self.qmin,hip_max_rad=self.qmax,hip_soft_hits=self.soft_hits,
                    hip_guard=self.guard_hit,margin_rad=min(min(self.qmin)-HARD[0],HARD[1]-max(self.qmax)))
