"""24 V, output-side SI units. Speed envelope only. Stateful overload protection lives in constraints.py."""
from pathlib import Path
from math import pi
import json
import numpy as np
cfg=json.loads(Path(__file__).with_name('motors.json').read_text())
w,h=cfg['M3508_C620'],cfg['DM_J4310P_2EC']
ratio=w['ring_teeth']/w['drive_teeth']
wheel_peak_reference=w['rotor_peak_Nm']*ratio*w['assumed_efficiency']
wheel_rated=w['rotor_continuous_Nm']*ratio*w['assumed_efficiency']
wheel_peak=json.loads(Path(__file__).with_name('constraints.json').read_text())['wheel']['peak_output_Nm']
if not wheel_rated<=wheel_peak<=wheel_peak_reference:
    raise ValueError('Wheel peak must be between rated torque and the rotor-based estimate')
wheel_loaded=w['rotor_loaded_rpm']/ratio*pi/30
wheel_power=wheel_rated*wheel_loaded
wheel=(wheel_peak,wheel_power/wheel_peak,w['rotor_no_load_rpm']/ratio*pi/30)
# 24 V chart, output flange. Zero-torque endpoint extrapolated.
torques,rpms=np.array(h['output_Nm_rpm_24V']).T
assert np.all(np.diff(torques)>0) and np.all(np.diff(rpms)<0)
rated=h['rated_output_Nm']
hip_limit=min(h['peak_output_Nm'],torques[-1])
# Positive power tapers along the curve. Braking retains up to rated torque.
rpm_grid=rpms[::-1].copy()
torque_grid=torques[::-1].copy()
hip=(hip_limit,float(np.interp(hip_limit,torques,rpms))*pi/30,rpms[0]*pi/30)
curves=(wheel,wheel,hip,hip)
limits=(wheel_peak,)*2+(hip_limit,)*2
dofs=(7,9,6,8)
def clip(tau,omega,curve,software_limit):
    ceiling,knee,free=curve
    if curve==hip:
        if software_limit<=rated and (tau*omega<=0 or abs(omega)<=168*pi/30):
            ceiling=rated
        elif abs(omega)>knee:
            ceiling=float(np.interp(abs(omega)*30/pi,rpm_grid,torque_grid))
            if tau*omega<=0:
                ceiling=max(rated,ceiling)
    elif abs(omega)>knee:
        # Preserve the original continuous-drive envelope at and above loaded rpm.
        if abs(omega)<=wheel_loaded:
            ceiling=wheel_power/abs(omega)
        elif tau*omega>0:
            ceiling=wheel_rated*max(0.,(free-abs(omega))/(free-wheel_loaded))
        else:
            ceiling=wheel_rated
    bound=min(software_limit,ceiling)
    return min(bound,max(-bound,tau))
def telemetry(ctrl,vel):
    rates=[float(vel[j]) for j in dofs]
    rpm=[v*30/pi for v in rates]
    return dict(output_rpm=rpm,rotor_rpm=[rpm[0]*ratio,rpm[1]*ratio,rpm[2]*h['internal_reduction'],rpm[3]*h['internal_reduction']],
                applied_Nm=ctrl.copy(),output_W=[float(t)*v for t,v in zip(ctrl,rates)])
