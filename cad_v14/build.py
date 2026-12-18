"""Regenerate SI-unit MJCFs from cached CAD integrals. No CAD runtime needed."""
from pathlib import Path
import xml.etree.ElementTree as ET
import json,csv,math
import numpy as np
import motors, constraints as C
here=Path(__file__).resolve().parent
cfg=json.loads((here/'parameters.json').read_text())
data=json.loads((here/'integrals.json').read_text())
origins={'base':[0,0,0],'carrier_L':[0,117.5,0],'wheel_L':[0,117.5,60],
         'carrier_R':[0,-117.5,0],'wheel_R':[0,-117.5,60]}
def vec(v):return ' '.join(f'{x:.12g}' for x in v)
def props(suffix=''):
    entries={k:[] for k in origins}
    entries_data=list(data)
    for b in cfg['additional_boxes']:
        dim=np.asarray(b['size_mm'],float)
        entries_data.append(dict(name=b['name'],group=b['group'],com_mm=b['center_mm'],mass=b['mass_g'],
                         inertia_per_kg_mm2=np.diag((dim@dim-dim**2)/12)))
    for p in entries_data:
        name=p['name'].removeprefix('Left_')
        if 'mass' in p:
            g=p['mass'];source='added proxy'
        else:
            kind=next(k for k in [*cfg['mass_g'],*cfg['density_g_cm3']] if name.startswith(k))
            if kind in cfg['mass_g']:
                g=cfg['mass_g'][kind];source='mass_g/'+kind
            else:
                g=p['volume_mm3']*.001*cfg['density_g_cm3'][kind];source='density_g_cm3/'+kind
        for s in ([1,-1] if p['name'].startswith('Left_') or p['group']!='base' else [1]):
            group=p['group']
            key=group if group=='base' else group+('_L' if s==1 else '_R')
            mirror=np.diag([1,s,1])
            x=(mirror@p['com_mm']-origins[key])*.001
            I=mirror@p['inertia_per_kg_mm2']@mirror.T*(g*1e-9)
            entries[key].append((name if s==1 else name+'_mirror',g/1000,x,I,source))
    inert={}
    with (here/f'parts{suffix}.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['body','part','mass_g','local_X_mm','local_Y_mm','local_Z_mm','assumption'])
        for key,rows in entries.items():
            mass=sum(r[1] for r in rows)
            com=sum(r[1]*r[2] for r in rows)/mass
            I=np.zeros((3,3))
            for name,m,x,J,source in rows:
                d=x-com
                I+=J+m*((d@d)*np.eye(3)-np.outer(d,d))
                writer.writerow([key,name,round(m*1000,5),*np.round(x*1000,5),source])
            eig=np.linalg.eigvalsh(I)
            assert eig[0]>0 and sum(eig[:2])>eig[2]
            inert[key]=dict(mass=mass,com_m=com.tolist(),tensor_kg_m2=I.tolist())
            print(key,round(mass,5),np.round(com*1000,3),np.round(np.diag(I),6))
    print('total kg',sum(b['mass'] for b in inert.values()))
    (here/f'inertia{suffix}.json').write_text(json.dumps(inert,indent=2))
    return inert
assert sum(b['mass_g']*(1 if b['group']=='base' else 2) for b in cfg['additional_boxes'])==cfg['electronics_budget_g']==1000
assert cfg['mass_g']['4310P']+cfg['mass_g']['OutputHub']==325
inert=props()
pal={'stripe':'.95 .96 .92','rubber':'.105 .14 .18','shell':'.69 .78 .84','dark':'.14 .21 .27','teal':'.04 .54 .52',
     'blue':'.24 .31 .38','amber':'.93 .52 .12','metal':'.60 .70 .76'}
def make(name,terrain=False,detail=False,legacy=False):
    root=ET.parse(here/'templates'/('terrain.xml' if terrain else 'legacy.xml')).getroot()
    root.set('model',name)
    assets=root.find('asset')
    world=root.find('worldbody')
    if detail:
        ET.SubElement(assets,'texture',type='skybox',builtin='gradient',rgb1='.24 .40 .53',rgb2='.84 .90 .96',width='512',height='3072')
        assets.find("texture[@name='grid']").attrib.update(rgb1='.56 .65 .71',rgb2='.63 .71 .78')
        world.find('light').attrib.update(type='directional',dir='-.5 .3 -1',diffuse='.65 .61 .56',castshadow='true')

    # One convex shell collider keeps the existing shell-contact sensor working.
    verts=[]
    for x,z,r,start in [(25,90,40,0),(-25,90,40,90),(-53,-33,12,180),(53,-33,12,270)]:
        for a in np.linspace(start,start+90,9):
            for y in (-85,85):
                verts.extend([.001*(x+r*math.cos(math.radians(a))),.001*y,.001*(z+r*math.sin(math.radians(a)))])
    ET.SubElement(assets,'mesh',name='case_hull',vertex=vec(verts))
    shell=root.find(".//geom[@name='shell']")
    shell.attrib.clear()
    shell.attrib.update(name='shell',type='mesh',mesh='case_hull',rgba='0 0 0 0' if detail else '.68 .77 .82 1')
    if not terrain and not legacy:
        ref=ET.parse(here/'templates'/'terrain.xml')
        root.remove(root.find('actuator'));root.append(ref.find('actuator'))
    root.find('option').set('timestep',str(C.DT))
    for j in root.iter('joint'):
        if j.get('name','').startswith('hip'):j.set('range',vec(C.HARD))
    for b in root.iter('body'):
        key=b.get('name'); prop=inert[key]
        I=np.asarray(prop['tensor_kg_m2'])
        el=b.find('inertial')
        el.attrib=dict(mass=str(prop['mass']),pos=vec(prop['com_m']),fullinertia=vec(I[[0,1,2,0,0,1],[0,1,2,1,2,2]]))
        if detail:
            for g in b.findall('geom'):
                if g.get('class')=='visual':b.remove(g)
            for path in sorted((here/'meshes').glob(key+'__*.obj')):
                tag=path.stem
                ET.SubElement(assets,'mesh',name=tag,file='meshes/'+path.name,inertia='shell')
                ET.SubElement(b,'geom',{'class':'visual','type':'mesh','mesh':tag,'rgba':pal[tag.split('__')[1]]+' 1'})
        if key.startswith('carrier'):
            sign=1 if key.endswith('L') else -1
            # The bare motor projects inboard; keep the same cylinder for both variants.
            for g in list(b.findall('geom')):
                if g.get('class')=='visual' and g.get('type')=='cylinder':b.remove(g)
            ET.SubElement(b,'geom',name='m3508_'+key[-1],type='cylinder',size='.021 .01755',
                          pos=vec([0,-sign*.04505,.159]),quat='1 1 0 0',rgba='0 0 0 0' if detail else '.05 .55 .53 1')
            if not detail:
                ET.SubElement(world.find('body'),'geom',{'class':'visual','type':'cylinder','size':'.0285 .02345','pos':vec([0,sign*.06655,0]),'quat':'1 1 0 0','rgba':'.96 .53 .14 1'})
        if key.startswith('wheel'):
            b.find("geom[@name='contact_"+key[-1]+"']").set('friction',vec(cfg['tire_friction']))
        for j in b.findall('joint'):
            k=j.get('name').split('_')[0]
            j.set('armature',str(cfg['armature_kg_m2'][k]));j.set('damping',str(cfg['damping_Nms_rad'][k]))
    if not legacy:
        ET.SubElement(ET.SubElement(root,'custom'),'numeric',name='motor_envelope',data=vec([*motors.wheel,*motors.hip]))
        ET.SubElement(root.find('custom'),'numeric',name='control_contract',data=vec([*C.SLEW,*C.SOFT,*C.GUARD]))
        sensors=ET.SubElement(root,'sensor')
        for i,act in enumerate(root.find('actuator')):
            lim=motors.limits[i]
            act.set('ctrlrange',vec([-lim,lim]))
            cap=C.XML_CAP[i]
            act.set('forcerange',vec([-cap,cap]))
            ET.SubElement(sensors,'jointvel',name=act.get('name')+'_rad_s',joint=act.get('joint'))
            ET.SubElement(sensors,'actuatorfrc',name=act.get('name')+'_Nm',actuator=act.get('name'))
    # BEGIN display-only paint
    if detail:
        for mark in [
            {'name': 'paint_FrontBand', 'type': 'box', 'pos': '0.06518 0 0.034', 'size': '0.00015 0.064 0.049', 'quat': '1 0 0 0', 'rgba': '0.07450980392 0.1529411765 0.2117647059 1', 'mass': '0', 'class': 'visual'},
            {'name': 'paint_FrontOrange', 'type': 'box', 'pos': '0.06552 0 0.034', 'size': '0.00015 0.0495 0.049', 'quat': '1 0 0 0', 'rgba': '1 0.3960784314 0 1', 'mass': '0', 'class': 'visual'},
            {'name': 'paint_RearPanel', 'type': 'box', 'pos': '-0.06518 0 0.034', 'size': '0.00015 0.064 0.049', 'quat': '1 0 0 0', 'rgba': '0.07450980392 0.1529411765 0.2117647059 1', 'mass': '0', 'class': 'visual'},
            {'name': 'paint_RearBar0', 'type': 'box', 'pos': '-0.06552 0 0.017', 'size': '0.00015 0.047 0.005', 'quat': '1 0 0 0', 'rgba': '0.9607843137 0.9882352941 1 1', 'mass': '0', 'class': 'visual'},
            {'name': 'paint_RearBar1', 'type': 'box', 'pos': '-0.06552 0 0.051', 'size': '0.00015 0.047 0.005', 'quat': '1 0 0 0', 'rgba': '0.9607843137 0.9882352941 1 1', 'mass': '0', 'class': 'visual'},
            {'name': 'paint_ArrowStem', 'type': 'box', 'pos': '-0.006 0 0.13022', 'size': '0.0185 0.007 0.000175', 'quat': '1 0 0 0', 'rgba': '1 0.3960784314 0 1', 'mass': '0', 'class': 'visual'},
            {'name': 'paint_ArrowTip0', 'type': 'box', 'pos': '0.011 -0.013 0.13027', 'size': '0.01671077497 0.005 0.000175', 'quat': '0.9023128912 0 0 0.4310817167', 'rgba': '1 0.3960784314 0 1', 'mass': '0', 'class': 'visual'},
            {'name': 'paint_ArrowTip1', 'type': 'box', 'pos': '0.011 0.013 0.13027', 'size': '0.01671077497 0.005 0.000175', 'quat': '0.9023128912 0 0 -0.4310817167', 'rgba': '1 0.3960784314 0 1', 'mass': '0', 'class': 'visual'},
            {'name': 'paint_NoseStripe0', 'type': 'box', 'pos': '0.06588 -0.035 0.034', 'size': '0.00015 0.0035 0.049', 'quat': '1 0 0 0', 'rgba': '0.9607843137 0.9882352941 1 1', 'mass': '0', 'class': 'visual'},
            {'name': 'paint_NoseStripe1', 'type': 'box', 'pos': '0.06588 0.035 0.034', 'size': '0.00015 0.0035 0.049', 'quat': '1 0 0 0', 'rgba': '0.9607843137 0.9882352941 1 1', 'mass': '0', 'class': 'visual'},
        ]:
            ET.SubElement(root.find(".//body[@name='base']"),'geom',mark)
    # END display-only paint
    ET.indent(root)
    ET.ElementTree(root).write(here/(name+'.xml'),encoding='unicode')
make('allterrain',True)
make('flat')

make('visual',True,True)

# Machine-readable handoff. Generated, never read back into the control loop.
contract=dict(**C.CFG,
    joint_order=["spin_L","spin_R","hip_L","hip_R"],
    qpos_index=[8,10,7,9],qvel_index=list(motors.dofs),
    default_profile=C.OVERLOAD["default"],profile_fields=["applied_cap_Nm","max_action_request_Nm"],
    wheel_action_knots=[[0,0],[C.WHEEL_KNEE,C.WHEEL_BEND],[1,motors.wheel_peak]],
    wheel_rated_Nm=C.WHEEL_RATED,wheel_budget_Nm2_s=C.WHEEL_ENERGY,wheel_plateau_budget_Nm2_s=C.WHEEL_PLATEAU,
    wheel_loaded_rad_s=motors.wheel_loaded,wheel_power_proxy_W=motors.wheel_power,
    peak5s_action_knots=[[0,0],[C.KNEE,C.BEND],[1,motors.hip_limit]],
    plateau_budget_Nm2_s=C.PLATEAU_BUDGET, ramp_up_budget_Nm2_s=C.UP, ramp_down_budget_Nm2_s=C.DOWN,
    actuator_scale_Nm=list(motors.limits),max_applied_Nm=list(motors.limits),
    hip_rated_Nm=C.RATED,budget_Nm2_s=C.ENERGY,standalone_xml_Nm=list(C.XML_CAP),
    slew_Nm_s=list(C.SLEW),max_delta_Nm_2ms=list(C.DELTA),
    max_delta_command_Nm_10ms=[v/C.CFG["policy_hz"] for v in C.SLEW],
    motoring_knee_rad_s=[x[1] for x in motors.curves],
    motoring_zero_rad_s=[x[2] for x in motors.curves],
    priority="speed envelope overrides infeasible slew during forced deceleration",
    body_mass_kg={n:b['mass'] for n,b in inert.items()},
    total_mass_kg=sum(b["mass"] for b in inert.values()),motor_parameters=motors.cfg)
(here/'resolved_limits.json').write_text(json.dumps(contract,indent=2,allow_nan=False)+'\n')
