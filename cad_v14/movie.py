"""Render one continuous closed-loop trajectory at 25 fps, no keyframed body poses."""
from bench import *
import mujoco as mj,imageio_ffmpeg as ff
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
W,H=960,540
@lru_cache(None)
def font(pt,bold=False):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',pt,index=2)
def main():
    env,pol=start(True)
    d,m=env.data,env.model
    m.vis.global_.offwidth=W;m.vis.global_.offheight=H
    m.vis.quality.offsamples=4
    m.stat.center[:]=[3.1,10.5,.14];m.stat.extent=4.0
    m.vis.quality.shadowsize=4096
    m.vis.map.shadowclip=1.3
    m.vis.headlight.ambient[:]=[.41,.43,.47]
    m.vis.headlight.diffuse[:]=[.56,.55,.53]
    for i in range(m.ngeom):
        name=m.geom(i).name
        if m.geom_bodyid[i]==0 and name!='floor' and not name.startswith('st20_'):m.geom_rgba[i,3]=0
        if name.startswith('st20_'):
            m.geom_rgba[i,:3]=[.32,.45,.52] if name[-1:] in '135' else [.45,.58,.63]
    cam=mj.MjvCamera()
    render=mj.Renderer(m,height=H,width=W)
    dst=here/'RingLeg-V14.mp4'
    video=ff.write_frames(str(dst),(W,H),fps=25,codec='libx264',pix_fmt_out='yuv420p',quality=8,macro_block_size=1,output_params=['-movflags','+faststart'])
    video.send(None)
    def frame(k,info):
        if k%4 or k>=960:return
        t=(k+1)/100
        cam.distance= .78+.055*np.clip((t-1.25)/1.5,0,1)
        cam.azimuth=133-21*np.clip((t-.7)/2.4,0,1)+8*math.sin(.8*t)
        cam.elevation=-21-3*math.cos(t)
        cam.lookat[:]=[d.qpos[0]+.06*np.clip(t-1.5,0,1),d.qpos[1],d.qpos[2]*.5+.06+max(0.,d.qpos[2]-.19)*.5]
        render.update_scene(d,camera=cam)
        img=Image.fromarray(render.render())
        draw=ImageDraw.Draw(img,'RGBA')
        dark=(9,29,43,227);white='#f4fafb';orange='#ff923d'
        draw.rounded_rectangle((24,22,313,69),8,dark)
        draw.rectangle((35,35,39,56),orange)
        draw.text((52,44),'RINGLEG   /   01',font=font(20,True),anchor='lm',fill=white)
        draw.text((226,44),'RL 14',font=font(19,True),anchor='lm',fill=orange)
        draw.rounded_rectangle((722,22,936,69),8,dark)
        draw.text((829,44),'V9 策略   ·   MuJoCo',font=font(18),anchor='mm',fill=white)
        draw.rounded_rectangle((24,459,936,518),9,dark)
        for i,(title,value) in enumerate([('时间',f'{t:5.2f} s'),('前进速度',f"{info['vx']:+.2f} m/s"),('髋轴离地',f"{info['z_rel']*1000:.0f} mm"),('俯仰角',f"{info['pitch_deg']:+.1f}°")]):
            x=44+221*i
            draw.text((x,486),title,font=font(17),anchor='lm',fill='#c1d9e4')
            draw.text((x+85,486),value,font=font(20,True),anchor='lm',fill=white)
        draw.rectangle((34,513,34+int(892*t/9.6),516),orange)
        if k in [0,148,324,444,676,952]:
            img.save(here/f'frame{k}.png')
            print(k,info['vx'],flush=True)
        video.send(img.tobytes())
    try:
        row=trial(('show',.8,.2,0.),env,pol,frame)
        print(row,flush=True)
        assert row['clear'] and not row['terminated']
    finally:
        video.close();render.close();env.close()
if __name__=='__main__':main()
