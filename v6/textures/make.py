# Soft tiles taken from the café's own materials: painted plaster, brick wall, wood counter. python3 textures/make.py
from PIL import Image, ImageFilter
import numpy as np, os
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','img','')
rng=np.random.default_rng(7)
def noise(w,h,sx,sy):                                   # seamless blurred noise, 0 mean, unit spread
    f=np.fft.rfft2(rng.standard_normal((h,w))); fy=np.fft.fftfreq(h)[:,None]; fx=np.fft.rfftfreq(w)[None]
    n=np.fft.irfft2(f*np.exp(-2*(np.pi**2)*((fx*sx)**2+(fy*sy)**2)),s=(h,w)); return (n-n.mean())/n.std()
def overlay(v,name,dark=(70,30,8)):                     # v<0 darkens, v>0 lightens
    a=np.zeros((*v.shape,4),np.uint8); a[...,:3]=np.where(v[...,None]>0,255,np.array(dark)); a[...,3]=np.clip(np.round(abs(v)*255/2)*2,0,255)
    Image.fromarray(a).save(out+name,quality=30,alpha_quality=35,method=6)
# plaster: slow uneven patches, roller stipple
n=512; overlay(.014*noise(n,n,60,60)+.021*noise(n,n,1.8,1.8)+.007*noise(n,n,14,7),'plaster.webp')
# brick: 4 x 8 running bond, only the shaded joints and a little variation between bricks
w,h,bw,bh=640,512,160,64; y,x=np.mgrid[0:h,0:w]; wob=noise(w,h,7,7)*1.1; yy=(y+wob)%h; row=(yy//bh).astype(int); xx=(x+wob+row%2*bw/2)%w; col=(xx//bw).astype(int)
d=np.minimum(np.minimum(yy%bh,bh-yy%bh),np.minimum(xx%bw,bw-xx%bw)); joint=np.clip(1-(d-2)/3,0,1)
tone=rng.uniform(-.022,.01,(8,4))[row%8,col%4]; edge=np.where((yy%bh)<bh/2,1,-1)*np.clip(1-abs(d-7)/4,0,1)
overlay(tone*(1-joint)+joint*-.06+edge*.022*(1-joint),'brick.webp',(110,52,26))
# wood: four planks with long grain and a few knots
w,h=2048,1024; y,x=np.mgrid[0:h,0:w].astype(float); p=(y//256).astype(int); warp=noise(w,h,150,26)*13; rings=np.zeros((h,w)); knots=np.zeros((h,w))
for kx,ky,r in [(330,120,17),(1480,395,13),(860,640,19),(1790,905,14),(560,900,10)]:
    dx=(x-kx+w/2)%w-w/2; q=np.hypot(dx/2.1,y-ky); inside=p==int(ky//256); warp+=inside*34*np.exp(-(q/(r*2.6))**2)*np.sign(y-ky); knots+=inside*np.exp(-(q/r)**4)
g=.5+.5*np.sin((y+warp+p*37)*.21); v=-.10*g**3+.045*noise(w,h,60,1.1)+.03*noise(w,h,240,40)-.33*knots+np.array([0,-.06,.03,-.035])[p]
seam=np.minimum(y%256,256-y%256); v-=.42*np.clip(1-seam/3.2,0,1)
c=np.array([184,130,88])*(1+v)[...,None]; Image.fromarray(np.clip(c,0,255).astype(np.uint8)).save(out+'wood.webp',quality=62,method=6)
