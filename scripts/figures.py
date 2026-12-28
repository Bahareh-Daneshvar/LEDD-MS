"""Vector illustrations from replay.json and samples.npz. Run python -m experiments.figure2 to regenerate the input."""
from pathlib import Path
import numpy as np
import json,math,os
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth as sw
import fitz
HERE=Path(__file__).resolve().parent.parent
OUT=HERE/'build'/'figures';OUT.mkdir(exist_ok=True)
for name,file in [('IR','Inter_400Regular.ttf'),('IB','Inter_700Bold.ttf')]:
 pm.registerFont(TTFont(name,str(HERE/'fonts'/file)))
data=json.loads((HERE/'build/replay.json').read_text())
runs=data['series']; d=runs['pair']; samples=np.load(HERE/'build/samples.npz')
ink='#152F43';grey='#465F71';soft='#E8EFF3';pale='#F1F5F7';grid='#D2DEE5';white='#FFFFFF'
blue='#1164A4';red='#BC491D';purple='#724491';teal='#007B71';ochre='#A96000';warn='#E99D19';maroon='#8B360E'
W=640; A=502; B=320
def T(x,y,s,f=10,c=None,b=0,a='l',maxw=None):
 s=str(s);name=('IR','IB')[b]
 w=sw(s,name,f)
 if maxw and w>maxw+.02: print('Overwide',round(w,1),maxw,s)
 xx=x-(0 if a=='l' else w if a=='r' else w*.5)
 if xx<-.1 or xx+w>W+.1:print('Outside',xx,xx+w,s)
 C.setFont(name,f);C.setFillColor(HexColor(c or ink))
 C.drawString(xx,Y-y-f*.35,s)
def line(x,y,x2,y2,c=grid,l=.7,ds=None):
 C.setLineWidth(l);C.setStrokeColor(HexColor(c));C.setDash(ds or []);C.line(x,Y-y,x2,Y-y2);C.setDash([])
def box(x,y,w,h,c,edge=None):
 C.setFillColor(HexColor(c))
 if edge:C.setLineWidth(.6);C.setStrokeColor(HexColor(edge))
 C.rect(x,Y-y-h,w,h,fill=1,stroke=int(edge is not None))
def mark(x,y,r,c,typ='o',edge=None,l=.7):
 C.setFillColor(HexColor(c));st=int(edge is not None)
 if st:C.setStrokeColor(HexColor(edge));C.setLineWidth(l)
 if typ=='o':C.circle(x,Y-y,r,stroke=st,fill=1)
 elif typ=='s':C.rect(x-r,Y-y-r,r*2,r*2,stroke=st,fill=1)
 else:
  V={'tri':[(0,-1.1),(.98,.76),(-.98,.76)],'dia':[(0,-1),(1,0),(0,1),(-1,0)]}[typ]
  p=C.beginPath();p.moveTo(x+V[0][0]*r,Y-y-V[0][1]*r)
  for xx,yy in V[1:]: p.lineTo(x+xx*r,Y-y-yy*r)
  p.close();C.drawPath(p,stroke=st,fill=1)
def section(y,i,s):
 T(3,y,'('+i+')',12,ink,1);T(28,y,s,12,ink,1)
def mix(a,b,f):
 return '#'+''.join(f'{round((1-f)*int(a[i:i+2],16)+f*int(b[i:i+2],16)):02x}' for i in [1,3,5])
def heat(z):
 if z is None:return '#EBEFF1'
 z=np.clip(-math.log(z)/math.log(300),0,1)
 return mix('#F3F7F8','#7DB6CA',2*z) if z<.5 else mix('#7DB6CA','#083E69',2*z-1)
L=116;R=634;dx=(R-L)/38
def edge(t):return L+dx*t
def x(t):return edge(t+.5)
def hlanes(y,y2,renew=False):
 for t in [14,26]:
  line(edge(t),y,edge(t),y2,'#8C9EAB',.96,[2,2])
 if renew:
  for t in [22,34]:line(edge(t),y,edge(t),y2,teal,1.05,[3,2])
def drawln(z,yy,c,typ='o',start=0,end=38,disconnect=(),dotted=None,outer=False):
 for j in range(start+1,end):
  if j in disconnect:continue
  line(x(j-1),yy(z[j-1]),x(j),yy(z[j]),c,1.4,dotted)
 for j in range(start,end):mark(x(j),yy(z[j]),1.87 if typ!='s' else 1.62,white if outer else c,typ,c if outer else None,1.15)
def axisnum(y,nums):
 for t in nums:T(x(t),y,t,9.5,ink if t in [14,15,22,26,27,34] else grey,int(t in [14,15,22,26,27,34]),'c')
def timeline():
 section(10,'a','Observed stream')
 T(634,10,'Principal Replication   /   38 blocks of 250 observations   /   10 features',10,grey,0,'r')
 T(3,33,'True regime',10.5,ink,1)
 for a,b,msg,bg,fc in [(0,14,'0–13   Initial distribution',soft,ink),(14,26,'14   Means shift', '#E0F1F7',ink),(26,38,'26   Correlation added','#EEE8F5',ink)]:
  box(edge(a)+.45,23,dx*(b-a)-.9,19,bg)
  T((edge(a)+edge(b))/2,32.5,msg,10.2,fc,1,'c')
 for v,y in [(+.75,53),(0,78),(-.75,103)]:
  line(L,y,R,y,grid,.65);T(L-6,y,('+0.75' if v>0 else '−0.75' if v<0 else '0'),9.1,grey,0,'r')
 T(3,64,'Block mean',10.3,ink,1)
 for k,yy,c,shape in [(6,81,blue,'o'),(9,97,red,'s')]:
  line(5,yy,20,yy,c,1.6);mark(12.5,yy,2.4,c,shape);T(25,yy,'x₆' if k==6 else 'x₉',11,c,1)
 for v,yy in [(0,154),(.55,124)]:
  line(L,yy,R,yy,grid,.7);T(L-6,yy,'0.55' if v else '0',9.1,grey,0,'r')
 T(3,132,'Correlation',10.3,ink,1);T(3,148,'r(x₂, x₈)',10.6,purple,1)
 hlanes(42,161)
 for k,c,typ in [('mean6',blue,'o'),('mean9',red,'s')]:drawln([i[k] for i in d],lambda u:78-u*25/.75,c,typ)
 drawln([i['corr28'] for i in d],lambda u:154-u*30/.55,purple)
 axisnum(171,[0,4,8,12,14,18,22,26,30,34,37])
 line(3,183,R,183)
 section(198,'b','Evidence against the current reference R')
 T(378,198,'View tail',9.8,grey,1)
 T(447,198,'1',9.7,grey,0,'r')
 for i in range(54):box(453+i*1.48,193,1.55,10,heat(300**(-i/53)))
 T(539,198,'1/300',9.5,grey);T(633,198,'stronger',9.5,ink,1,'r')
 for j,title in enumerate(['G   Global fit','M   Marginal','Dmax   Pairwise','V   Regional']):
  top=212+14*j
  if j==2:
   T(3,top+6.6,'D',10.1,ink);T(10.6,top+8.5,'max',7.6,ink);T(32,top+6.6,'Pairwise',10.1,ink)
  else:T(3,top+6.6,title,10.1,ink,0)
  for t in range(8,38):
   u=d[t]['R']['channels']['GMDV'[j]];v=u['tail']
   box(edge(t)+.35,top,dx-.70,13.2,heat(v))
   if v is None:line(edge(t)+3,top+10,edge(t)+dx-3,top+3,'#9BAEBB',.85)
   if u['above_bank']:mark(x(t),top+6.6,1.68,white)
 box(L,212,4*dx-.5,55,soft);box(edge(4)+.5,212,4*dx-1,55,'#D9E5EC')
 for a,b in [(0,'Fit'),(4,'Cal.')]:
  T(edge(a+2),232,b,10.1,ink,1,'c')
  T(edge(a+2),247,f'{a}–{a+3}',9.8,grey,0,'c')
 box(3,274,12,12,'#EBEFF1');line(5,284,13,276,'#9BAEBB',.9);T(22,280,'Unavailable',9.6,grey);mark(148,280,4.3,ink,'s');mark(148,280,1.4,white)
 T(158,280,'Above bank maximum',9.5,grey)
 T(R,280,'R renewed before block 22 (K = 1) and block 34 (K = 2)',9.6,teal,1,'r')
 line(3,292,R,292)
 section(307,'c','Alarm decision')
 line(202,307,222,307,blue,1.4);mark(212,307,2.25,blue);T(228,307,'R  decides',9.9,blue,1)
 line(318,307,338,307,purple,1.4,[3,2]);mark(328,307,2,white,'s',purple,1.1);T(344,307,'H  for diagnosis',9.9,purple,1)
 line(480,307,500,307,red,1,[3,2]);T(506,307,'Candidate if J(R) ≤ 7',10,red,1)
 yj=lambda z:325+49*math.log(300/z)/math.log(300)
 box(L,321,8*dx,57,pale)
 T(edge(4),344,'Initialisation',9.5,grey,1,'c')
 T(edge(4),359,'No ranks',9.5,grey,0,'c')
 box(edge(8),yj(7),R-edge(8),378-yj(7),'#FFF2E6')
 for val in [300,50,7,1]:
  y=yj(val);line(edge(8),y,R,y,grid if val!=7 else red,.7 if val!=7 else 1.05,None if val!=7 else [3,2])
  T(L-6,y,val,9.35,red if val==7 else grey,int(val==7),'r')
 T(3,338,'Rank J',10.3,ink,1);T(3,352,'Log scale',9.6,grey);T(3,368,'Lower = rarer',9.3,grey)
 hlanes(319,378,True)
 drawln([j.get('R',{}).get('J') for j in d],yj,blue,'o',8,38,[22,34])
 drawln([j.get('H',{}).get('J') for j in d],yj,purple,'s',22,38,(),[3,2],True)
 for t in range(26,34):mark(x(t),yj(1),1.0,blue)
 for t,lab in [(22,294),(34,61)]:
  T(x(t)+3.5,yj(lab)+10,lab,9.3,blue,1,'c')
 for aa,bb in [(14,22),(26,34)]:T(edge((aa+bb)/2),337,'Episode '+('1' if aa==14 else '2'),9.7,ink,1,'c')
 T(3,406,'Blocks for R',10.1,ink,1)
 box(L,398,dx*8,16,pale)
 T(edge(4),406,'Building H',9.3,grey,0,'c')
 for a,b,label,col,bg in [(8,22,'R = H    0–7   (K = 1)',ink,soft),(22,34,'14–21   (K = 1)',ink,'#DCF1ED'),(34,38,'26–33',ink,'#C5E7E0')]:
  box(edge(a)+.4,398,(b-a)*dx-.8,16,bg)
  T(edge((a+b)*.5),406,label,9.85,col,1,'c')
 for i,(s,k) in enumerate([('Two shifts','pair'),('First only','hold'),('No shifts','natural')]):
  y=426+17*i
  T(3,y,s,10.1,ink,int(i==0))
  box(L,y-6.5,8*dx,13,pale)
  line(edge(8),y,R,y,grid,.9)
  for t in range(8,38):
   r=runs[k][t]
   if r['active']:box(edge(t),y-4,dx,8,'#BDDCEB')
   else:mark(x(t),y,1.26,'#A4B7C3')
   if r['state']=='warning':mark(x(t),y,5.45,warn,'tri',maroon,.7)
   if r['started']:mark(x(t),y,6.0,ink,'dia',white,.6)
   if r['refreshed']:mark(x(t),y,4.5,white,'s',teal,1.8)
 for a,lab in [(14,'14'),(15,'15'),(22,'22'),(26,'26'),(27,'27'),(34,'34')]:T(x(a),385,lab,9,ink,1,'c')
 T(x(33)-1,472,'33',9.1,maroon,1,'c')
 T(3,473,'Block index t',9.3,grey)
 axisnum(473,[0,4,8,11,14,15,18,22,26,27,30,34,37])
 line(3,484,R,484)
 mark(10,495,5,warn,'tri',maroon,.8);T(22,495,'Early warning',10,ink)
 mark(150,495,5.5,ink,'dia');T(163,495,'Confirmed alarm',10,ink)
 box(322,491,18,8,'#BDDCEB');T(346,495,'Open episode',10,ink)
 mark(487,495,4.1,white,'s',teal,1.6);T(499,495,'Renewal of R',10,ink)
def diagnoses(split=False):
 section(10,'a' if split else 'd','What changed in the observations?')
 T(R,10,'Each sample contains 250 rows',9.9,grey,0,'r')
 T(3,35,'Mean shifts',10.6,ink,1)
 T(136,35,'Block 13',9.6,grey,0,'r')
 line(78,35,91,35,grey,1.2,[2,1.5])
 line(144,35,159,35,ink,1.6);T(165,35,'Block 15',9.6,ink,1)
 T(327,35,'Correlation shift',10.6,ink,1)
 data=samples['pair']
 for j,c,y in [(6,blue,86),(9,red,141)]:
  a=54;b0=291
  line(a,y,b0,y,grid)
  line((a+b0)*.5,y-41,(a+b0)*.5,y,'#C4D0D8',.6,[2,2])
  T(9,y-15,'x₆' if j==6 else 'x₉',12,c,1)
  X=np.linspace(-4,4,121)
  for t in [15,13]:
   z=data[t,:,j]
   dens=np.exp(-.5*((X[:,None]-z[None,:])/.35)**2).mean(1)/(.35*math.sqrt(2*math.pi))
   p=C.beginPath()
   for i,h in enumerate(dens):
    xx=a+(b0-a)*i/(len(X)-1);yy=y-90*h
    if i==0:p.moveTo(xx,Y-yy)
    else:p.lineTo(xx,Y-yy)
   C.setLineWidth(1.5 if t==15 else 1.25);C.setStrokeColor(HexColor(c if t==15 else grey))
   C.setDash([] if t==15 else [3,2]);C.drawPath(p,stroke=1,fill=0);C.setDash([])
   xx=a+(z.mean()+4)/8*(b0-a);line(xx,y-8,xx,y,c if t==15 else grey,1.8)
   mark(xx,y-8,2.15,c if t==15 else white,'o',c if t==15 else grey,1.1)
 for v in [-4,-2,0,2,4]:T(54+237*(v+4)/8,151,str(v).replace('-','−'),9,grey,0,'c')
 T(172,165,'Feature value',9.6,grey,0,'c')
 line(309,27,309,166,grid)
 for t,x0 in [(25,362),(27,510)]:
  xx0=x0;y0=57;ww=105;hh=83;vmax=4.5
  T(x0+ww/2,48.5,'Block '+str(t)+'    r = '+('%.2f'%d[t]['corr28']),9.7,purple if t==27 else grey,int(t==27),'c')
  xx=lambda v:xx0+(v/(2*vmax)+.5)*ww
  yy=lambda v:y0+(.5-v/(2*vmax))*hh
  box(xx0,y0,ww,hh,'#FAFBFC',grid);line(xx0,yy(0),xx0+ww,yy(0),grid);line(xx(0),y0,xx(0),y0+hh,grid)
  C.saveState();C.setFillAlpha(.55)
  for p,q in data[t][:,[2,8]]:
   assert max(abs(p),abs(q))<=vmax
   mark(xx(p),yy(q),1.2,purple if t==27 else grey)
  C.restoreState()
  m0,b0=np.polyfit(data[t,:,2],data[t,:,8],1)
  line(xx(-3.6),yy(-3.6*m0+b0),xx(3.6),yy(3.6*m0+b0),ink,1.35)
  for v in [-3,0,3]:
   T(xx(v),151,str(v).replace('-','−'),9.0,grey,0,'c')
   T(x0-5,yy(v),str(v).replace('-','−'),9,grey,0,'r')
  T(x0+ww*.5,165,'x₂',10,ink,1,'c');T(x0-30,yy(0),'x₈',10,ink,1,'c')
 line(3,177,R,177)
 section(193,'b' if split else 'e','What did LEDD-MS report at confirmation?')
 box(453,188,12,11,teal);T(471,193,'Pooled support flag',9.8,ink)
 for xx,s in [(3,'Block'),(52,'Reference'),(159,'Δ mean x₆'),(238,'Δ mean x₉'),(317,'Δr(x₂, x₈)'),(387,'Feature ranking  (highest first)')]:
  T(xx,215,s,9.6,grey,1,'l' if xx in [3,52,387] else 'c')
 line(3,225,R,225,ink,1.1)
 for j,(t,lab,ref,key) in enumerate([(15,'R = H','R','shared'),(27,'R  recent','R','current'),(27,'H  cumulative','H','historical')]):
  y=241+j*29
  if j==1:box(3,y-14,R-3,28,pale)
  T(4,y,t,10.7,ink,1)
  T(52,y,lab,10.1,ink if j==0 else blue if j==1 else purple,1)
  for nm,xx in zip(['mean6','mean9','corr28'],[159,238,317]):
   v=d[t]['signed'][ref][nm]
   T(xx+9,y,('%+.3f'%v).replace('-','−'),10.6,ink,0,'c')
  q=d[t]['explanation'][key]
  for ii,num in enumerate(q['ranking']):
   flag=num in d[t]['pool'][key];x0=387+ii*24.8
   box(x0,y-10,22,20,teal if flag else '#E9EFF2')
   T(x0+11,y,num,10.8,white if flag else grey,int(flag),'c')
  if j==0:line(3,y+14,R,y+14,grid,.7)
 line(3,315,R,315,ink,.8)
def make(name,funcs):
 global C,Y
 path=OUT/(name+'.pdf')
 total=sum(h for f,h in funcs)+12*(len(funcs)-1)
 C=canvas.Canvas(str(path),pagesize=(W,total),invariant=1,initialFontName="IR");C.setTitle('LEDD-MS | Successive shifts in the Principal Replication stream');C.setAuthor('LEDD-MS')
 Y=total
 C.setFillColor(HexColor(white));C.rect(0,0,W,Y,fill=1,stroke=0)
 for i,(f,h) in enumerate(funcs):
  if i:line(3,-6,R,-6,grid,.9)
  f();Y-=h+12
 C.showPage();C.save()
 with fitz.open(path) as doc:
  page=doc[0];page.get_pixmap(matrix=fitz.Matrix(3,3),alpha=False).save(OUT/(name+'.png'))
  (OUT/(name+'.svg')).write_text(page.get_svg_image(text_as_path=True),encoding='utf-8')
if __name__=='__main__':
 make('LEDD-MS_Fig2_Timeline',[(timeline,A)])
 make('LEDD-MS_Fig2_Diagnosis',[(lambda:diagnoses(True),B)])
 make('LEDD-MS_Figure2',[(timeline,A),(diagnoses,B)])
