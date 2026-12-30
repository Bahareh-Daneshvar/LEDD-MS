"""Render Figures 2 and 3. Run python -m experiments.figure2 first."""
import csv,json,math
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as col
root=Path(__file__).resolve().parents[1]
out=root/'build'
for f,style in [('Reg','400Regular'),('Bold','700Bold')]:
    pm.registerFont(TTFont(f,str(root/'fonts'/('Inter_'+style+'.ttf'))))
navy='#163449'; teal='#006A65'; blue='#155E9F'; red='#AB3B19'; purple='#684792'; grey='#475F72'; ink='#152C3F'; pale='#F0F5F8';white='#FFFFFF';light='#CFDDE5';amber='#FFE0A5'
W=468
def begin(i,height):
    global H,c
    H=height
    c=Canvas(str(out/('Figure_'+str(i)+'.pdf')),pagesize=(W,H),invariant=1)
    c.setTitle('LEDD-MS | Figure '+str(i))
    c.setAuthor('')
def t(x,y,s,f=8,color=ink,b=False,a='l',mx=None):
    font='Bold' if b else 'Reg'
    s=str(s)
    w=pm.stringWidth(s,font,f)
    x-={'l':0,'c':.5,'r':1}[a]*w
    if x<-.01 or x+w>W+.01 or (mx and w>mx+.1):print('Check width:',s,round(x,2),round(w,2),mx)
    c.setFillColor(col(color));c.setFont(font,f)
    c.drawString(x,H-y-f*.34,s)
def box(x,y,w,h,z):
    c.setFillColor(col(z));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def line(x,y,x2,y2,z=light,l=.55,d=()):
    c.setLineWidth(l);c.setStrokeColor(col(z));c.setDash(d);c.line(x,H-y,x2,H-y2);c.setDash([])
def pt(x,y,z,square=False,r=1.9):
    if square:box(x-r,y-r,2*r,2*r,z)
    else:c.setFillColor(col(z));c.circle(x,H-y,r,stroke=0,fill=1)
def section(y,s):
    t(1,y,s,10,navy,True)
def fmt(x):return ('+' if x>0 else '−')+f'{abs(x):.3f}'
def fig2():
    data=json.loads((out/'replay.json').read_text())
    rows=data['series']['pair']; q=rows[8:]
    assert data['check']['pair']['confirmations']==[15,27]
    assert data['check']['pair']['renewals']==[22,34]
    begin(2,545)
    section(7,'(a)   Observations in each block')
    t(466,7,'250 observations   ·   10 features per block',8,grey,False,'r')
    t(1,23,'Fit on blocks 0–3 and calibrate on 4–7. Each column below is one monitored block.',8.5)
    left=73;dx=(W-left-1)/len(q)
    def X(i):return left+(i-8+.5)*dx
    for lo,hi,z,label in [(8,13,pale,'Baseline'),(14,25,'#FEF0E6','Means shift at 14'),(26,37,'#F0EBF7','Correlation changes at 26')]:
        box(X(lo)-dx/2,35,dx*(hi-lo+1),16,z)
        t((X(lo)+X(hi))/2,43,label,8,ink,True,'c',dx*(hi-lo+1))
    t(1,43,'Generator',8,grey,True)
    for j,z,idx in [(0,blue,6),(1,red,9)]:
        pt(4,67+15*j,z,j==1,2.4);t(10,67+15*j,'Mean '+('x₆' if not j else 'x₉'),8,z,True)
    t(1,123,'Correlation',8,purple,True);t(1,135,'(2, 8)',8,purple)
    for y,v in [(56,'1'),(78,'0'),(100,'−1'),(113,'0.6'),(143,'0')]:
        line(left,y,467,y,light if y not in [78,143] else '#96A9B7',.52)
        t(left-4,y,v,7.3,grey,False,'r')
    for i in [14,26]:
        line(X(i)-dx/2,51,X(i)-dx/2,173,grey,.6,(2,2))
    for v,z,b,f in [('mean6',blue,False,lambda x:78-22*x),('mean9',red,True,lambda x:78-22*x),('corr28',purple,False,lambda x:143-50*x)]:
        for j,r in enumerate(q):
            x=X(r['t']);y=f(r[v])
            if j:line(x-dx,f(q[j-1][v]),x,y,z,1.1)
            pt(x,y,z,b)
    def times(y):
        t(1,y,'Block',8,navy,True)
        for r in q:
            i=r['t'];t(X(i),y,i,7.95,navy,i in (14,15,22,26,27,34),'c')
    times(165)
    section(185,'(b)   Evidence and alarm decisions')
    box(218,181,8,8,teal);t(230,185,'Above bank maximum',7.8)
    box(321,181,8,8,'#DFE9EE');t(333,185,'At or below',7.8)
    t(395,185,'–',9,grey,True);t(405,185,'View off',7.8)
    for k,(var,label) in enumerate(zip('GMDV',['Global · G','Marginal · M','Pairwise · D','Regional · V'])):
        y=202+13*k;t(1,y,label,8.2)
        for r in q:
            a=r['R']['channels'][var]; x=X(r['t'])
            if a['raw'] is None:t(x,y,'–',8,grey,False,'c')
            else:
                box(x-dx/2+.4,y-5.9,dx-.8,11.8,teal if a['above_bank'] else '#DFE9EE')
                if a['above_bank']:pt(x,y,white,False,1.15)
    for j,(v,label,z) in enumerate([('R','Rank R',navy),('H','Rank H',purple)]):
        y=262+j*25;t(1,y,label,8.3,z,True)
        for r in q:
            x=X(r['t']); val=r[v]['J']
            active=val<=7
            box(x-dx/2+.4,y-12,dx-.8,24,('#D9EAF8' if not j else '#EFEAF8') if active else pale)
            c.saveState();c.translate(x,H-y);c.rotate(90);c.setFont('Bold' if active else 'Reg',8)
            c.setFillColor(col(z));c.drawCentredString(0,-2.7,str(val));c.restoreState()
    t(1,309,'Decision',8.3,navy,True)
    for r in q:
        x=X(r['t']); code,bg,fg={'open':('O','#DBE8F2',navy),'confirm':('C',navy,white),'renew':('U',teal,white),'quiet':('·',pale,grey),'warning':('W',amber,ink)}[r['state']]
        box(x-dx/2+.4,301,dx-.8,16,bg);t(x,309,code,8,fg,True,'c')
    times(326)
    t(1,342,'W   Warning',8.15,ink,True);t(66,342,'C   Confirmation',8.15,navy,True);t(149,342,'O   Episode open',8.15,navy,True)
    t(234,342,'U   Update before scoring',8.15,teal,True);t(365,342,'·   Quiet',8.15,grey)
    t(1,358,'With no open episode, two consecutive ranks ≤ 7 under R confirm an alarm. H is for comparison only.',8.15,grey)
    section(379,'(c)   Feature reports at confirmation')
    box(300,375,9,9,teal);t(314,379,'Flagged by both One and Pool',8.2,teal,True)
    box(0,391,468,17,navy)
    t(5,399,'Block / reference',8,white,True);t(106,399,'All features in rank order',8,white,True)
    for x,l in zip([322,378,437],['Δ mean x₆','Δ mean x₉','Δ r(2, 8)']):t(x,399,l,8,white,True,'c')
    for j,(i,rep,v,l) in enumerate([(15,'shared','R','15    Shared R = H'),(27,'current','R','27    Recent R'),(27,'historical','H','27    Cumulative H')]):
        row=rows[i]; y=420+22*j
        if j%2==0:box(0,y-11,468,22,pale)
        t(5,y,l,8.2,navy,True,mx=97)
        report=row['explanation'][rep]
        assert set(row['pool'][rep])==set(report['supported_features'])
        for n,id in enumerate(report['ranking']):
            x=113+n*17.6;flag=id in row['pool'][rep];box(x-8,y-8,16,16,teal if flag else '#E1E9EE')
            t(x,y,id,8.7,white if flag else navy,flag,'c')
        for x,key in zip([322,378,437],['mean6','mean9','corr28']):
            t(x,y,fmt(row['signed'][v][key]),8.7,ink,False,'c')
    line(0,476,468,476)
    t(1,487,'Weights in the recent ranking',8.9,navy,True)
    t(466,487,'M = marginal     D = pairwise     V inactive at both alarms',8,grey,False,'r')
    for j,(i,comment) in enumerate([(15,'Features 6 and 9 move in opposite directions.'),(27,'Features 2 and 8 become correlated. H still shows the mean shifts.')]):
        y=505+21*j
        scores=rows[i]['R']['channels']
        assert scores['V']['raw'] is None
        m,d=[-math.log(scores[v]['tail']) for v in ['M','D']]
        p=m/(m+d)
        t(1,y,'Block '+str(i),8.25,navy,True)
        x=45;w=53
        box(x,y-4.5,w*p,9,blue);box(x+w*p,y-4.5,w*(1-p),9,purple)
        t(103,y,f'M {100*p:.1f}%   D {100*(1-p):.1f}%',8,ink)
        t(204,y,comment,8.2,ink,mx=263)
    line(0,542,468,542)
    c.save()
def table(n):
    with (root/'reference'/n).open() as f:return list(csv.DictReader(f))
def fig3():
    d=table('recovery.csv');u=table('cutoffs.csv')
    begin(3,343)
    section(8,'(a)   Exact recovery of both feature sets at each method’s own alarms')
    for j,r in enumerate(d):
        x=111+90*j
        t(x+39,31,r['Panel'],8.6,navy,True,'c')
        t(x+39,44,'n = '+r['n'],8,grey,False,'c')
        for k,name in enumerate(list(r)[2:]):
            y=63+k*22;z=teal if k==0 else blue if k==1 else '#5B7285'
            if j==0:t(1,y,name,8.7,z,True)
            if r[name]=='':
                t(x+39,y,'Not run',7.8,grey,False,'c');continue
            p=int(r[name])/int(r['n'])
            box(x,y-4,47,8,'#E5EDF2');box(x,y-4,47*p,8,z)
            t(x+79,y,f'{100*p:.1f}%',7.9,ink,k==0,'r')
    t(1,172,'Bars span 0–100%. Mixture labels give the gap in blocks. Both replication panels use a 12-block gap.',8.2,grey)
    line(0,185,W,185)
    section(205,'(b)   Event detection and stationary alarm burden at each rank cutoff')
    for j,r in enumerate(u):
        x=122+j*61
        if r['J']=='7':box(x-29,220,58,116,'#E0F2EF')
        t(x,231,r['J'],8.8,teal if r['J']=='7' else ink,True,'c')
        for k,lab in enumerate(['dev','rep']):t(x,254+19*k,f'{float(r[lab]):.4f}',8.6,ink,False,'c')
        rate=int(r['starts'])*1000/int(r['blocks'])
        t(x,295,f'{rate:.2f}',8.7,red,True,'c')
        box(x-14,332-6.7*rate,28,6.7*rate,red)
    for y,lab in [(231,'Rank cutoff'),(254,'Suite 1 F₁'),(273,'Replication F₁'),(295,'Starts per 1,000'),(308,'stationary blocks')]:
        t(1,y,lab,8.4,red if y>280 else navy,y==231)
    line(0,242,467,242);line(94,332,455,332)
    c.save()
if __name__=='__main__':fig2();fig3()
