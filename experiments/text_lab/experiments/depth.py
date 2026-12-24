"""Reference gain before the final RMSNorm, at zero branch initialization."""
import csv,sys
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['layers','legacy','scaled','identity'])
for L in (3,6,12,24,32,48,64):
    def run(mode):
        v=1.
        for i in range(L):
            scale={'legacy':1.,'scaled':min(1,6/L),'identity':0.}[mode]
            a=1+(.15-.10*i/(L-1))*scale
            b=(.20-.15*i/(L-1))*scale
            v=a*v+b
            if i==(L-1)//2:
                mid=v
        return round(v-.2*mid,6)
    writer.writerow([L]+[run(m) for m in ('legacy','scaled','identity')])
