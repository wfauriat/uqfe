"""Alternative post-processing of stored (t, cl, cd) histories (hypotheses a, b, f)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from ufe.periodic_stats import compute_phase_independent_outputs, _find_upward_crossings

def orig_stats(h, t_start, D=0.1, U_bar=1.0):
    """Delivered statistics code, applied to a stored history with a chosen t_start (fields are dummies)."""
    t=np.asarray(h["t"]); z=np.zeros((2,3))
    o=compute_phase_independent_outputs(t,h["cd"],h["cl"],h["dp"],t[[-2,-1]],z,z,z,D=D,U_bar=U_bar,t_start=t_start)
    return o

def periods_from_crossings(t, y, level):
    c=np.array(_find_upward_crossings(t,y,level)); return c, np.diff(c)

def parabolic_peaks(t,y):
    i=np.where((y[1:-1]>y[:-2])&(y[1:-1]>=y[2:]))[0]+1
    ym,y0,yp=y[i-1],y[i],y[i+1]; den=ym-2*y0+yp; d=0.5*(ym-yp)/den
    return t[i]+d*(t[1]-t[0]), y0-0.25*(ym-yp)*d

def fft_freq(t, y, t0, t1, pad=16):
    m=(t>=t0)&(t<=t1); yy=y[m]-y[m].mean(); n=len(yy); w=np.hanning(n)
    N=n*pad; F=np.abs(np.fft.rfft(yy*w,N)); fr=np.fft.rfftfreq(N,t[1]-t[0]); k=np.argmax(F)
    if 0<k<len(F)-1:  # parabolic interpolation on log-magnitude
        a,b,c=np.log(F[k-1]),np.log(F[k]),np.log(F[k+1]); k=k+0.5*(a-c)/(a-2*b+c)
    return np.interp(k,np.arange(len(fr)),fr)

def freq_estimators(h, t_start, D=0.1, U_bar=1.0, nper=3):
    """St by several estimators on window t>=t_start, all on the same history."""
    t=np.asarray(h["t"]); cl=np.asarray(h["cl"]); m=t>=t_start; tw,cw=t[m],cl[m]
    out={}
    o=orig_stats(h,t_start,D,U_bar); out["delivered"]=o.strouhal
    c,T=periods_from_crossings(tw,cw,0.0); out["cross_zero_last3"]=D/(U_bar*np.mean(T[-3:])) if len(T)>=3 else np.nan
    out["cross_zero_last1"]=D/(U_bar*T[-1]) if len(T) else np.nan
    c,T=periods_from_crossings(tw,cw,cw.mean()); out["cross_mean_last1"]=D/(U_bar*T[-1]) if len(T) else np.nan
    tp,yp=parabolic_peaks(tw,cw); sel=yp>0.3*yp.max(); tp=tp[sel]
    out["peak_spacing_last3"]=D/(U_bar*np.mean(np.diff(tp)[-3:])) if len(tp)>=4 else np.nan
    out["fft_window"]=D*fft_freq(t,cl,t_start,t[-1])/U_bar
    out["fft_last1.5s"]=D*fft_freq(t,cl,t[-1]-1.5,t[-1])/U_bar
    return out
