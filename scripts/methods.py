from lib import *
import pickle, json, zlib
try:
    from pesq import pesq as _pesq
except Exception:
    _pesq=None
try:
    from pystoi import stoi as _stoi
except Exception:
    _stoi=None
def load_models():
    G=pickle.load(open('guard.pkl','rb'))[0]; G2=pickle.load(open('guard2.pkl','rb')); return G,G2
def make(name,par,key,nb,G=None,G2=None):
    """returns (embed(x,bits), extract(y)) for a method name used in run.py / run2.py"""
    if name=='LSB': par=int(par); return (lambda x,b:lsb_e(x,b,key,par)),(lambda y:lsb_x(y,key,nb,par))
    if name=='DCT-QIM': return (lambda x,b:dct_e(x,b,key,par)),(lambda y:dct_x(y,key,nb,par))
    if name=='DWT-QIM': return (lambda x,b:dwtq_e(x,b,key,par)),(lambda y:dwtq_x(y,key,nb,par))
    if name=='DWT-SS': return (lambda x,b:dwtss_e(x,b,key,par)),(lambda y:dwtss_x(y,key,nb,par))
    if name=='DWT-STDM': return (lambda x,b:stdm_fixed_e(x,b,key,par)),(lambda y:stdm_fixed_x(y,key,nb,par))
    if name=='NG-v2': return (lambda x,b:ng2_e(x,b,key,G2,'v2',par)),(lambda y:ng2_x(y,key,nb,G2,'v2',par))
    if name=='NG-v2P': return (lambda x,b:ng2p_e(x,b,key,G2,'v2',par)),(lambda y:ng2p_x(y,key,nb,G2,'v2',par))
    if name=='G-STDM': D0,T=par; return (lambda x,b:gst_e(x,b,key,D0,T)),(lambda y:gst_x(y,key,nb,D0,T))
    v={'NG-DWT':'full','NG-DWT(-adv)':'noadv','NG-DWT(-chan)':'nochan','NG-DWT(-NN)':'linear'}[name]
    return (lambda x,b:ng_e(x,b,key,G,v,par)),(lambda y:ng_x(y,key,nb,G,v,par))
def payload(cn,nb,tag=''): return np.random.default_rng(zlib.crc32((cn+str(tag)).encode())).integers(0,2,nb)
def pesq_wb(x,y):
    if _pesq is None: return np.nan
    try: return _pesq(FS,x.astype(float)/32768,y.astype(float)/32768,'wb')
    except Exception: return np.nan
def stoi_(x,y):
    if _stoi is None: return np.nan
    try: return _stoi(x.astype(float),y.astype(float),FS,extended=False)
    except Exception: return np.nan
def fsnr(x,y):
    a=frames_of(x); b=frames_of(y); return 10*np.log10((a**2).sum(1)/(((a-b)**2).sum(1)+1e-9)+1e-12)
MAIN=[('DWT-STDM (fixed)','DWT-STDM'),('NG-DWT v1','NG-DWT'),('NG-DWT v2P','NG-v2P'),('NG -NN (linear)','NG-DWT(-NN)'),('DWT-QIM','DWT-QIM'),('DCT-QIM','DCT-QIM')]
