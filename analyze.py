import argparse, csv, hashlib, json, logging, re, unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

VERSION = '1'
def norm(s):
    s=unicodedata.normalize('NFKC', str(s or '')).casefold().replace('ё','е').replace('4х4','4x4').replace('bоль','боль').replace('изиранеры','изираннеры').replace('израннеры','изираннеры')
    return re.sub(r'[^\w=()]','',s)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def resolve(root, config):
    from mutagen import File

    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f'Audio directory not found: {root}')
    extensions = {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.opus'}
    candidates = []
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in extensions:
            continue
        p = p.resolve()
        if not p.is_relative_to(root):
            continue
        stem = p.stem
        keys = {norm(stem)}
        keys.update(norm(part) for part in re.split(r'\s+[-—–]\s+', stem))
        for prefix in ('nyan.mp3 ', 'серега пират '):
            if stem.casefold().startswith(prefix):
                keys.add(norm(stem[len(prefix):]))
        try:
            audio = File(p, easy=True)
            if audio is not None:
                keys.update(norm(title) for title in audio.get('title', []))
        except Exception as exc:
            logging.warning('Metadata error: %s: %s', p.name, exc)
        keys.discard('')
        candidates.append((p, keys))
    logging.info('Discovered %d audio files', len(candidates))
    result, errors, used = [], [], set()
    for t in config:
        names = {norm(t['title']), *(norm(x) for x in t.get('aliases', []))}
        matches = [p for p, keys in candidates if names & keys]
        if len(matches) != 1 or matches[0] in used:
            errors.append(f"{t['title']}: {len(matches)} matches (or reused file)")
            continue
        used.add(matches[0])
        result.append((t, matches[0]))
        logging.info('[OK] %s -> %s', t['title'], matches[0].name)
    logging.info('Resolved %d/%d tracks', len(result), len(config))
    if errors:
        raise ValueError('\n'.join(errors))
    return result

def analyze(job):
    path,cache=map(Path,job)
    import numpy as np
    import librosa
    import scipy
    import soundfile
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    key=hashlib.sha256((h.hexdigest()+VERSION+librosa.__version__+np.__version__+scipy.__version__+soundfile.__version__).encode()).hexdigest()
    target=cache/(key+'.json')
    if target.exists(): return read(target)
    y,sr=librosa.load(str(path),sr=22050,mono=True)
    if not len(y): raise ValueError('Empty audio')
    hop=512; nfft=2048
    S=np.abs(librosa.stft(y,n_fft=nfft,hop_length=hop)); power=S**2
    rms=librosa.feature.rms(S=S,frame_length=nfft)[0]
    db=20*np.log10(np.maximum(rms,1e-8))
    centroid=librosa.feature.spectral_centroid(S=S,sr=sr)[0]
    onset=librosa.onset.onset_strength(y=y,sr=sr,hop_length=hop)
    tempo,_=librosa.beat.beat_track(onset_envelope=onset,sr=sr,hop_length=hop)
    freqs=librosa.fft_frequencies(sr=sr,n_fft=nfft)
    bass=power[freqs<=150].sum(axis=0)/np.maximum(power.sum(axis=0),1e-12)
    normalized=S/np.maximum(S.sum(axis=0),1e-12)
    flux=np.r_[0,np.maximum(np.diff(normalized,axis=1),0).sum(axis=0)]
    chroma=librosa.feature.chroma_stft(S=power,sr=sr).mean(axis=1)
    times=np.arange(len(rms))*hop/sr; duration=len(y)/sr
    rows=[]
    for sec in range(int(np.ceil(duration))):
        mask=(times>=sec)&(times<sec+1)
        if not mask.any(): continue
        def mean(a): return float(np.mean(a[mask]))
        rows.append(dict(second=sec,rms_dbfs=float(20*np.log10(max(np.sqrt(np.mean(rms[mask]**2)),1e-8))),centroid_hz=mean(centroid),bass_ratio=mean(bass),spectral_flux=mean(flux),onset_strength=mean(onset)))
    result=dict(duration=duration,bpm=float(np.asarray(tempo).ravel()[0]),rms_dbfs=float(20*np.log10(max(np.sqrt(np.mean(y**2)),1e-8))),dynamic_range_db=float(np.percentile(db,95)-np.percentile(db,10)),chroma=chroma.tolist(),timeline=rows)
    for k in ('centroid_hz','bass_ratio','spectral_flux','onset_strength'): result[k]=float(np.mean([r[k] for r in rows]))
    tmp=target.with_suffix(f'.{__import__("os").getpid()}.tmp'); write(tmp,result); tmp.replace(target)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--export','--music',dest='export',type=Path,required=True); p.add_argument('--playlist',type=Path,default=Path('playlist.json')); p.add_argument('--workers',type=int,default=2); p.add_argument('--check',action='store_true'); p.add_argument('--output',type=Path,default=Path('output')); p.add_argument('--cache',type=Path,default=Path('cache')); a=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    pairs=resolve(a.export,read(a.playlist)); logging.info('Resolved %d tracks',len(pairs))
    if a.check: return
    a.cache.mkdir(parents=True,exist_ok=True); a.output.mkdir(parents=True,exist_ok=True)
    tracks=[]; timeline=[]; offset=0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for (t,_),r in zip(pairs,pool.map(analyze,[(str(path),str(a.cache)) for _,path in pairs])):
            rows=r.pop('timeline'); track={**t,**r,'start_seconds':offset}; tracks.append(track)
            for row in rows: timeline.append({**row,'time_seconds':offset+row['second'],'title':t['title'],'act':t['act']})
            offset+=r['duration']; logging.info('Analyzed %s',t['title'])
    transitions=[]
    for x,y in zip(tracks,tracks[1:]):
        transitions.append({'from':x['title'],'to':y['title'],**{k+'_delta':y[k]-x[k] for k in ('bpm','rms_dbfs','centroid_hz','bass_ratio','onset_strength')}})
    write(a.output/'analysis.json',{'schema_version':1,'duration_seconds':offset,'tracks':tracks,'transitions':transitions,'timeline':timeline})
    with (a.output/'timeline.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(timeline[0])); w.writeheader(); w.writerows(timeline)
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    metrics=['rms_dbfs','centroid_hz','bass_ratio','onset_strength','spectral_flux']; fig=make_subplots(rows=len(metrics),cols=1,shared_xaxes=True,subplot_titles=metrics)
    for i,k in enumerate(metrics,1):
        fig.add_trace(go.Scattergl(x=[r['time_seconds']/60 for r in timeline],y=[r[k] for r in timeline],text=[r['title'] for r in timeline],mode='lines',name=k),row=i,col=1)
    for i,t in enumerate(tracks):
        if i==0 or t['act']!=tracks[i-1]['act']: fig.add_vline(x=t['start_seconds']/60,line_dash='dash',annotation_text=t['act'],row=1,col=1)
    fig.update_layout(height=1100,title='Playlist audio dynamics',showlegend=False); fig.update_xaxes(title_text='Minutes',row=len(metrics),col=1); fig.write_html(str(a.output/'dashboard.html'),include_plotlyjs=True)
    logging.info('Done: %s',a.output)
if __name__=='__main__': main()
