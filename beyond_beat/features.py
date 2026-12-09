"""Explicit Jukebox-66 / debug baseline music features, aligned at 30 Hz."""
import os
from pathlib import Path
import numpy as np


def baseline_features(path):
    os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/beyond-beat-numba')
    import librosa
    rate,hop=15360,512
    audio,_=librosa.load(str(path),sr=rate)
    envelope=librosa.onset.onset_strength(y=audio,sr=rate,hop_length=hop)
    mfcc=librosa.feature.mfcc(y=audio,sr=rate,hop_length=hop,n_mfcc=20).T
    chroma=librosa.feature.chroma_cens(y=audio,sr=rate,hop_length=hop,n_chroma=12).T
    peaks=librosa.onset.onset_detect(onset_envelope=envelope,sr=rate,hop_length=hop)
    _,beats=librosa.beat.beat_track(onset_envelope=envelope,sr=rate,hop_length=hop)
    peak=np.zeros_like(envelope);peak[peaks]=1
    beat=np.zeros_like(envelope);beat[np.asarray(beats,dtype=int)]=1
    n=min(len(envelope),len(mfcc),len(chroma))
    return np.concatenate((envelope[:n,None],mfcc[:n],chroma[:n],peak[:n,None],beat[:n,None]),axis=-1).astype(np.float32)


def jukebox_features(path,library):
    # Installed jukemirlib.get_z silently keeps only the first 25 seconds.
    # Extract 20-second blocks with one second of right context; pad only the
    # encoder input at the track end, then retain exactly the real frame count.
    rate=44100;block=20*rate;context=rate
    audio=library.load_audio(str(path));total_frames=int(len(audio)*30//rate)
    if total_frames<1:raise ValueError('Audio has no full 30 Hz feature frame')
    parts=[]
    for start in range(0,len(audio),block):
        count=min(600,total_frames-(start*30//rate))
        if count<=0:break
        chunk=audio[start:start+block+context]
        chunk=np.pad(chunk,(0,block+context-len(chunk)))
        values=np.asarray(library.extract(audio=chunk,layers=[66],downsample_target_rate=30)[66],dtype=np.float32)
        if values.ndim!=2 or values.shape[1]!=4800 or len(values)<count:
            raise ValueError('Jukebox block is shorter than its requested real-audio interval')
        parts.append(values[:count])
    return np.concatenate(parts)


def music_features(path,kind,cache_dir):
    import hashlib
    path=Path(path)
    stat=path.stat()
    version=':block20-context1-v1' if kind=='jukebox' else ''
    key=hashlib.sha256(f'{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{kind}:30:66{version}'.encode()).hexdigest()[:20]
    cache=Path(cache_dir)/(key+'.npy');cache.parent.mkdir(parents=True,exist_ok=True)
    if cache.exists():
        values=np.load(cache,allow_pickle=False)
    else:
        if kind=='baseline':values=baseline_features(path)
        elif kind=='jukebox':
            try:import jukemirlib
            except ImportError as error:
                raise RuntimeError('Jukebox features require jukemirlib and its pretrained weights; use baseline only for explicit debug/ablation runs') from error
            values=jukebox_features(path,jukemirlib)
        else:raise ValueError(kind)
        temporary=cache.with_suffix('.npy.tmp')
        with temporary.open('wb') as file:np.save(file,values)
        temporary.replace(cache)
    expected=4800 if kind=='jukebox' else 35
    if values.ndim!=2 or values.shape[1]!=expected or not len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid music feature cache')
    return values
