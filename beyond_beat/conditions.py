"""Build pose-free conditions for a new song with explicitly supplied motif times."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .features import music_features

EMOTIONS=['sadness','joy','fear','anger','neutral']


def encode_lyrics(texts,model_path,device='cpu'):
    # Multilingual CLIP-distilled encoder with masked mean pooling and L2-normalized projection.
    from transformers import AutoTokenizer,AutoModel
    from safetensors.torch import load_file
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModel.from_pretrained(model_path,local_files_only=True).to(device).eval()
    weight=load_file(str(Path(model_path)/'2_Dense/model.safetensors'))['linear.weight'].to(device)
    output=[];truncated=[]
    with torch.inference_mode():
        for start in range(0,len(texts),32):
            batch=texts[start:start+32]
            truncated.extend(len(tokenizer.encode(text,truncation=False))>128 for text in batch)
            tokens=tokenizer(batch,padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
            hidden=model(**tokens).last_hidden_state;mask=tokens['attention_mask'][...,None]
            pooled=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
            output.append(torch.nn.functional.normalize(pooled@weight.T,dim=-1).cpu().numpy())
    return np.concatenate(output) if output else np.empty((0,512),dtype=np.float32),truncated


def align_conditions(music,segments,text_features,motif_times,fps=30):
    n=len(music);times=np.arange(n)/fps
    if np.shape(text_features)!=(len(segments),512) or not np.isfinite(text_features).all():
        raise ValueError('One finite 512-dimensional text feature per lyric segment is required')
    semantic=np.zeros((n,512),dtype=np.float32);emotion=np.full(n,4,dtype=np.int64)
    occupied=np.zeros(n,dtype=bool)
    for segment,feature in zip(segments,text_features):
        start,end=float(segment['start']),float(segment['end'])
        if not 0<=start<end<=n/fps+1e-6:raise ValueError('Lyric interval outside the audio')
        selected=(times>=start)&(times<end)
        if np.any(occupied&selected):raise ValueError('Overlapping lyric intervals require manual alignment')
        if segment['emotion'] not in EMOTIONS:raise ValueError('Emotion must be one of '+str(EMOTIONS))
        semantic[selected]=feature;emotion[selected]=EMOTIONS.index(segment['emotion']);occupied|=selected
    motif=np.zeros(n,dtype=bool)
    for time in motif_times:
        if not np.isfinite(time) or not 0<=time<n/fps:raise ValueError('Motif time outside the audio')
        motif[min(round(time*fps),n-1)]=True
    return dict(semantic=semantic,emotion=emotion,music=music,motif_mask=motif)


def build(args):
    import soundfile as sf
    torch.set_num_threads(args.cpu_threads)
    payload=json.loads(Path(args.lyrics).read_text(encoding='utf-8'))
    segments=payload['segments']
    duration=sf.info(args.audio).duration
    features=music_features(args.audio,args.music_type,args.cache)
    n=int(np.floor(duration*30))
    if n<2 or len(features)<n:raise ValueError('Audio too short or extracted music features incomplete')
    if args.text_features:
        text_features=np.load(args.text_features,allow_pickle=False);truncated=None
    else:
        text_features,truncated=encode_lyrics([s['text'] for s in segments],args.text_model,args.device)
    conditions=align_conditions(features[:n],segments,text_features,payload['motif_times'])
    timing=payload.get('timing_source','user_provided')
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.npz.tmp')
    with temporary.open('wb') as file:np.savez_compressed(file,**conditions,timing_source=np.array(timing))
    temporary.replace(output)
    metadata=dict(frames=n,fps=30,music_type=args.music_type,text_encoder=str(args.text_model),
                  text_features_override=args.text_features,text_truncated=truncated,
                  motif_timing_source=timing,ground_truth_pose_input=False,
                  gap_condition='Zero semantic embedding and neutral emotion outside lyric intervals')
    output.with_suffix('.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(metadata,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio',required=True);parser.add_argument('--lyrics',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--music-type',choices=['jukebox','baseline'],default='jukebox')
    parser.add_argument('--text-model',default=str(Path(__file__).resolve().parents[1]/'models/clip-ViT-B-32-multilingual-v1'))
    parser.add_argument('--text-features',help='Optional [lyric_segments,512] .npy encoded with the same training encoder')
    parser.add_argument('--cache',default=str(Path(__file__).parent/'artifacts/music_cache'))
    parser.add_argument('--device',default='cpu');parser.add_argument('--cpu-threads',type=int,default=4)
    build(parser.parse_args())
