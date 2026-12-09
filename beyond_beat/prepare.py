"""Build training shards from preprocessed tri-modal annotations."""
import argparse
from collections import defaultdict,Counter
import csv
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from .features import music_features
from .geometry import encode_pymafx,add_contacts

EMOTIONS=['sadness','joy','fear','anger','neutral']


def primary_candidates(motion):
    """Largest initial box, then normalized center/scale continuity; review still required."""
    groups=defaultdict(list)
    for index,frame in enumerate(motion['frame_ids']):
        if motion['keep_mask'][index]:groups[int(frame)].append(index)
    result=[];previous=None
    boxes=np.asarray(motion['bboxes'])
    for frame,indices in sorted(groups.items()):
        candidates=boxes[indices]
        sizes=np.maximum(candidates[:,2:4].prod(-1),1e-6)
        if previous is None:choice=int(np.argmax(sizes))
        else:
            scale=max(float(np.linalg.norm(previous[2:4])),1.)
            centers=np.linalg.norm(candidates[:,:2]-previous[:2],axis=1)/scale
            area_change=np.abs(np.log(sizes/max(float(previous[2:4].prod()),1e-6)))
            choice=int(np.argmin(centers+.2*area_change-.05*np.log(sizes)))
        chosen=indices[choice];result.append(chosen);previous=boxes[chosen]
    if not result:raise ValueError('No confident person detections')
    return np.array(result)


def nearest_indices(times,queries):
    right=np.searchsorted(times,queries).clip(0,len(times)-1)
    left=np.maximum(right-1,0)
    return np.where(np.abs(times[left]-queries)<=np.abs(times[right]-queries),left,right)


def build(args):
    if not 0 < args.min_coverage <= 1:raise ValueError('--min-coverage must be in (0,1]')
    if args.max_samples is not None and args.max_samples < 1:raise ValueError('--max-samples must be positive')
    base=Path(args.base).resolve();processed=base/'dataset_processed';dest=Path(args.output).resolve()
    dest.mkdir(parents=True,exist_ok=True);(dest/'samples').mkdir(exist_ok=True)
    with (processed/'segments_enriched.csv').open(encoding='utf-8-sig') as file:rows=list(csv.DictReader(file))
    groups=defaultdict(list);skips=Counter();entries=[];unreviewed=False
    for row in rows:
        if args.split != 'all' and row['split'] != args.split:continue
        if row['candidate_status'].startswith('quarantined_'):
            skips['quarantined_text']+=1;continue
        if row['lyric_emotion'] not in EMOTIONS:
            skips['missing_lyric_emotion']+=1;continue
        if not args.allow_unreviewed and row['training_ready'].lower()!='true':
            skips['unreviewed_source']+=1;continue
        if not row['motion_path']:
            skips['motion_pending']+=1;continue
        groups[row['clip_id']].append(row)
    for clip_id,segments in groups.items():
        feature_file=processed/'semantic_motifs'/(clip_id+'.npz')
        if not feature_file.exists():skips['semantic_features_pending']+=len(segments);continue
        with np.load(feature_file,allow_pickle=False) as features:
            times=features['frame_times'];text_features=features['text_features'];indices=features['segment_indices']
        annotations=json.loads(feature_file.with_suffix('.json').read_text())
        text_hashes={item['segment_id']:item['text_sha256'] for item in annotations['segments']}
        text_map={int(index):value for index,value in zip(indices,text_features)}
        raw=joblib.load(base/segments[0]['motion_path']);selected=primary_candidates(raw)
        source_ids=np.asarray(raw['frame_ids'])[selected].astype(int)
        if source_ids.max()>=len(times):raise ValueError('Motion/video frame indexing differs: '+clip_id)
        source_times=times[source_ids]
        encoded=encode_pymafx(torch.as_tensor(raw['pose'][selected],dtype=torch.float32),
                              torch.as_tensor(raw['orig_cam_t'][selected],dtype=torch.float32))
        # Original unmodified full audio shares the absolute video time origin.
        audio=base/'dataset_raw/audios'/(clip_id+'.wav')
        music=music_features(audio,args.music_type,dest/'music_cache')
        beat_features=music if args.music_type=='baseline' else music_features(audio,'baseline',dest/'music_cache')
        source_fps=float(segments[0]['source_fps'])
        for row in segments:
            if text_hashes.get(row['segment_id']) != hashlib.sha256(row['lyrics'].strip().encode()).hexdigest():
                skips['stale_text_features']+=1;continue
            segment_index=int(row['segment_id'].rsplit('_s',1)[1])
            if segment_index not in text_map:skips['text_feature_missing']+=1;continue
            start,end=float(row['start']),float(row['end'])
            target_times=start+np.arange(int(np.floor((end-start)*30)))/30
            if len(target_times)<2:skips['too_short']+=1;continue
            near=nearest_indices(source_times,target_times)
            valid=np.abs(source_times[near]-target_times)<=max(.75/source_fps,1/60)
            if valid.mean()<args.min_coverage:skips['motion_coverage']+=1;continue
            motif_source=json.loads(row.get('motif_union_frames') or '[]')
            motif=np.zeros(len(target_times),dtype=bool)
            for frame in motif_source:
                if 0<=frame<len(times):
                    index=round((times[frame]-start)*30)
                    if 0<=index<len(motif) and valid[index]:motif[index]=True
            if not motif.any():skips['no_valid_motif']+=1;continue
            music_indices=np.rint(target_times*30).astype(int)
            if music_indices.max()>=min(len(music),len(beat_features)):skips['music_feature_tail_missing']+=1;continue
            motion=add_contacts(encoded[near],torch.from_numpy(valid),30).numpy()
            filename='samples/'+row['segment_id']+'.npz'
            temporary=(dest/filename).with_suffix('.npz.tmp')
            with temporary.open('wb') as file:
                np.savez_compressed(file,motion=motion.astype(np.float32),music=music[music_indices],
                                    semantic=np.repeat(text_map[segment_index][None,:],len(motion),axis=0).astype(np.float32),
                                    emotion=np.full(len(motion),EMOTIONS.index(row['lyric_emotion']),dtype=np.int64),
                                    motif_mask=motif,valid_mask=valid,frame_times=target_times,
                                    beats=beat_features[music_indices,34]>.5,
                                    source_frame_ids=source_ids[near],source_person_ids=np.asarray(raw['person_ids'])[selected][near],
                                    timing_source=np.array('training_video_annotations'))
            temporary.replace(dest/filename)
            candidate=row['training_ready'].lower()!='true';unreviewed=unreviewed or candidate
            entries.append(dict(name=row['segment_id'],path=filename,clip_id=clip_id,group_id=row['group_id'],
                                split=row['split'],frames=len(motion),valid_fraction=float(valid.mean()),
                                motifs=int(motif.sum()),unreviewed=candidate))
            if args.max_samples and len(entries)>=args.max_samples:break
        if args.max_samples and len(entries)>=args.max_samples:break
    manifest=dict(fps=30,motion_dim=151,semantic_dim=512,music_type=args.music_type,
                  music_dim=4800 if args.music_type=='jukebox' else 35,contains_unreviewed=unreviewed,
                  coordinate_system='Fixed camera-axis flip to Y-up, horizontal origin and floor shift; no world-camera recovery',
                  tracking='Automatic largest-box initialization and center/scale continuity; review required',
                  temporal_resampling='Nearest observed pose; frames beyond tolerance masked out of every training loss',
                  motif_timing_protocol='Training-video-derived motif timing; not a learned timing predictor for unseen music',
                  samples=entries,skipped=dict(skips))
    temporary=dest/'manifest.json.tmp';temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');temporary.replace(dest/'manifest.json')
    print(json.dumps(dict(samples=len(entries),contains_unreviewed=unreviewed,skipped=dict(skips)),ensure_ascii=False))
    if not entries:raise SystemExit('No eligible samples yet; processing/review may still be pending. See manifest.json.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--output',required=True)
    parser.add_argument('--music-type',choices=['jukebox','baseline'],default='jukebox')
    parser.add_argument('--allow-unreviewed',action='store_true')
    parser.add_argument('--min-coverage',type=float,default=.8)
    parser.add_argument('--max-samples',type=int)
    parser.add_argument('--split',choices=['all','train','val','test'],default='all')
    build(parser.parse_args())
